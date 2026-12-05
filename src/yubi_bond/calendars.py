"""Pluggable holiday calendars and business-day conventions.

Holidays are computed from rules, not tables. Market-declared holidays that cannot be
derived from a rule (Indian lunar festivals, for example) are loaded from a CSV the
user supplies (see ``data/calendars/README.md``), so the engine never ships a stale list.
"""

from __future__ import annotations

import csv
import os
from collections.abc import Callable
from datetime import date, timedelta
from enum import Enum
from functools import lru_cache
from pathlib import Path

from .dates import days_in_month, parse_date
from .errors import UnknownCalendar


class BusinessDay(str, Enum):
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"
    UNADJUSTED = "UNADJUSTED"

    @classmethod
    def parse(cls, s: str | BusinessDay) -> BusinessDay:
        if isinstance(s, BusinessDay):
            return s
        key = str(s).strip().upper().replace(" ", "_").replace("-", "_")
        aliases = {"MODFOLLOWING": "MODIFIED_FOLLOWING", "MF": "MODIFIED_FOLLOWING", "F": "FOLLOWING",
                   "P": "PRECEDING", "MP": "MODIFIED_PRECEDING", "NONE": "UNADJUSTED"}
        key = aliases.get(key, key)
        try:
            return cls(key)
        except ValueError:
            raise UnknownCalendar(f"unknown business-day convention {s!r}") from None


class Calendar:
    """Weekends (Sat/Sun) plus rule-based holidays. Subclasses override ``_holidays``."""

    name = "WEEKENDS"

    def _holidays(self, year: int) -> frozenset[date]:
        return frozenset()

    def holidays(self, year: int) -> frozenset[date]:
        return _cached_holidays(self, year)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays(d.year)

    def adjust(self, d: date, rule: BusinessDay) -> date:
        """Roll ``d`` to a business day under ``rule``.

        Modified Following rolls forward unless that crosses into the next month, in which
        case it rolls backward; it therefore never changes the month.
        """
        if rule is BusinessDay.UNADJUSTED or self.is_business_day(d):
            return d
        if rule in (BusinessDay.FOLLOWING, BusinessDay.MODIFIED_FOLLOWING):
            n = self._roll(d, 1)
            if rule is BusinessDay.MODIFIED_FOLLOWING and n.month != d.month:
                return self._roll(d, -1)
            return n
        p = self._roll(d, -1)
        if rule is BusinessDay.MODIFIED_PRECEDING and p.month != d.month:
            return self._roll(d, 1)
        return p

    def _roll(self, d: date, step: int) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=step)
        return d

    def advance(self, d: date, business_days: int) -> date:
        """Move ``business_days`` business days (T+n settlement). ``n=0`` rolls Following."""
        d = self._roll(d, 1)
        step = 1 if business_days >= 0 else -1
        for _ in range(abs(business_days)):
            d = self._roll(d + timedelta(days=step), step)
        return d

    def __repr__(self) -> str:
        return f"<Calendar {self.name}>"


@lru_cache(maxsize=4096)
def _cached_holidays(cal: Calendar, year: int) -> frozenset[date]:
    return cal._holidays(year)


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th ``weekday`` (Mon=0) of a month; ``n=-1`` is the last one."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year, month, days_in_month(year, month))
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def easter_sunday(year: int) -> date:
    """Gregorian Easter (anonymous Gregorian / Meeus-Jones-Butcher algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7  # noqa: E741
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _observed(d: date, saturday_to_friday: bool = True) -> date | None:
    if d.weekday() == 6:
        return d + timedelta(days=1)
    if d.weekday() == 5:
        return d - timedelta(days=1) if saturday_to_friday else None
    return d


class UnitedStates(Calendar):
    """US government bond market (SIFMA-style full closes).

    New Year (Sun->Mon; a Saturday New Year is not moved into the prior year), MLK,
    Presidents, Good Friday, Memorial, Juneteenth (2022+), Independence, Labor, Columbus,
    Veterans (Sun->Mon only), Thanksgiving, Christmas.
    """

    name = "US"

    def _holidays(self, year: int) -> frozenset[date]:
        hs: list[date | None] = [
            _observed(date(year, 1, 1), saturday_to_friday=False),
            nth_weekday(year, 1, 0, 3),
            nth_weekday(year, 2, 0, 3),
            easter_sunday(year) - timedelta(days=2),
            nth_weekday(year, 5, 0, -1),
            _observed(date(year, 7, 4)),
            nth_weekday(year, 9, 0, 1),
            nth_weekday(year, 10, 0, 2),
            _observed(date(year, 11, 11), saturday_to_friday=False),
            nth_weekday(year, 11, 3, 4),
            _observed(date(year, 12, 25)),
        ]
        if year >= 2022:
            hs.append(_observed(date(year, 6, 19)))
        return frozenset(h for h in hs if h is not None and h.year == year)


class India(Calendar):
    """Indian money/G-sec market (FBIL/RBI/NSE).

    Rule-based national holidays (Republic Day, Maharashtra Day, Independence Day,
    Gandhi Jayanti, Christmas) plus any dates listed in the CSV at ``$YUBI_IN_HOLIDAYS``
    or ``data/calendars/in_holidays.csv`` (one ISO date per row, column ``date``).
    Indian holidays falling on a weekend are not shifted.
    """

    name = "IN"

    def __init__(self, declared_path: str | os.PathLike[str] | None = None) -> None:
        self._declared = _load_declared(declared_path or os.environ.get("YUBI_IN_HOLIDAYS") or _default_in_path())

    def _holidays(self, year: int) -> frozenset[date]:
        fixed = {date(year, 1, 26), date(year, 5, 1), date(year, 8, 15), date(year, 10, 2), date(year, 12, 25)}
        return frozenset(fixed | {d for d in self._declared if d.year == year})


def _default_in_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "calendars" / "in_holidays.csv"


def _load_declared(path: str | os.PathLike[str]) -> frozenset[date]:
    p = Path(path)
    if not p.is_file():
        return frozenset()
    with p.open(newline="", encoding="utf-8") as fh:
        return frozenset(parse_date(row["date"]) for row in csv.DictReader(fh) if row.get("date", "").strip())


_REGISTRY: dict[str, Callable[[], Calendar]] = {
    "WEEKENDS": Calendar,
    "NONE": Calendar,
    "US": UnitedStates,
    "IN": India,
    "INDIA": India,
}
_INSTANCES: dict[str, Calendar] = {}


def register_calendar(name: str, factory: Callable[[], Calendar]) -> None:
    """Plug in a new calendar without touching engine code."""
    _REGISTRY[name.upper()] = factory
    _INSTANCES.pop(name.upper(), None)


def get_calendar(name: str | Calendar) -> Calendar:
    if isinstance(name, Calendar):
        return name
    key = str(name).strip().upper()
    if key not in _REGISTRY:
        raise UnknownCalendar(f"unknown calendar {name!r}; known: {sorted(_REGISTRY)}")
    if key not in _INSTANCES:
        _INSTANCES[key] = _REGISTRY[key]()
    return _INSTANCES[key]
