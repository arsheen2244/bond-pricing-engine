"""Pure date helpers. No wall clock, no locale: everything is a function of its inputs."""

from __future__ import annotations

import calendar as _cal
from datetime import date

from .errors import InvalidDate


def is_leap(year: int) -> bool:
    return _cal.isleap(year)


def days_in_month(year: int, month: int) -> int:
    """Gregorian month length (arithmetic; ``calendar.monthrange`` also computes a weekday)."""
    if month == 2:
        return 29 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 28
    return 30 if month in (4, 6, 9, 11) else 31


def is_eom(d: date) -> bool:
    """True if ``d`` is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def is_last_of_feb(d: date) -> bool:
    return d.month == 2 and is_eom(d)


def month_index(d: date) -> int:
    """Months since year 0; used for O(1) grid lookups."""
    return d.year * 12 + d.month - 1


def add_months(d: date, n: int, eom: bool = False) -> date:
    """Shift ``d`` by ``n`` months, clamping the day to the target month length.

    With ``eom=True`` and ``d`` on a month end, the result is the target month end
    (so 28-Feb-2023 + 6m = 31-Aug-2023 instead of 28-Aug-2023).
    """
    total = month_index(d) + n
    y, m0 = divmod(total, 12)
    m = m0 + 1
    dim = days_in_month(y, m)
    if eom and is_eom(d):
        return date(y, m, dim)
    return date(y, m, min(d.day, dim))


def parse_date(s: str | date) -> date:
    """Parse ISO ``YYYY-MM-DD``; raises :class:`InvalidDate` (e.g. for 2023-02-29 or 02-30)."""
    if isinstance(s, date):
        return s
    try:
        return date.fromisoformat(str(s).strip())
    except ValueError as exc:
        raise InvalidDate(f"invalid date {s!r}: {exc}") from None
