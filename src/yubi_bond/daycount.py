"""Day-count conventions, returning exact rationals (``fractions.Fraction``).

Definitions follow ISDA 2006 Section 4.16 and the ICMA Rule Book (Rule 251).
All results are exact; nothing here touches floating point.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from fractions import Fraction
from typing import TYPE_CHECKING

from .dates import is_eom, is_last_of_feb, is_leap
from .errors import UnknownDayCount

if TYPE_CHECKING:  # pragma: no cover
    from .schedule import QuasiGrid


class DayCount(str, Enum):
    THIRTY_360_BOND = "30/360"  # ISDA 4.16(f), "Bond Basis"
    THIRTY_360_US = "30/360 US"  # SIA / NASD, with the end-of-February rules
    THIRTY_E_360 = "30E/360"  # ISDA 4.16(g), "Eurobond Basis"
    THIRTY_E_360_ISDA = "30E/360 ISDA"  # ISDA 4.16(h)
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"

    @classmethod
    def parse(cls, s: str | DayCount) -> DayCount:
        if isinstance(s, DayCount):
            return s
        key = str(s).strip().upper().replace("_", " ").replace("  ", " ")
        if key in _ALIASES:
            return _ALIASES[key]
        raise UnknownDayCount(f"unknown day count {s!r}; known: {[d.value for d in cls]}")

    @property
    def is_thirty(self) -> bool:
        return self.value.startswith("30")


_ALIASES: dict[str, DayCount] = {d.value.upper(): d for d in DayCount}
_ALIASES.update(
    {
        "30/360 BOND BASIS": DayCount.THIRTY_360_BOND,
        "BOND BASIS": DayCount.THIRTY_360_BOND,
        "30/360 ISDA": DayCount.THIRTY_360_BOND,
        "30/360 SIA": DayCount.THIRTY_360_US,
        "30U/360": DayCount.THIRTY_360_US,
        "30E/360 EUROBOND": DayCount.THIRTY_E_360,
        "EUROBOND BASIS": DayCount.THIRTY_E_360,
        "30E/360 GERMAN": DayCount.THIRTY_E_360_ISDA,
        "ACT/365": DayCount.ACT_365F,
        "ACT/365 FIXED": DayCount.ACT_365F,
        "ACTUAL/365 FIXED": DayCount.ACT_365F,
        "ACTUAL/360": DayCount.ACT_360,
        "ACT/ACT": DayCount.ACT_ACT_ISDA,
        "ACTUAL/ACTUAL ISDA": DayCount.ACT_ACT_ISDA,
        "ACT/ACT ICMA": DayCount.ACT_ACT_ICMA,
        "ACTUAL/ACTUAL ICMA": DayCount.ACT_ACT_ICMA,
        "ACT/ACT ISMA": DayCount.ACT_ACT_ICMA,
    }
)


def _thirty(y1: int, m1: int, d1: int, y2: int, m2: int, d2: int) -> int:
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def days_30_360(conv: DayCount, a: date, b: date, maturity: date | None = None) -> int:
    """Day count numerator for the 30/360 family.

    * 30/360 (Bond Basis): D1=31 -> 30; D2=31 -> 30 only if D1 (after adjustment) is 30.
    * 30/360 US (SIA): if D1 and D2 are both last-of-Feb, D2 -> 30; if D1 is last-of-Feb,
      D1 -> 30; then the Bond Basis rules. (We apply the Feb rule unconditionally, as
      QuantLib's ``Thirty360::USA`` does.)
    * 30E/360: D1=31 -> 30; D2=31 -> 30.
    * 30E/360 ISDA: D1 month-end -> 30; D2 month-end -> 30 unless D2 is the maturity date
      and falls in February.
    """
    d1, d2 = a.day, b.day
    if conv is DayCount.THIRTY_360_BOND:
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
    elif conv is DayCount.THIRTY_360_US:
        if is_last_of_feb(a) and is_last_of_feb(b):
            d2 = 30
        if is_last_of_feb(a):
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if d1 == 31:
            d1 = 30
    elif conv is DayCount.THIRTY_E_360:
        d1 = min(d1, 30)
        d2 = min(d2, 30)
    elif conv is DayCount.THIRTY_E_360_ISDA:
        if is_eom(a):
            d1 = 30
        if is_eom(b) and not (maturity is not None and b == maturity and b.month == 2):
            d2 = 30
    else:  # pragma: no cover - guarded by callers
        raise UnknownDayCount(f"{conv} is not a 30/360 convention")
    return _thirty(a.year, a.month, d1, b.year, b.month, d2)


def day_count_days(conv: DayCount, a: date, b: date, maturity: date | None = None) -> int:
    """Numerator days: 30/360-style for the 30 family, actual days otherwise."""
    if conv.is_thirty:
        return days_30_360(conv, a, b, maturity)
    return (b - a).days


def _act_act_isda(a: date, b: date) -> Fraction:
    if a.year == b.year:
        return Fraction((b - a).days, 366 if is_leap(a.year) else 365)
    first = Fraction((date(a.year + 1, 1, 1) - a).days, 366 if is_leap(a.year) else 365)
    last = Fraction((b - date(b.year, 1, 1)).days, 366 if is_leap(b.year) else 365)
    return first + (b.year - a.year - 1) + last


def year_fraction(
    conv: DayCount,
    a: date,
    b: date,
    *,
    grid: QuasiGrid | None = None,
    frequency: int | None = None,
    maturity: date | None = None,
) -> Fraction:
    """Exact year fraction between ``a`` and ``b`` (``a <= b``).

    ACT/ACT ICMA needs the coupon ``grid`` and ``frequency`` f:
    ``YF = (Q(b) - Q(a)) / f`` where ``Q(x) = k + days(q_k, x) / days(q_k, q_{k+1})`` is the
    position of ``x`` on the quasi-coupon grid. This one formula covers regular periods
    (``days / (f * D)``), short stubs and long stubs (split across notional periods).
    """
    if b < a:
        raise ValueError(f"year_fraction requires a <= b, got {a} > {b}")
    if conv is DayCount.ACT_360:
        return Fraction((b - a).days, 360)
    if conv is DayCount.ACT_365F:
        return Fraction((b - a).days, 365)
    if conv is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(a, b)
    if conv is DayCount.ACT_ACT_ICMA:
        if grid is None or not frequency:
            raise UnknownDayCount("ACT/ACT ICMA requires a coupon grid and a non-zero frequency")
        return (grid.position(b) - grid.position(a)) / frequency
    return Fraction(days_30_360(conv, a, b, maturity), 360)
