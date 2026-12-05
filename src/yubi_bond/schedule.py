"""Coupon schedule generation and the quasi-coupon grid.

The grid is the backbone of the engine. Every quasi-coupon date is computed directly from
the anchor (``anchor + k * step`` months), never iteratively, so there is no day drift
(31-Aug -> 28-Feb -> 28-Aug is impossible; it is always 31-Aug again).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from enum import Enum
from fractions import Fraction
from functools import lru_cache

from .dates import add_months, is_eom, month_index
from .errors import InvalidTermSheet

DaysFn = Callable[[date, date], int]


def actual_days(a: date, b: date) -> int:
    return (b - a).days


class Stub(str, Enum):
    SHORT_FIRST = "SHORT_FIRST"  # backward from maturity (market default)
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"  # forward from issue
    LONG_LAST = "LONG_LAST"

    @classmethod
    def parse(cls, s: str | Stub) -> Stub:
        if isinstance(s, Stub):
            return s
        try:
            return cls(str(s).strip().upper().replace(" ", "_"))
        except ValueError:
            raise InvalidTermSheet(f"unknown stub type {s!r}") from None

    @property
    def backward(self) -> bool:
        return self in (Stub.SHORT_FIRST, Stub.LONG_FIRST)


@lru_cache(maxsize=1 << 16)
def _grid_date(anchor: date, months: int, eom: bool, k: int) -> date:
    """Memoized ``anchor + k*months``: a pure function, so caching cannot change results."""
    return add_months(anchor, k * months, eom)


@dataclass(frozen=True)
class QuasiGrid:
    """Quasi-coupon dates ``q_k = anchor + k*months`` for every integer k."""

    anchor: date
    months: int
    eom: bool

    def date_at(self, k: int) -> date:
        return _grid_date(self.anchor, self.months, self.eom, k)

    def index_le(self, x: date) -> int:
        """Largest k with ``q_k <= x``."""
        k = (month_index(x) - month_index(self.anchor)) // self.months
        while self.date_at(k) > x:
            k -= 1
        while self.date_at(k + 1) <= x:
            k += 1
        return k

    def position(self, x: date, days: DaysFn = actual_days) -> Fraction:
        """``Q(x) = k + days(q_k, x) / days(q_k, q_{k+1})``: x measured in grid periods.

        Q is non-decreasing, equals k exactly on grid dates, and ``Q(b) - Q(a)`` is the number
        of coupon periods between a and b (fractional parts measured with ``days``).
        """
        k = self.index_le(x)
        a, b = self.date_at(k), self.date_at(k + 1)
        return k + Fraction(days(a, x), days(a, b))

    def contains(self, x: date) -> bool:
        return self.date_at(self.index_le(x)) == x


@dataclass(frozen=True)
class Schedule:
    """Unadjusted accrual dates ``dates[0] = effective ... dates[-1] = maturity``."""

    dates: tuple[date, ...]
    grid: QuasiGrid | None  # None for zero-coupon bonds
    regular: tuple[bool, ...]  # regular[i] is True if period i spans exactly one grid step

    @property
    def periods(self) -> list[tuple[date, date]]:
        return list(zip(self.dates[:-1], self.dates[1:], strict=True))


def make_grid(effective: date, maturity: date, months: int, stub: Stub, eom: bool) -> QuasiGrid:
    anchor = maturity if stub.backward else effective
    return QuasiGrid(anchor, months, eom and is_eom(anchor))


def generate_schedule(effective: date, maturity: date, months: int, stub: Stub, eom: bool) -> Schedule:
    """Generate the accrual schedule.

    Backward (SHORT_FIRST / LONG_FIRST): dates are ``maturity - k*months`` while after the
    effective date; an off-grid effective date leaves a short first stub, which LONG_FIRST
    merges into the following period. Forward generation mirrors this for last stubs.
    """
    if maturity <= effective:
        raise InvalidTermSheet(f"maturity {maturity} must be after effective date {effective}")
    if months == 0:
        return Schedule((effective, maturity), None, (False,))
    grid = make_grid(effective, maturity, months, stub, eom)
    if stub.backward:
        out = [maturity]
        k = -1
        while (d := grid.date_at(k)) > effective:
            out.append(d)
            k -= 1
        out.append(effective)
        out.reverse()
        has_stub = d != effective
        if has_stub and stub is Stub.LONG_FIRST and len(out) > 2:
            del out[1]
    else:
        out = [effective]
        k = 1
        while (d := grid.date_at(k)) < maturity:
            out.append(d)
            k += 1
        out.append(maturity)
        has_stub = d != maturity
        if has_stub and stub is Stub.LONG_LAST and len(out) > 2:
            del out[-2]
    dates = tuple(out)
    # Every period is exactly one grid step except the stub (first when backward, last when forward).
    regular = [True] * (len(dates) - 1)
    if has_stub:
        regular[0 if stub.backward else -1] = False
    return Schedule(dates, grid, tuple(regular))
