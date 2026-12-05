"""Term sheet: the single, immutable, validated description of a bond.

One type covers fixed, zero-coupon, step-up, amortizing, callable and puttable bonds;
the instrument features are just optional schedules on the term sheet.
All amounts are per 100 of original face.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any

from .calendars import BusinessDay, get_calendar
from .dates import parse_date
from .daycount import DayCount
from .errors import InvalidTermSheet
from .schedule import Stub

VALID_FREQUENCIES = (0, 1, 2, 4, 12)


class CouponMode(str, Enum):
    FIXED = "FIXED"  # regular periods pay exactly rate/f; day count used for accrued and stubs
    DAYCOUNT = "DAYCOUNT"  # every period pays rate * YF(start, end) (e.g. ACT/365 actual-day coupons)

    @classmethod
    def parse(cls, s: str | CouponMode) -> CouponMode:
        if isinstance(s, CouponMode):
            return s
        try:
            return cls(str(s).strip().upper())
        except ValueError:
            raise InvalidTermSheet(f"unknown coupon mode {s!r}") from None


def _dec(x: Any, what: str) -> Decimal:
    try:
        d = Decimal(str(x).strip())
    except (InvalidOperation, ValueError):
        raise InvalidTermSheet(f"{what}: not a number: {x!r}") from None
    if not d.is_finite():
        raise InvalidTermSheet(f"{what}: must be finite, got {x!r}")
    return d


def _pairs(v: Any, what: str) -> tuple[tuple[date, Decimal], ...]:
    """Accept ``[(date, value), ...]``, ``[{"date":..,"value":..}]`` or ``"d:v;d:v"``."""
    if v is None or v == "" or v == ():
        return ()
    if isinstance(v, str):
        items = [tuple(p.split(":", 1)) for p in v.split(";") if p.strip()]
    else:
        items = [(i["date"], i["value"]) if isinstance(i, Mapping) else tuple(i) for i in v]
    try:
        out = tuple(sorted((parse_date(a), _dec(b, what)) for a, b in items))
    except ValueError as exc:
        raise InvalidTermSheet(f"{what}: {exc}") from None
    if len({d for d, _ in out}) != len(out):
        raise InvalidTermSheet(f"{what}: duplicate dates")
    return out


@dataclass(frozen=True)
class TermSheet:
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal  # annual decimal, 0.0725 = 7.25%
    frequency: int = 2  # coupons per year; 0 = zero coupon
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    calendar: str = "WEEKENDS"
    business_day: BusinessDay = BusinessDay.FOLLOWING
    stub: Stub = Stub.SHORT_FIRST
    eom: bool = True
    coupon_mode: CouponMode = CouponMode.FIXED
    redemption: Decimal = Decimal(100)  # per 100 face
    ex_coupon_days: int = 0  # calendar days before the coupon date
    settlement_days: int = 0  # T+n business days
    compounding: int = 0  # yield compounding per year; 0 = use frequency (1 for zeros)
    coupon_steps: tuple[tuple[date, Decimal], ...] = field(default=())  # (from date, new rate)
    amortization: tuple[tuple[date, Decimal], ...] = field(default=())  # (date, face redeemed per 100)
    calls: tuple[tuple[date, Decimal], ...] = field(default=())  # (date, call price per 100)
    puts: tuple[tuple[date, Decimal], ...] = field(default=())  # (date, put price per 100)

    def __post_init__(self) -> None:
        self.validate()

    @property
    def months(self) -> int:
        return 12 // self.frequency if self.frequency else 0

    @property
    def yield_frequency(self) -> int:
        return self.compounding or self.frequency or 1

    def validate(self) -> None:
        if self.maturity_date <= self.issue_date:
            raise InvalidTermSheet(f"maturity {self.maturity_date} must be after issue {self.issue_date}")
        if self.frequency not in VALID_FREQUENCIES:
            raise InvalidTermSheet(f"frequency must be one of {VALID_FREQUENCIES}, got {self.frequency}")
        if self.compounding not in VALID_FREQUENCIES:
            raise InvalidTermSheet(f"compounding must be one of {VALID_FREQUENCIES}, got {self.compounding}")
        if self.frequency and self.compounding and self.compounding != self.frequency:
            raise InvalidTermSheet("for coupon bonds the yield compounding must equal the coupon frequency")
        for when, rate in ((self.issue_date, self.coupon_rate), *self.coupon_steps):
            if rate < 0:
                raise InvalidTermSheet(f"negative coupon rate {rate} from {when}")
            if rate > 1:
                raise InvalidTermSheet(f"coupon rate {rate} above 100% from {when} (rates are decimals: 0.07 = 7%)")
        if self.frequency == 0 and (self.coupon_rate != 0 or self.coupon_steps):
            raise InvalidTermSheet("zero-coupon bond (frequency 0) must have coupon_rate 0")
        if self.day_count is DayCount.ACT_ACT_ICMA and self.frequency == 0 and self.coupon_rate:
            raise InvalidTermSheet("ACT/ACT ICMA needs a coupon frequency")
        if self.redemption <= 0:
            raise InvalidTermSheet("redemption must be positive")
        if self.ex_coupon_days < 0 or self.settlement_days < 0:
            raise InvalidTermSheet("ex_coupon_days and settlement_days must be >= 0")
        total_amort = sum((a for _, a in self.amortization), Decimal(0))
        if any(a <= 0 for _, a in self.amortization) or total_amort >= 100:
            raise InvalidTermSheet("amortization amounts must be positive and sum to < 100")
        for d, _ in (*self.coupon_steps, *self.amortization, *self.calls, *self.puts):
            if not self.issue_date < d <= self.maturity_date:
                raise InvalidTermSheet(f"schedule date {d} outside (issue, maturity]")
        for _, px in (*self.calls, *self.puts):
            if px <= 0:
                raise InvalidTermSheet("call/put prices must be positive")
        get_calendar(self.calendar)  # raises UnknownCalendar

    def with_(self, **kw: Any) -> TermSheet:
        return replace(self, **kw)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TermSheet:
        """Build from loosely-typed input (CSV row, JSON). Unknown keys are ignored."""

        def get(k: str, default: Any = None) -> Any:
            v = d.get(k, default)
            return default if v is None or (isinstance(v, str) and v.strip() == "") else v

        def as_bool(v: Any) -> bool:
            return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "y")

        try:
            return cls(
                issue_date=parse_date(get("issue_date")),
                maturity_date=parse_date(get("maturity_date")),
                coupon_rate=_dec(get("coupon_rate", 0), "coupon_rate"),
                frequency=int(get("frequency", 2)),
                day_count=DayCount.parse(get("day_count", "ACT/ACT ICMA")),
                calendar=str(get("calendar", "WEEKENDS")).upper(),
                business_day=BusinessDay.parse(get("business_day", "FOLLOWING")),
                stub=Stub.parse(get("stub", "SHORT_FIRST")),
                eom=as_bool(get("eom", True)),
                coupon_mode=CouponMode.parse(get("coupon_mode", "FIXED")),
                redemption=_dec(get("redemption", 100), "redemption"),
                ex_coupon_days=int(get("ex_coupon_days", 0)),
                settlement_days=int(get("settlement_days", 0)),
                compounding=int(get("compounding", 0)),
                coupon_steps=_pairs(get("coupon_steps"), "coupon_steps"),
                amortization=_pairs(get("amortization"), "amortization"),
                calls=_pairs(get("calls"), "calls"),
                puts=_pairs(get("puts"), "puts"),
            )
        except (TypeError, ValueError) as exc:
            if isinstance(exc, InvalidTermSheet) or exc.__class__.__module__.startswith("yubi_bond"):
                raise
            raise InvalidTermSheet(str(exc)) from None
