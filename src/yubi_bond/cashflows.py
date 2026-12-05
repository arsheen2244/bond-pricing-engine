"""Term sheet -> exact cash flows and discount times, shared by both engines.

Everything here is exact rational arithmetic (``Fraction``). The two pricing engines
(Decimal oracle and float64 fast path) consume the same :class:`PricingInput`, so the
parity test isolates the arithmetic, while the golden and property tests prove the
schedule logic.

Discounting convention (street convention): the time of each cash flow is measured in
compounding periods on the quasi-coupon grid, ``t_i = Q(d_i) - Q(settle)``, using the
*unadjusted* accrual end date and the bond's own day-count numerator (30/360 days for the
30 family, actual days otherwise). Payment dates are business-day adjusted for display.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from functools import lru_cache, partial

from .calendars import get_calendar
from .dates import is_eom
from .daycount import DayCount, day_count_days, year_fraction
from .errors import InvalidTermSheet, SettlementError
from .instruments import CouponMode, TermSheet
from .schedule import QuasiGrid, Schedule, generate_schedule

ZERO = Fraction(0)
HUNDRED = Fraction(100)


def frac(x: object) -> Fraction:
    return Fraction(str(x))


@dataclass(frozen=True)
class Period:
    acc_start: date
    acc_end: date
    pay_date: date  # business-day adjusted
    rate: Fraction
    notional: Fraction  # outstanding face at period start, per 100 original
    coupon: Fraction  # coupon amount paid at acc_end
    principal: Fraction  # principal cash paid at acc_end (scheduled amortization / redemption)
    regular: bool


@dataclass(frozen=True)
class BondStructure:
    term_sheet: TermSheet
    schedule: Schedule
    periods: tuple[Period, ...]
    time_grid: QuasiGrid  # compounding grid for discount times


@dataclass(frozen=True)
class PricingInput:
    """Everything an engine needs; times in compounding periods, amounts per 100 face."""

    settlement: date
    dates: tuple[date, ...]  # unadjusted cash-flow dates (> settlement)
    times: tuple[Fraction, ...]
    amounts: tuple[Fraction, ...]
    compounding: int
    accrued: Fraction
    ex_coupon: bool


def _rate_at(ts: TermSheet, d: date) -> Fraction:
    rate = frac(ts.coupon_rate)
    for start, r in ts.coupon_steps:
        if start <= d:
            rate = frac(r)
    return rate


def _yf_fn(ts: TermSheet, sched: Schedule):  # noqa: ANN202
    return partial(
        year_fraction, ts.day_count, grid=sched.grid, frequency=ts.frequency, maturity=ts.maturity_date
    )


def _days_fn(ts: TermSheet):  # noqa: ANN202
    return partial(day_count_days, ts.day_count, maturity=ts.maturity_date)


@lru_cache(maxsize=4096)
def build_structure(ts: TermSheet) -> BondStructure:
    """Schedule + coupon/principal per period. Cached: depends only on the term sheet."""
    sched = generate_schedule(ts.issue_date, ts.maturity_date, ts.months, ts.stub, ts.eom)
    cal = get_calendar(ts.calendar)
    yf = _yf_fn(ts, sched)
    amort = {d: frac(a) for d, a in ts.amortization}
    ends = set(sched.dates[1:-1])
    bad = [d for d in amort if d not in ends]
    if bad:
        raise InvalidTermSheet(f"amortization dates {bad} are not coupon dates {sorted(ends)}")
    outstanding = HUNDRED
    periods = []
    redemption = frac(ts.redemption)
    rates = {frac(ts.coupon_rate)} | {frac(r) for _, r in ts.coupon_steps}
    regular_cpn: dict[tuple[Fraction, Fraction], Fraction] = {}
    for i, (s, e) in enumerate(sched.periods):
        rate = _rate_at(ts, s) if ts.coupon_steps else next(iter(rates))
        if rate == 0:
            coupon = ZERO
        elif ts.coupon_mode is CouponMode.FIXED and sched.regular[i]:
            key = (outstanding, rate)
            if key not in regular_cpn:
                regular_cpn[key] = outstanding * rate / ts.frequency
            coupon = regular_cpn[key]
        else:
            coupon = outstanding * rate * yf(s, e)
        # final redemption at the redemption price; scheduled amortization otherwise
        principal = outstanding * redemption / HUNDRED if e == ts.maturity_date else amort.get(e, ZERO)
        periods.append(Period(s, e, cal.adjust(e, ts.business_day), rate, outstanding, coupon, principal,
                              sched.regular[i]))
        outstanding -= amort.get(e, ZERO)
    if sched.grid is not None and ts.yield_frequency == ts.frequency:
        tgrid = sched.grid
    else:
        anchor = ts.maturity_date
        tgrid = QuasiGrid(anchor, 12 // ts.yield_frequency, ts.eom and is_eom(anchor))
    return BondStructure(ts, sched, tuple(periods), tgrid)


def settlement_date(ts: TermSheet, trade_date: date) -> date:
    """Trade date + ``settlement_days`` business days on the bond's calendar (T+n)."""
    return get_calendar(ts.calendar).advance(trade_date, ts.settlement_days)


@lru_cache(maxsize=4096)
def pricing_input(
    ts: TermSheet, settle: date, horizon: date | None = None, horizon_price: Fraction | None = None
) -> PricingInput:
    """Remaining cash flows from ``settle``.

    With ``horizon`` (a call or put date) the bond is treated as redeemed at
    ``horizon_price`` per 100 of outstanding on that date; a horizon inside a coupon period
    pays the coupon accrued to the horizon.

    Ex-coupon: if ``settle >= coupon date - ex_coupon_days``, the next coupon goes to the
    seller, it is dropped from the buyer's flows and accrued interest turns negative
    (``-rate * YF(settle, coupon date)``), so clean price stays continuous.
    """
    if settle < ts.issue_date:
        raise SettlementError(f"settlement {settle} before issue {ts.issue_date}")
    if settle >= ts.maturity_date:
        raise SettlementError(f"settlement {settle} on or after maturity {ts.maturity_date}")
    end = horizon or ts.maturity_date
    if horizon is not None and not settle < horizon <= ts.maturity_date:
        raise SettlementError(f"horizon {horizon} must be after settlement and on or before maturity")
    st = build_structure(ts)
    yf = _yf_fn(ts, st.schedule)
    days = _days_fn(ts)
    idx = next(i for i, p in enumerate(st.periods) if p.acc_end > settle)
    cur = st.periods[idx]
    ex = ts.ex_coupon_days > 0 and settle >= cur.acc_end - timedelta(days=ts.ex_coupon_days) and cur.rate > 0
    if cur.rate == 0:
        accrued = ZERO
    elif ex:
        accrued = -cur.notional * cur.rate * yf(settle, cur.acc_end)
    else:
        accrued = cur.notional * cur.rate * yf(cur.acc_start, settle)

    dates: list[date] = []
    amounts: list[Fraction] = []
    for j in range(idx, len(st.periods)):
        p = st.periods[j]
        coupon = ZERO if (j == idx and ex) else p.coupon
        if horizon is not None and p.acc_end >= end:
            if p.acc_end > end:  # redeemed inside the period: pay accrued coupon to horizon
                coupon = ZERO if p.rate == 0 else p.notional * p.rate * yf(p.acc_start, end)
            hp = horizon_price if horizon_price is not None else HUNDRED
            dates.append(end)
            amounts.append(coupon + p.notional * hp / HUNDRED)
            break
        amt = coupon + p.principal
        if amt:
            dates.append(p.acc_end)
            amounts.append(amt)
    q0 = st.time_grid.position(settle, days)
    times = tuple(st.time_grid.position(d, days) - q0 for d in dates)
    return PricingInput(settle, tuple(dates), times, tuple(amounts), ts.yield_frequency, accrued, ex)


def cashflow_table(ts: TermSheet, settle: date | None = None) -> list[dict[str, object]]:
    """Full schedule for display: every period with dates, rate, notional, coupon, principal."""
    st = build_structure(ts)
    rows = []
    for p in st.periods:
        if settle is not None and p.acc_end <= settle:
            continue
        rows.append(
            {
                "accrual_start": p.acc_start.isoformat(),
                "accrual_end": p.acc_end.isoformat(),
                "payment_date": p.pay_date.isoformat(),
                "rate": float(p.rate),
                "notional": float(p.notional),
                "coupon": float(p.coupon),
                "principal": float(p.principal),
                "total": float(p.coupon + p.principal),
                "regular": p.regular,
            }
        )
    return rows


def is_icma(ts: TermSheet) -> bool:
    return ts.day_count is DayCount.ACT_ACT_ICMA
