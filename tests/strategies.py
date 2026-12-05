"""Hypothesis strategies shared by the property, parity and edge suites."""

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import strategies as st

from yubi_bond.calendars import BusinessDay
from yubi_bond.dates import add_months
from yubi_bond.daycount import DayCount
from yubi_bond.instruments import CouponMode, TermSheet
from yubi_bond.schedule import Stub


@st.composite
def term_sheets(draw, plain: bool = False, max_years: int = 40):
    """Random valid term sheets. ``plain`` = fixed-coupon bullet with no features."""
    issue = draw(st.dates(date(1995, 1, 1), date(2035, 12, 31)))
    years = draw(st.integers(1, max_years))
    extra = draw(st.integers(0, 300)) if draw(st.booleans()) else 0
    maturity = add_months(issue, 12 * years) + timedelta(days=extra)
    freq = draw(st.sampled_from([1, 2, 4, 12] if plain else [0, 1, 2, 2, 4, 12]))
    rate = Decimal(draw(st.integers(0, 2000))) / 10000 if freq else Decimal(0)
    dcs = list(DayCount) if freq else [d for d in DayCount if d is not DayCount.ACT_ACT_ICMA]
    kw = dict(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=rate,
        frequency=freq,
        day_count=draw(st.sampled_from(dcs)),
        calendar=draw(st.sampled_from(["WEEKENDS", "US", "IN"])),
        business_day=draw(st.sampled_from(list(BusinessDay))),
        stub=draw(st.sampled_from(list(Stub))),
        eom=draw(st.booleans()),
        compounding=0 if freq else draw(st.sampled_from([1, 2, 4])),
    )
    if not plain:
        kw["coupon_mode"] = draw(st.sampled_from(list(CouponMode)))
        kw["ex_coupon_days"] = draw(st.sampled_from([0, 0, 0, 7, 15])) if freq else 0
    return TermSheet(**kw)


@st.composite
def bond_and_settle(draw, plain: bool = False, max_years: int = 40):
    ts = draw(term_sheets(plain=plain, max_years=max_years))
    span = (ts.maturity_date - ts.issue_date).days
    settle = ts.issue_date + timedelta(days=draw(st.integers(0, span - 1)))
    return ts, settle


yields = st.decimals(min_value=Decimal("-0.01"), max_value=Decimal("0.30"), places=6)
