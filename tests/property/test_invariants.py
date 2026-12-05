"""Hypothesis property tests for the pricing invariants (plan section 5, items 1, 3, 5-10, 13)."""

from decimal import Decimal

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st

from strategies import bond_and_settle, term_sheets, yields
from yubi_bond import fast, oracle
from yubi_bond.calendars import BusinessDay, get_calendar
from yubi_bond.cashflows import build_structure, pricing_input
from yubi_bond.solver import solve_yield


def _fast(pi, y):
    return {k: v[0] for k, v in fast.analytics(fast.pack([pi]), np.array([float(y)])).items()}


@given(bond_and_settle(), yields)
def test_round_trip_yield_price_yield(bs, y):
    ts, settle = bs
    pi = pricing_input(ts, settle)
    assume(pi.amounts and max(pi.times) > 0)
    # oracle: exact round trip
    clean = oracle.clean_price(pi, y)
    assume(clean + oracle.dec(pi.accrued) > 0)
    assert abs(oracle.yield_from_clean(pi, clean) - y) < Decimal("1e-30")
    # fast engine: y -> P -> y within 1e-10 and P -> y -> P within 1e-9
    b = fast.pack([pi])
    p = fast.analytics(b, np.array([float(y)]))["clean"]
    y2 = solve_yield(b, p).yield_[0]
    assert abs(y2 - float(y)) < 1e-10
    p2 = fast.analytics(b, np.array([y2]))["clean"][0]
    assert abs(p2 - p[0]) < 1e-9


@given(bond_and_settle(), yields, st.decimals(Decimal("0.0001"), Decimal("0.05"), places=4))
def test_price_strictly_decreasing_in_yield(bs, y, dy):
    ts, settle = bs
    pi = pricing_input(ts, settle)
    assume(max(pi.times, default=0) > 0)
    assert oracle.dirty_price(pi, y + dy) < oracle.dirty_price(pi, y)


@given(bond_and_settle(), yields)
def test_convexity_nonnegative_and_dirty_identity(bs, y):
    ts, settle = bs
    pi = pricing_input(ts, settle)
    r = _fast(pi, y)
    assert r["convexity"] >= 0
    assert abs(r["dirty"] - (r["clean"] + r["accrued"])) <= 1e-12 * max(1.0, abs(r["dirty"]))


@given(bond_and_settle(max_years=30), yields)
def test_duration_and_convexity_match_finite_differences(bs, y):
    ts, settle = bs
    pi = pricing_input(ts, settle)
    assume(max(pi.times, default=0) > 0)
    h = Decimal("1e-8")
    p0, pu, pd = (oracle.dirty_price(pi, y + s) for s in (0, h, -h))
    fd_mod = -(pu - pd) / (2 * h * p0)
    fd_conv = (pu - 2 * p0 + pd) / (h * h * p0)
    r = _fast(pi, y)
    assert abs(r["modified"] - float(fd_mod)) <= 1e-9 * max(1.0, abs(r["modified"]))
    assert abs(r["convexity"] - float(fd_conv)) <= 1e-6 * max(1.0, abs(r["convexity"]))


@given(term_sheets())
def test_cash_flow_sums(ts):
    st_ = build_structure(ts)
    principal = sum(p.principal for p in st_.periods)
    assert principal == 100 * (ts.redemption / 100)  # bullet: full redemption at maturity
    for p in st_.periods:
        assert p.coupon >= 0
        if p.rate == 0:
            assert p.coupon == 0


@given(term_sheets())
def test_schedule_invariants(ts):
    st_ = build_structure(ts)
    dates = st_.schedule.dates
    assert dates[0] == ts.issue_date and dates[-1] == ts.maturity_date
    assert all(a < b for a, b in zip(dates, dates[1:], strict=False))
    cal = get_calendar(ts.calendar)
    for p in st_.periods:
        if ts.business_day is not BusinessDay.UNADJUSTED:
            assert cal.is_business_day(p.pay_date)
        if ts.business_day in (BusinessDay.MODIFIED_FOLLOWING, BusinessDay.MODIFIED_PRECEDING):
            assert p.pay_date.month == p.acc_end.month


@given(bond_and_settle(), yields)
def test_cache_hit_equals_cache_miss(bs, y):
    ts, settle = bs
    pricing_input.cache_clear()
    build_structure.cache_clear()
    miss = oracle.dirty_price(pricing_input(ts, settle), y)
    hit = oracle.dirty_price(pricing_input(ts, settle), y)
    assert miss == hit
    assert pricing_input.cache_info().hits >= 1
