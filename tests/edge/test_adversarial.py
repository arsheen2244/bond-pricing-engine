"""Adversarial edges (plan section 5, item 15) and typed input validation (section 4)."""

from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from yubi_bond import fast, oracle
from yubi_bond.cashflows import pricing_input
from yubi_bond.daycount import DayCount
from yubi_bond.engine import price
from yubi_bond.errors import (
    InvalidPrice,
    InvalidTermSheet,
    InvalidYield,
    SettlementError,
    UnknownCalendar,
    UnknownDayCount,
    YieldUndefined,
)
from yubi_bond.instruments import TermSheet
from yubi_bond.solver import solve_yield

D = date
BASE = dict(issue_date=D(2020, 1, 15), maturity_date=D(2030, 1, 15), coupon_rate=Decimal("0.07"), frequency=2)


def both(ts, settle, y):
    pi = pricing_input(ts, settle)
    o = oracle.analytics(pi, Decimal(str(y)))
    f = fast.analytics(fast.pack([pi]), np.array([y]))
    return pi, o, {k: v[0] for k, v in f.items()}


def test_bond_maturing_tomorrow():
    ts = TermSheet(**BASE)
    pi, o, f = both(ts, D(2030, 1, 14), 0.05)
    assert len(pi.amounts) == 1 and pi.amounts[0] == 103.5
    assert abs(float(o.dirty) - f["dirty"]) < 1e-12
    y = solve_yield(fast.pack([pi]), np.array([f["clean"]])).yield_[0]
    assert abs(y - 0.05) < 1e-10


def test_settlement_on_coupon_date_has_zero_accrued():
    pi = pricing_input(TermSheet(**BASE), D(2025, 7, 15))
    assert pi.accrued == 0 and pi.times[0] == 1


def test_hundred_year_monthly_bond():
    ts = TermSheet(D(2025, 1, 31), D(2125, 1, 31), Decimal("0.045"), 12, DayCount.ACT_ACT_ICMA)
    pi, o, f = both(ts, D(2025, 6, 17), 0.05)
    assert len(pi.times) == 1196
    assert abs(float(o.clean) - f["clean"]) < 1e-9
    assert abs(float(o.convexity) - f["convexity"]) / float(o.convexity) < 1e-12


@pytest.mark.parametrize("y", [-0.02, 5.0])
def test_extreme_yields_minus_2pct_and_500pct(y):
    ts = TermSheet(**BASE)
    pi, o, f = both(ts, D(2024, 3, 1), y)
    assert abs(float(o.clean) - f["clean"]) < 1e-9
    assert abs(float(oracle.yield_from_clean(pi, o.clean)) - y) < 1e-25
    sy = solve_yield(fast.pack([pi]), np.array([f["clean"]])).yield_[0]
    assert abs(sy - y) < 1e-9 * max(1, abs(y))


def test_yield_at_or_below_minus_f_rejected():
    pi = pricing_input(TermSheet(**BASE), D(2024, 3, 1))
    with pytest.raises(InvalidYield):
        oracle.analytics(pi, Decimal(-2))
    assert np.isnan(fast.analytics(fast.pack([pi]), np.array([-2.5]))["dirty"][0])


def test_one_day_stub():
    ts = TermSheet(D(2024, 1, 14), D(2026, 1, 15), Decimal("0.06"), 2, DayCount.ACT_ACT_ICMA)
    pi = pricing_input(ts, D(2024, 1, 14))
    # first coupon: 1 day of a 184-day notional period (15-Jul-2023 -> 15-Jan-2024)
    assert pi.amounts[0] == Fraction(3, 184)  # 100 * 6% / 2 * (1/184)
    assert pi.times[0] == Fraction(1, 184)


@pytest.mark.parametrize("issue", [D(2024, 2, 29), D(2020, 2, 29)])
def test_leap_day_issue_eom(issue):
    ts = TermSheet(issue, D(2034, 2, 28), Decimal("0.05"), 2, DayCount.THIRTY_E_360_ISDA, eom=True)
    pi, o, f = both(ts, issue + timedelta(days=100), 0.055)
    assert abs(float(o.clean) - f["clean"]) < 1e-9
    assert all(d.day in (28, 29, 31) for d in pi.dates)


def test_ex_coupon_negative_accrued_and_continuous_clean():
    ts = TermSheet(**BASE, ex_coupon_days=7)
    before = price(ts, D(2025, 7, 7), yield_=0.07)
    ex = price(ts, D(2025, 7, 8), yield_=0.07)
    assert ex["ex_coupon"] and ex["accrued"] < 0
    assert ex["accrued"] == pytest.approx(-3.5 * 7 / 181, abs=1e-12)
    assert abs(ex["clean"] - before["clean"]) < 0.01  # no jump in the clean price


def test_thirty_e_zero_time_flow_yield_undefined():
    # 30E/360: settle 30-Jan, maturity 31-Jan -> 0 day-count days to the final flow
    ts = TermSheet(D(2020, 1, 31), D(2025, 1, 31), Decimal("0.05"), 2, DayCount.THIRTY_E_360)
    pi = pricing_input(ts, D(2025, 1, 30))
    assert pi.times == (0,)
    with pytest.raises(YieldUndefined):
        oracle.yield_from_clean(pi, Decimal(100))
    assert np.isnan(solve_yield(fast.pack([pi]), np.array([100.0])).yield_[0])


@pytest.mark.parametrize("settle", [D(2030, 1, 15), D(2031, 1, 1), D(2019, 12, 31)])
def test_settlement_outside_life(settle):
    with pytest.raises(SettlementError):
        pricing_input(TermSheet(**BASE), settle)


def test_zero_or_negative_price():
    pi = pricing_input(TermSheet(**BASE), D(2024, 3, 1))
    for px in (Decimal(0), Decimal(-5), -float(pi.accrued) - 1e-3):
        with pytest.raises(InvalidPrice):
            oracle.yield_from_clean(pi, px)
    sr = solve_yield(fast.pack([pi]), np.array([-10.0]))
    assert not sr.converged[0] and np.isnan(sr.yield_[0])


@pytest.mark.parametrize(
    "kw,err",
    [
        (dict(coupon_rate=Decimal("1.5")), InvalidTermSheet),
        (dict(coupon_rate=Decimal("-0.01")), InvalidTermSheet),
        (dict(frequency=3), InvalidTermSheet),
        (dict(maturity_date=D(2019, 1, 1)), InvalidTermSheet),
        (dict(calendar="XX"), UnknownCalendar),
        (dict(redemption=Decimal(0)), InvalidTermSheet),
        (dict(amortization=((D(2025, 1, 15), Decimal(100)),)), InvalidTermSheet),
        (dict(calls=((D(2040, 1, 15), Decimal(100)),)), InvalidTermSheet),
    ],
)
def test_typed_validation_errors(kw, err):
    with pytest.raises(err):
        TermSheet(**{**BASE, **kw})


def test_unknown_day_count_from_dict():
    with pytest.raises(UnknownDayCount):
        TermSheet.from_dict({"issue_date": "2020-01-01", "maturity_date": "2025-01-01", "coupon_rate": "0.05",
                             "day_count": "NL/365"})


def test_feb_30_input_rejected():
    from yubi_bond.errors import InvalidDate

    with pytest.raises(InvalidDate):
        TermSheet.from_dict({"issue_date": "2021-02-30", "maturity_date": "2025-01-01", "coupon_rate": "0.05"})


@pytest.mark.parametrize("engine", ["fast", "oracle"])
def test_single_bond_api_raises_typed_errors_on_both_engines(engine):
    ts = TermSheet(**BASE)
    with pytest.raises(InvalidPrice):
        price(ts, D(2024, 3, 1), clean=-1.0, engine=engine)
    with pytest.raises(InvalidPrice):
        price(ts, D(2024, 3, 1), clean=0.0, engine=engine)
    with pytest.raises(InvalidYield):
        price(ts, D(2024, 3, 1), yield_=-2.5, engine=engine)
    zero_t = TermSheet(D(2020, 1, 31), D(2025, 1, 31), Decimal("0.05"), 2, DayCount.THIRTY_E_360)
    with pytest.raises(YieldUndefined):
        price(zero_t, D(2025, 1, 30), clean=100.0, engine=engine)
