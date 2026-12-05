"""Curves, Z-spread and elasticity: invariants, oracle parity, typed errors."""

from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from strategies import bond_and_settle
from yubi_bond import fast
from yubi_bond.cashflows import pricing_input
from yubi_bond.curves import (
    Interp,
    ZeroCurve,
    curve_from_dict,
    dirty_on_curve,
    interp_zero,
    oracle_dirty,
    oracle_zspread,
    spline_second_derivatives,
    zspread,
    zspread_batch,
)
from yubi_bond.elasticity import fit_demand, optimal_quote, synthetic_rfq, yield_elasticity
from yubi_bond.engine import price, price_on_curve
from yubi_bond.errors import InvalidCurve, InvalidDemandData, InvalidPrice
from yubi_bond.instruments import TermSheet
from yubi_bond.oracle import CTX

D = date
PILLARS = [(0.25, 0.060), (0.5, 0.062), (1, 0.064), (2, 0.066), (5, 0.069), (10, 0.071), (30, 0.072)]
BOND = TermSheet(D(2021, 3, 15), D(2031, 3, 15), Decimal("0.0725"), 2)
SETTLE = D(2025, 6, 17)


@pytest.mark.parametrize("interp", list(Interp))
def test_curve_hits_pillars_exactly_and_is_flat_outside(interp):
    c = ZeroCurve.from_pillars(PILLARS, interp)
    for t, r in PILLARS:
        assert c.zero_rate(Decimal(str(t))) == Decimal(str(r))
        assert c.zero_rate_f(t) == pytest.approx(r, abs=1e-15)
    assert c.zero_rate(Decimal("0.01")) == Decimal("0.060")
    assert c.zero_rate(Decimal(50)) == Decimal("0.072")
    np.testing.assert_allclose(c.zero_rates_np(np.array([0.01, 3.3, 40.0])),
                               [c.zero_rate_f(0.01), c.zero_rate_f(3.3), c.zero_rate_f(40.0)], atol=1e-15)


def test_log_linear_has_piecewise_constant_forwards():
    c = ZeroCurve.from_pillars(PILLARS, Interp.LOG_LINEAR)
    with localcontext(CTX):
        # forward between 2y and 5y: (z5*5 - z2*2)/3, constant at any two inner points
        fwd = (Decimal("0.069") * 5 - Decimal("0.066") * 2) / 3
        for a, b in ((Decimal("2.5"), Decimal("3")), (Decimal("3.7"), Decimal("4.9"))):
            f = (c.zero_rate(b) * b - c.zero_rate(a) * a) / (b - a)
            assert abs(f - fwd) < Decimal("1e-45")


def test_natural_spline_end_conditions_and_continuity():
    xs = [Decimal(str(t)) for t, _ in PILLARS]
    ys = [Decimal(str(r)) for _, r in PILLARS]
    with localcontext(CTX):
        m = spline_second_derivatives(xs, ys)
        assert m[0] == 0 and m[-1] == 0
        # first derivative is continuous at an inner knot (left and right difference quotients agree)
        h = Decimal("1e-20")
        k = xs[3]
        left = (interp_zero(xs, ys, m, Interp.CUBIC, k) - interp_zero(xs, ys, m, Interp.CUBIC, k - h)) / h
        right = (interp_zero(xs, ys, m, Interp.CUBIC, k + h) - interp_zero(xs, ys, m, Interp.CUBIC, k)) / h
        assert abs(left - right) < Decimal("1e-15")


@pytest.mark.parametrize("interp", list(Interp))
def test_bootstrapped_par_curve_reprices_par_bonds_exactly(interp):
    c = ZeroCurve.from_par_yields([1, 2, 5, 10], ["0.065", "0.067", "0.070", "0.072"], 2, interp)
    par = ZeroCurve.from_pillars([(1, "0.065"), (2, "0.067"), (5, "0.070"), (10, "0.072")], Interp.LINEAR)
    with localcontext(CTX):
        for n in (1, 3, 8, 20):
            cpn = par.zero_rate(Decimal(n) / 2) / 2
            pv = sum(cpn * c.discount(Decimal(k) / 2) for k in range(1, n + 1)) + c.discount(Decimal(n) / 2)
            assert abs(pv - 1) < Decimal("1e-40")


def test_flat_curve_zspread_matches_continuous_yield():
    """On a flat curve z, the Z-spread s satisfies z + s = continuously compounded yield (ACT/365F time)."""
    c = ZeroCurve.from_pillars([(1, "0.05")])
    zero = TermSheet(D(2024, 1, 1), D(2029, 1, 1), Decimal(0), 0, compounding=1, day_count=__import__(
        "yubi_bond").DayCount.ACT_365F)
    pi = pricing_input(zero, D(2024, 1, 1))
    t = Fraction((D(2029, 1, 1) - D(2024, 1, 1)).days, 365)
    with localcontext(CTX):
        clean = 100 * (-(Decimal("0.07")) * Decimal(t.numerator) / Decimal(t.denominator)).exp()
    s = oracle_zspread(pi, c, clean)
    assert abs(s - Decimal("0.02")) < Decimal("1e-40")


@pytest.mark.parametrize("interp", list(Interp))
def test_zspread_round_trip_and_oracle_parity(interp):
    c = ZeroCurve.from_pillars(PILLARS, interp)
    pi = pricing_input(BOND, SETTLE)
    so = oracle_zspread(pi, c, "98.75")
    assert abs(float(so) - zspread(pi, c, 98.75)) < 1e-12
    assert abs(float(so) - zspread_batch([pi], c, np.array([98.75]))[0]) < 1e-12
    assert abs(float(oracle_dirty(pi, c, so)) - (98.75 + float(pi.accrued))) < 1e-12
    r = price_on_curve(BOND, SETTLE, c, zspread=float(so))
    assert r["clean"] == pytest.approx(98.75, abs=1e-10)


@given(bond_and_settle(plain=True, max_years=30), st.sampled_from(list(Interp)),
       st.floats(-0.02, 0.05, allow_nan=False))
def test_zspread_property_fast_vs_oracle(bs, interp, s_true):
    ts, settle = bs
    pi = pricing_input(ts, settle)
    assume(pi.amounts and max(pi.times) > 0)
    c = ZeroCurve.from_pillars(PILLARS, interp)
    clean = float(oracle_dirty(pi, c, repr(s_true))) - float(pi.accrued)
    assume(clean > 0.5)
    so = float(oracle_zspread(pi, c, repr(clean)))
    assert abs(so - s_true) < 1e-9  # float clean price rounding bounds this
    assert abs(zspread(pi, c, clean) - so) < 1e-11
    assert abs(dirty_on_curve(pi, c, so) - float(oracle_dirty(pi, c, repr(so)))) < 1e-9


def test_zspread_batch_many_bonds_matches_scalar():
    from yubi_bond.io import generate_sample, quote_from_row

    c = ZeroCurve.from_pillars(PILLARS, Interp.CUBIC)
    quotes = [quote_from_row(r) for r in generate_sample(200, seed=5)]
    pis = [pricing_input(q.term_sheet, q.settlement) for q in quotes]
    cleans = np.array([price(q.term_sheet, q.settlement, yield_=q.yield_)["clean"] for q in quotes])
    sb = zspread_batch(pis, c, cleans)
    for p, cl, s in zip(pis, cleans, sb, strict=True):
        if cl > 0 and np.isfinite(s):
            assert abs(s - zspread(p, c, float(cl))) < 1e-11


def test_curve_validation_typed_errors():
    with pytest.raises(InvalidCurve):
        ZeroCurve.from_pillars([(1, 0.05), (1, 0.06)])
    with pytest.raises(InvalidCurve):
        ZeroCurve.from_pillars([(0, 0.05)])
    with pytest.raises(InvalidCurve):
        ZeroCurve.from_pillars([(1, 1.5)])
    with pytest.raises(InvalidCurve):
        ZeroCurve.from_pillars([(1, "abc")])
    with pytest.raises(InvalidCurve):
        curve_from_dict({"interp": "QUADRATIC", "pillars": [[1, 0.05]]})
    with pytest.raises(InvalidCurve):
        curve_from_dict({})
    with pytest.raises(InvalidPrice):
        zspread(pricing_input(BOND, SETTLE), ZeroCurve.from_pillars(PILLARS), 0.0)


def test_yield_elasticity_matches_log_derivative():
    pi = pricing_input(BOND, SETTLE)
    y, h = 0.068, 1e-7
    b = fast.pack([pi])
    r = fast.analytics(b, np.array([y]))
    eps = yield_elasticity(y, r["modified"][0])
    pu = fast.dirty_price(b, np.array([y * (1 + h)]))[0]
    pd = fast.dirty_price(b, np.array([y * (1 - h)]))[0]
    fd = (np.log(pu) - np.log(pd)) / (np.log1p(h) - np.log1p(-h))
    assert eps == pytest.approx(fd, rel=1e-6)
    assert price(BOND, SETTLE, yield_=y)["elasticity"] == pytest.approx(eps, rel=1e-12)


def test_demand_fit_recovers_true_elasticity_and_is_deterministic():
    p, q = synthetic_rfq(2000, seed=1, true_epsilon=-45.0)
    fit = fit_demand(p, q, 100.0)
    lo, hi = fit.epsilon_ci95
    assert lo < -45.0 < hi
    assert fit.optimal_price == pytest.approx(100 * fit.epsilon / (1 + fit.epsilon))
    assert fit.optimal_price_ci95[0] < fit.optimal_price < fit.optimal_price_ci95[1]
    assert fit_demand(*synthetic_rfq(2000, seed=1, true_epsilon=-45.0), 100.0) == fit


def test_profit_maximizing_quote_is_lerner_rule():
    eps, c = -20.0, 100.0
    p_star = optimal_quote(eps, c)
    profit = lambda p: (p - c) * p**eps  # noqa: E731
    grid = np.linspace(100.5, 110, 20001)
    assert grid[np.argmax(profit(grid))] == pytest.approx(p_star, abs=1e-3)
    assert optimal_quote(-0.8, c) is None  # inelastic demand: no finite optimum
    assert optimal_quote(-1.0, c) is None


def test_demand_fit_typed_errors():
    with pytest.raises(InvalidDemandData):
        fit_demand([100.0] * 40, [1.0] * 40)  # identical prices
    with pytest.raises(InvalidDemandData):
        fit_demand([100.0, 101.0], [1.0, 2.0])  # too few
    with pytest.raises(InvalidDemandData):
        fit_demand(np.linspace(100, 102, 40), np.r_[np.ones(39), -1.0])  # non-positive quantity
