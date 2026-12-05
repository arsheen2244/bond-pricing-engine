"""Closed-form checks, computed independently of the engine (Decimal annuity formulas)."""

from datetime import date
from decimal import Decimal, localcontext

import numpy as np
import pytest

from yubi_bond import fast, oracle
from yubi_bond.cashflows import pricing_input
from yubi_bond.daycount import DayCount
from yubi_bond.engine import price
from yubi_bond.instruments import TermSheet

D = date


def annuity_price(c: Decimal, y: Decimal, f: int, n: int, w: Decimal) -> Decimal:
    """Dirty price of a regular bond with n coupons left, w = periods to next coupon.

    P = (1+i)^-w * [ C + C * (1 - (1+i)^-(n-1)) / i + 100 (1+i)^-(n-1) ],  i = y/f, C = 100c/f
    """
    with localcontext() as ctx:
        ctx.prec = 50
        i = y / f
        cpn = 100 * c / f
        v = 1 / (1 + i)
        vn1 = v ** (n - 1)
        inner = cpn + 100 * vn1 + (cpn * (1 - vn1) / i if i else cpn * (n - 1))
        return inner * (v**w if w == int(w) else ((1 + i).ln() * -w).exp())


def test_textbook_10y_5pct_at_6pct():
    ts = TermSheet(D(2020, 1, 15), D(2030, 1, 15), Decimal("0.05"), 2)
    r = price(ts, D(2020, 1, 15), yield_="0.06", engine="oracle")
    assert round(r["clean"], 4) == 92.5613
    # settlement on a coupon date: 20 coupons left, next one a full period away, accrued = 0
    exact = annuity_price(Decimal("0.05"), Decimal("0.06"), 2, 20, Decimal(1))
    assert abs(Decimal(repr(r["clean"])) - exact) < Decimal("1e-12")


@pytest.mark.parametrize("dc", list(DayCount))
@pytest.mark.parametrize("f", [1, 2, 4, 12])
def test_par_bond_on_coupon_date_is_exactly_100(dc, f):
    ts = TermSheet(D(2021, 3, 15), D(2031, 3, 15), Decimal("0.0725"), f, dc, eom=False)
    settle = D(2024, 3, 15)
    pi = pricing_input(ts, settle)
    o = oracle.clean_price(pi, Decimal("0.0725"))
    assert abs(o - 100) < Decimal("1e-40")
    fp = fast.analytics(fast.pack([pi]), np.array([0.0725]))["clean"][0]
    assert abs(fp - 100.0) < 1e-11


def test_between_coupon_dates_matches_closed_form_icma():
    ts = TermSheet(D(2020, 1, 15), D(2030, 1, 15), Decimal("0.05"), 2, DayCount.ACT_ACT_ICMA)
    settle = D(2024, 3, 1)  # 46 days into a 182-day period
    with localcontext() as ctx:
        ctx.prec = 50
        w = Decimal(136) / Decimal(182)
        accrued = Decimal("2.5") * 46 / 182
    expected = annuity_price(Decimal("0.05"), Decimal("0.06"), 2, 12, w)
    got = oracle.dirty_price(pricing_input(ts, settle), Decimal("0.06"))
    assert abs(got - expected) < Decimal("1e-40")
    assert abs(oracle.dec(pricing_input(ts, settle).accrued) - accrued) < Decimal("1e-45")


@pytest.mark.parametrize("comp", [1, 2, 4])
def test_zero_coupon_closed_form(comp):
    ts = TermSheet(D(2024, 6, 30), D(2034, 6, 30), Decimal(0), 0, DayCount.ACT_365F, compounding=comp, eom=False)
    for settle, periods in ((D(2024, 6, 30), 10 * comp), (D(2029, 6, 30), 5 * comp)):
        got = oracle.clean_price(pricing_input(ts, settle), Decimal("0.07"))
        with localcontext() as ctx:
            ctx.prec = 50
            expected = 100 / (1 + Decimal("0.07") / comp) ** periods
        assert abs(got - expected) < Decimal("1e-40")


def test_zero_coupon_fractional_period():
    ts = TermSheet(D(2024, 1, 1), D(2027, 1, 1), Decimal(0), 0, DayCount.ACT_ACT_ISDA, compounding=1)
    settle = D(2024, 7, 1)  # 184 days before 1-Jan-2025 in a 366-day quasi period
    with localcontext() as ctx:
        ctx.prec = 50
        t = 2 + Decimal(184) / 366
        expected = 100 * ((Decimal("1.05")).ln() * -t).exp()
    assert abs(oracle.clean_price(pricing_input(ts, settle), Decimal("0.05")) - expected) < Decimal("1e-40")


def test_dirty_equals_clean_plus_accrued():
    ts = TermSheet(D(2019, 5, 31), D(2029, 11, 30), Decimal("0.0612"), 2, DayCount.THIRTY_360_US)
    r = price(ts, D(2024, 2, 14), yield_=0.071)
    assert r["dirty"] == pytest.approx(r["clean"] + r["accrued"], abs=1e-12)


def test_sample_expected_outputs_regression():
    """Committed oracle outputs for the seeded sample universe (out-of-band regression)."""
    import csv
    from pathlib import Path

    from yubi_bond.io import quote_from_row

    path = Path(__file__).resolve().parents[2] / "data" / "sample" / "expected.csv"
    if not path.exists():
        pytest.skip("run `make sample` to create data/sample/expected.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows
    for row in rows:
        q = quote_from_row(row)
        assert not q.error, q.error
        r = price(q.term_sheet, q.settlement, yield_=q.yield_)
        assert r["clean"] == pytest.approx(float(row["exp_clean"]), abs=1e-9)
        assert r["accrued"] == pytest.approx(float(row["exp_accrued"]), abs=1e-12)
        assert r["modified"] == pytest.approx(float(row["exp_modified"]), rel=1e-10)
