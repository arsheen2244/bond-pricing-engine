from datetime import date
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from yubi_bond import fast, oracle
from yubi_bond.cashflows import build_structure, pricing_input
from yubi_bond.daycount import DayCount
from yubi_bond.engine import price
from yubi_bond.instruments import CouponMode, TermSheet
from yubi_bond.io import generate_sample, quote_from_row
from yubi_bond.parallel import price_quotes, result_hash

D = date
BASE = dict(issue_date=D(2020, 1, 15), maturity_date=D(2030, 1, 15), coupon_rate=Decimal("0.06"), frequency=2)


def test_step_up_coupons():
    ts = TermSheet(**BASE, coupon_steps=((D(2025, 1, 15), Decimal("0.08")),))
    st = build_structure(ts)
    assert [p.coupon for p in st.periods[9:11]] == [3, 4]


def test_amortizing_bond_coupons_on_outstanding():
    ts = TermSheet(**BASE, amortization=((D(2026, 1, 15), Decimal(25)), (D(2028, 1, 15), Decimal(25))))
    st = build_structure(ts)
    assert sum(p.principal for p in st.periods) == 100
    last = st.periods[-1]
    assert last.notional == 50 and last.coupon == Decimal(50) * Decimal("0.03") and last.principal == 50
    # a par amortizer still prices at par on a coupon date
    pi = pricing_input(ts, D(2024, 1, 15))
    assert abs(oracle.clean_price(pi, Decimal("0.06")) - 100) < Decimal("1e-40")


def test_amortization_must_fall_on_coupon_dates():
    from yubi_bond.errors import InvalidTermSheet

    with pytest.raises(InvalidTermSheet):
        build_structure(TermSheet(**BASE, amortization=((D(2026, 2, 1), Decimal(10)),)))


def test_daycount_coupon_mode_act365():
    ts = TermSheet(**{**BASE, "day_count": DayCount.ACT_365F, "coupon_mode": CouponMode.DAYCOUNT})
    p = build_structure(ts).periods[0]  # 15-Jan-2020 -> 15-Jul-2020 = 182 days
    assert p.coupon == Fraction(6) * Fraction(182, 365)


def test_callable_yield_to_worst():
    ts = TermSheet(**BASE, calls=((D(2026, 1, 15), Decimal(101)), (D(2028, 1, 15), Decimal(100))))
    r = price(ts, D(2024, 1, 15), clean=106.0)  # premium bond: issuer likely to call
    ytcs = [c["yield"] for c in r["yield_to_call"]]
    assert len(ytcs) == 2 and r["yield_to_worst"] == min(r["yield"], *ytcs)
    assert r["yield_to_worst"] < r["yield"]
    # yield to call on a coupon date equals a bullet bond maturing on the call date at the call price
    bullet = TermSheet(**{**BASE, "maturity_date": D(2028, 1, 15)})
    assert r["yield_to_call"][1]["yield"] == pytest.approx(price(bullet, D(2024, 1, 15), clean=106.0)["yield"],
                                                          abs=1e-12)


def test_call_inside_coupon_period_pays_accrued():
    ts = TermSheet(**BASE, calls=((D(2026, 4, 15), Decimal(100)),))
    pi = pricing_input(ts, D(2024, 1, 15), D(2026, 4, 15), Fraction(100))
    assert pi.dates[-1] == D(2026, 4, 15)
    assert pi.amounts[-1] == 100 + Fraction(3) * Fraction(90, 181)


def test_puttable_reports_yield_to_put():
    ts = TermSheet(**BASE, puts=((D(2027, 1, 15), Decimal(100)),))
    r = price(ts, D(2024, 1, 15), clean=94.0)
    assert r["yield_to_put"][0]["yield"] > r["yield"]  # discount bond: put improves yield
    assert r["yield_to_worst"] == r["yield"]  # puts never lower YTW


def test_determinism_across_worker_counts():
    rows = generate_sample(600, seed=11)
    quotes = [quote_from_row(r) for r in rows]
    hashes = {w: result_hash(price_quotes(quotes, workers=w, chunk=64)) for w in (1, 2, 4)}
    assert len(set(hashes.values())) == 1, hashes
    # chunking independence: different chunk size, same bytes
    assert result_hash(price_quotes(quotes, workers=1, chunk=600)) == hashes[1]


def test_batch_matches_single_bond_api():
    rows = generate_sample(50, seed=3)
    quotes = [quote_from_row(r) for r in rows]
    res = price_quotes(quotes)
    for i, q in enumerate(quotes):
        if res["error"][i]:
            continue
        single = price(q.term_sheet, q.settlement, yield_=q.yield_)
        # single-bond API uses the scalar path (math.exp), batch uses NumPy: equal to ~1 ulp
        assert res["clean"][i] == pytest.approx(single["clean"], abs=1e-11)


def test_fast_pack_width_independence():
    pis = [pricing_input(TermSheet(**BASE), D(2024, 3, 1))]
    a = fast.analytics(fast.pack(pis), np.array([0.05]))
    b = fast.analytics(fast.pack(pis, width=500), np.array([0.05]))
    for k in a:
        assert a[k].tobytes() == b[k].tobytes()
