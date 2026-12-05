"""Day-count golden vectors.

30/360 family: hand-derived from the ISDA 2006 4.16(f)-(h) rules and the SIA rule, covering
every Feb-28/29 and 30/31 combination. ACT/ACT: the four worked examples in the ISDA paper
"EMU and Market Conventions: Recent Developments" (ISDA vs ICMA columns).
"""

from datetime import date
from fractions import Fraction

import pytest

from yubi_bond.daycount import DayCount, days_30_360, year_fraction
from yubi_bond.errors import UnknownDayCount
from yubi_bond.schedule import QuasiGrid

D = date
# (d1, d2, Bond Basis, 30/360 US, 30E/360, 30E/360 ISDA [d2 not maturity])
THIRTY_VECTORS = [
    (D(2007, 1, 15), D(2007, 1, 30), 15, 15, 15, 15),
    (D(2007, 1, 15), D(2007, 2, 15), 30, 30, 30, 30),
    (D(2007, 1, 15), D(2007, 7, 15), 180, 180, 180, 180),
    (D(2007, 9, 30), D(2008, 3, 31), 180, 180, 180, 180),
    (D(2007, 9, 30), D(2007, 10, 31), 30, 30, 30, 30),
    (D(2007, 9, 30), D(2008, 9, 30), 360, 360, 360, 360),
    (D(2007, 1, 15), D(2007, 1, 31), 16, 16, 15, 15),
    (D(2007, 1, 31), D(2007, 2, 28), 28, 28, 28, 30),
    (D(2007, 2, 28), D(2007, 3, 31), 33, 30, 32, 30),
    (D(2006, 8, 31), D(2007, 2, 28), 178, 178, 178, 180),
    (D(2007, 2, 28), D(2007, 8, 31), 183, 180, 182, 180),
    (D(2007, 2, 14), D(2007, 2, 28), 14, 14, 14, 16),
    (D(2007, 2, 26), D(2008, 2, 29), 363, 363, 363, 364),
    (D(2008, 2, 29), D(2009, 2, 28), 359, 360, 359, 360),
    (D(2008, 2, 29), D(2008, 3, 30), 31, 30, 31, 30),
    (D(2008, 2, 29), D(2008, 3, 31), 32, 30, 31, 30),
    (D(2007, 2, 28), D(2007, 3, 5), 7, 5, 7, 5),
    (D(2007, 10, 31), D(2007, 11, 28), 28, 28, 28, 28),
    (D(2007, 8, 31), D(2008, 2, 29), 179, 179, 179, 180),
    (D(2008, 2, 29), D(2008, 8, 31), 182, 180, 181, 180),
    (D(2008, 2, 29), D(2008, 8, 30), 181, 180, 181, 180),
    (D(2008, 8, 31), D(2009, 2, 28), 178, 178, 178, 180),
    (D(2009, 2, 28), D(2009, 8, 31), 183, 180, 182, 180),
]


@pytest.mark.parametrize("d1,d2,bb,us,e,eisda", THIRTY_VECTORS)
def test_thirty_360_family(d1, d2, bb, us, e, eisda):
    assert days_30_360(DayCount.THIRTY_360_BOND, d1, d2) == bb
    assert days_30_360(DayCount.THIRTY_360_US, d1, d2) == us
    assert days_30_360(DayCount.THIRTY_E_360, d1, d2) == e
    assert days_30_360(DayCount.THIRTY_E_360_ISDA, d1, d2, maturity=D(2099, 1, 1)) == eisda
    assert year_fraction(DayCount.THIRTY_E_360, d1, d2) == Fraction(e, 360)


def test_30e_360_isda_february_maturity_not_adjusted():
    mat = D(2009, 2, 28)
    assert days_30_360(DayCount.THIRTY_E_360_ISDA, D(2008, 8, 31), mat, maturity=mat) == 178
    assert days_30_360(DayCount.THIRTY_E_360_ISDA, D(2008, 8, 31), mat, maturity=D(2010, 1, 1)) == 180


# ISDA "EMU and Market Conventions" examples: (start, end, grid anchor, months, eom, freq, ISDA, ICMA)
ACT_ACT_EXAMPLES = [
    # 1. Regular semi-annual period
    (D(2003, 11, 1), D(2004, 5, 1), D(2004, 5, 1), 6, False, 2,
     Fraction(61, 365) + Fraction(121, 366), Fraction(1, 2), "0.49772438056", "0.50000000000"),
    # 2. Short first period, annual, regular date 1-Jul
    (D(1999, 2, 1), D(1999, 7, 1), D(1999, 7, 1), 12, False, 1,
     Fraction(150, 365), Fraction(150, 365), "0.41095890410", "0.41095890410"),
    # 3. Long first period, semi-annual, regular dates 15-Jan / 15-Jul
    (D(2002, 8, 15), D(2003, 7, 15), D(2003, 7, 15), 6, False, 2,
     Fraction(334, 365), (Fraction(153, 184) + 1) / 2, "0.91506849315", "0.91576086957"),
    # 4. Long final period, quarterly, end-of-month roll from 30-Nov
    (D(1999, 11, 30), D(2000, 4, 30), D(1999, 11, 30), 3, True, 4,
     Fraction(32, 365) + Fraction(120, 366), Fraction(91, 364) + Fraction(61, 368),
     "0.41554008534", "0.41576086957"),
]


@pytest.mark.parametrize("a,b,anchor,months,eom,f,isda,icma,isda_pub,icma_pub", ACT_ACT_EXAMPLES)
def test_act_act_isda_and_icma(a, b, anchor, months, eom, f, isda, icma, isda_pub, icma_pub):
    assert year_fraction(DayCount.ACT_ACT_ISDA, a, b) == isda
    grid = QuasiGrid(anchor, months, eom)
    assert year_fraction(DayCount.ACT_ACT_ICMA, a, b, grid=grid, frequency=f) == icma
    # exact rationals above are the golden values; published decimals are quoted to 11 dp
    assert abs(float(isda) - float(isda_pub)) <= 1e-11
    assert abs(float(icma) - float(icma_pub)) <= 1e-11


def test_act_fixed():
    assert year_fraction(DayCount.ACT_360, D(2024, 1, 1), D(2024, 12, 31)) == Fraction(365, 360)
    assert year_fraction(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == Fraction(366, 365)


def test_act_act_isda_multi_year_and_leap():
    yf = year_fraction(DayCount.ACT_ACT_ISDA, D(2023, 7, 1), D(2026, 3, 1))
    # 2023 part (184/365) + full 2024 and 2025 + 2026 part (59/365)
    assert yf == Fraction(184, 365) + 2 + Fraction(59, 365)
    assert year_fraction(DayCount.ACT_ACT_ISDA, D(2024, 1, 1), D(2025, 1, 1)) == 1


def test_parse_aliases_and_unknown():
    assert DayCount.parse("act/365") is DayCount.ACT_365F
    assert DayCount.parse("30/360 bond basis") is DayCount.THIRTY_360_BOND
    assert DayCount.parse("ACT/ACT ISMA") is DayCount.ACT_ACT_ICMA
    with pytest.raises(UnknownDayCount):
        DayCount.parse("BUS/252")


def test_icma_requires_grid():
    with pytest.raises(UnknownDayCount):
        year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 1, 1), D(2024, 2, 1))
