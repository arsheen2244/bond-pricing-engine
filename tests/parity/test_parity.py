"""Fast engine vs Decimal oracle on seeded random bonds.

Default size keeps `make test` quick; `PARITY_N=1000000 make parity` runs the full proof
(see scripts/parity.py, which shards the oracle across processes).
"""

import os

import numpy as np

from yubi_bond.parity import parity_report

N = int(os.environ.get("PARITY_N", "400"))
PRICE_TOL = 1e-9  # per 100 face
YIELD_TOL = 1e-10


def test_fast_matches_oracle_on_random_universe():
    rep = parity_report(N, seed=7, workers=1)
    assert rep["n_priced"] >= 0.9 * N
    assert rep["max_abs_price_err"] < PRICE_TOL, rep
    assert rep["max_abs_yield_err"] < YIELD_TOL, rep
    assert rep["max_rel_greek_err"] < 1e-9, rep
    assert np.isfinite(rep["max_abs_price_err"])
