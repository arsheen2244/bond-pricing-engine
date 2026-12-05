"""Parity harness: price the same seeded universe with both engines and report the gap.

For every bond: fast price-from-yield vs oracle, fast yield-from-price vs oracle (using the
oracle's own price as the quote), and the analytic Greeks. Errors are reported as maxima
over the universe; the oracle is the reference.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal

import numpy as np

from . import fast, oracle
from .cashflows import pricing_input
from .errors import BondError
from .io import generate_sample, quote_from_row
from .solver import solve_yield

GREEKS = ("macaulay", "modified", "convexity", "dv01")


def _oracle_rows(rows: list[dict]) -> list[tuple]:
    out = []
    for row in rows:
        q = quote_from_row(row)
        if q.error:
            continue
        try:
            pi = pricing_input(q.term_sheet, q.settlement)
            y = Decimal(str(q.yield_))
            r = oracle.analytics(pi, y)
            if r.dirty <= 0 or r.dirty > Decimal("1e12"):
                continue
            out.append((row["id"], pi, y, r))
        except BondError:
            continue
    return out


def parity_report(n: int, seed: int = 7, workers: int = 1, chunk: int = 500) -> dict[str, float]:
    rows = generate_sample(n, seed=seed)
    parts = [rows[i : i + chunk] for i in range(0, len(rows), chunk)]
    if workers > 1 and len(parts) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = [r for part in ex.map(_oracle_rows, parts) for r in part]
    else:
        results = [r for part in parts for r in _oracle_rows(part)]
    max_p = max_y = max_g = 0.0
    worst = ""
    for i in range(0, len(results), 4096):
        block = results[i : i + 4096]
        b = fast.pack([r[1] for r in block])
        ys = np.array([float(r[2]) for r in block])
        fa = fast.analytics(b, ys)
        o_clean = np.array([float(r[3].clean) for r in block])
        dp = np.abs(fa["clean"] - o_clean)
        sy = solve_yield(b, o_clean).yield_
        dy = np.abs(sy - ys)
        rel = np.zeros(len(block))
        for g in GREEKS:
            o = np.array([float(getattr(r[3], g)) for r in block])
            rel = np.maximum(rel, np.abs(fa[g] - o) / np.maximum(1.0, np.abs(o)))
        if dp.max() > max_p:
            max_p, worst = float(dp.max()), block[int(dp.argmax())][0]
        max_y = max(max_y, float(np.nanmax(dy)))
        max_g = max(max_g, float(rel.max()))
    return {
        "n_requested": n,
        "n_priced": len(results),
        "max_abs_price_err": max_p,
        "max_abs_yield_err": max_y,
        "max_rel_greek_err": max_g,
        "worst_price_id": worst,
    }
