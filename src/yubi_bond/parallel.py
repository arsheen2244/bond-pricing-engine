"""Deterministic sharded batch pricing.

Quotes are cut into fixed-size chunks (independent of worker count); each chunk is priced
independently and results are concatenated in chunk order. Because a bond's result depends
only on its own cash flows (see :mod:`yubi_bond.fast`), the output is byte-identical for any
number of workers. :func:`result_hash` is the check.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import fast
from .cashflows import pricing_input
from .errors import BondError
from .io import RESULT_COLUMNS, Quote
from .solver import solve_yield

CHUNK = 2048


def price_chunk(quotes: Sequence[Quote]) -> dict[str, np.ndarray | list[str]]:
    """Price one chunk: build cash flows, price-from-yield or solve yield, then Greeks."""
    n = len(quotes)
    errors = [q.error for q in quotes]
    pis = []
    idx = []
    for i, q in enumerate(quotes):
        if q.error:
            continue
        try:
            pis.append(pricing_input(q.term_sheet, q.settlement))
            idx.append(i)
        except BondError as exc:
            errors[i] = f"{exc.code}: {exc}"
    out: dict[str, np.ndarray | list[str]] = {c: np.full(n, np.nan) for c in RESULT_COLUMNS}
    out["iterations"] = np.zeros(n, dtype=np.int64)
    for bucket in fast.width_buckets([len(p.times) for p in pis]):
        _price_bucket([pis[k] for k in bucket], [idx[k] for k in bucket], quotes, out, errors)
    out["error"] = errors
    return out


def _price_bucket(pis, rows, quotes, out, errors) -> None:  # noqa: ANN001
    b = fast.pack(pis)
    sel = np.array(rows)
    ys = np.array([np.nan if quotes[i].yield_ is None else quotes[i].yield_ for i in rows])
    px = np.array([np.nan if quotes[i].clean is None else quotes[i].clean for i in rows])
    need = np.isnan(ys)
    if need.any():
        sub = np.flatnonzero(need)
        sb = fast.Batch(b.times[:, sub], b.amounts[:, sub], b.freq[sub], b.accrued[sub], b.count[sub])
        sr = solve_yield(sb, px[sub])
        ys[sub] = sr.yield_
        out["iterations"][sel[sub]] = sr.iterations
        for k in np.flatnonzero(~sr.converged):
            errors[rows[sub[k]]] = "NO_SOLUTION: yield not solvable for this price"
    res = fast.analytics(b, ys)
    for c in RESULT_COLUMNS:
        out[c][sel] = res[c]


def price_quotes(quotes: Sequence[Quote], workers: int = 1, chunk: int = CHUNK) -> dict[str, np.ndarray | list]:
    chunks = [quotes[i : i + chunk] for i in range(0, len(quotes), chunk)]
    if workers <= 1 or len(chunks) <= 1:
        parts = [price_chunk(c) for c in chunks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(price_chunk, chunks))  # map preserves submission order
    if not parts:
        return {c: np.array([]) for c in [*RESULT_COLUMNS, "iterations"]} | {"error": []}
    merged: dict[str, np.ndarray | list] = {}
    for c in [*RESULT_COLUMNS, "iterations"]:
        merged[c] = np.concatenate([p[c] for p in parts])
    merged["error"] = [e for p in parts for e in p["error"]]
    return merged


def result_hash(res: dict[str, np.ndarray | list]) -> str:
    h = hashlib.sha256()
    for c in [*RESULT_COLUMNS, "iterations"]:
        h.update(np.ascontiguousarray(res[c]).tobytes())
    h.update("\n".join(res["error"]).encode())
    return h.hexdigest()
