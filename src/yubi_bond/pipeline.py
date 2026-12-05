"""`make run`: sample -> both engines -> parity -> Z-spread -> elasticity -> determinism -> benchmarks."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import bench
from .cashflows import pricing_input
from .curves import ZeroCurve, oracle_zspread, zspread_batch
from .elasticity import fit_demand, synthetic_rfq
from .io import INPUT_COLUMNS, RESULT_COLUMNS, generate_sample, quote_from_row, write_json, write_rows
from .parallel import price_quotes, result_hash
from .parity import parity_report

ROOT = Path(__file__).resolve().parents[2]


_T0 = [time.perf_counter()]


def _log(msg: str) -> None:
    now = time.perf_counter()
    print(f"{msg}" if not msg.startswith("[") else f"{msg}  (+{now - _T0[0]:.1f}s)", flush=True)


def run(n: int | None = None, parity_n: int | None = None, out_dir: str | Path | None = None,
        quick: bool = False) -> dict[str, Any]:
    n = n or int(os.environ.get("RUN_N", "20000"))
    parity_n = parity_n or int(os.environ.get("PARITY_N", "2000"))
    out = Path(out_dir or ROOT / "results")
    workers = int(os.environ.get("WORKERS", str(min(8, os.cpu_count() or 1))))
    t_start = time.perf_counter()
    _T0[0] = t_start

    _log(f"[1/8] generating {n:,} seeded sample bonds")
    rows = generate_sample(n, seed=bench.SEED)
    write_rows(out / "input_bonds.csv", rows, INPUT_COLUMNS)
    quotes = [quote_from_row(r) for r in rows]

    _log(f"[2/8] fast engine: price from yield ({workers} workers)")
    t0 = time.perf_counter()
    res = price_quotes(quotes, workers=workers)
    t_price = time.perf_counter() - t0

    _log("[3/8] fast engine: yield from price (round trip)")
    px_quotes = [q.__class__(q.id, q.term_sheet, q.settlement, None, float(c), q.error)
                 for q, c in zip(quotes, res["clean"], strict=True)]
    rt = price_quotes([q if np.isfinite(q.clean) else quotes[i] for i, q in enumerate(px_quotes)], workers=workers)
    ok = np.array([not e for e in res["error"]]) & np.isfinite(res["clean"])
    rt_err = float(np.nanmax(np.abs(rt["yield"][ok] - res["yield"][ok]))) if ok.any() else float("nan")

    _log(f"[4/8] parity vs Decimal oracle on {parity_n:,} bonds")
    par = parity_report(parity_n, seed=7, workers=workers)

    zn = min(int(os.environ.get("ZSPREAD_N", "300")), int(ok.sum()))
    _log(f"[5/8] Z-spread off a bootstrapped cubic par curve: fast vs oracle on {zn:,} bonds")
    curve = ZeroCurve.from_par_yields([0.5, 1, 2, 3, 5, 7, 10, 20, 30, 50, 100],
                                      ["0.0640", "0.0650", "0.0665", "0.0675", "0.0690", "0.0700",
                                       "0.0710", "0.0720", "0.0725", "0.0725", "0.0725"], 2, "CUBIC")
    zidx = [i for i in range(n) if ok[i]][:zn]
    zpis = [pricing_input(quotes[i].term_sheet, quotes[i].settlement) for i in zidx]
    zfast = zspread_batch(zpis, curve, res["clean"][zidx])
    zerr = 0.0
    for pi, i, sf in zip(zpis, zidx, zfast, strict=True):
        zerr = max(zerr, abs(float(oracle_zspread(pi, curve, float(res["clean"][i]))) - sf))

    _log("[6/8] demand elasticity on seeded synthetic RFQs (true epsilon = -60)")
    fit = fit_demand(*synthetic_rfq(), marginal_cost=100.0)

    _log("[7/8] determinism: output hash with 1, 2 and 4 workers")
    det_n = min(n, int(os.environ.get("DET_N", "4000")))
    hashes = {str(w): result_hash(price_quotes(quotes[:det_n], workers=w, chunk=512)) for w in (1, 2, 4)}
    deterministic = len(set(hashes.values())) == 1

    _log("[8/8] benchmarks")
    b = bench.run_all(quick=quick)
    _log("[done] benchmarks")

    out_rows = []
    for i, q in enumerate(quotes):
        r = {"id": q.id, **{c: (f"{res[c][i]:.12f}" if np.isfinite(res[c][i]) else "") for c in RESULT_COLUMNS}}
        r["error"] = res["error"][i]
        out_rows.append(r)
    write_rows(out / "results.csv", out_rows, ["id", *RESULT_COLUMNS, "error"])
    summary = {
        "bonds": n,
        "priced": int(ok.sum()),
        "rejected_with_typed_error": int((~ok).sum()),
        "price_secs": t_price,
        "round_trip_max_abs_yield_err": rt_err,
        "parity": par,
        "zspread": {"n": zn, "max_abs_spread_err": zerr, "curve": curve.to_dict()},
        "elasticity": fit.to_dict(),
        "determinism": {"hashes": hashes, "identical": deterministic},
        "benchmarks": b,
        "total_secs": time.perf_counter() - t_start,
    }
    write_json(out / "summary.json", summary)
    md = bench.to_markdown(b)
    (out / "BENCHMARKS.md").write_text(md + "\n", encoding="utf-8")

    _log("")
    _log(f"Priced {int(ok.sum()):,}/{n:,} bonds in {t_price:.2f}s; {int((~ok).sum())} rejected with typed errors")
    _log(f"Round trip y -> P -> y: max |dy| = {rt_err:.2e}")
    _log(f"Parity ({par['n_priced']:,} bonds): max |dP| = {par['max_abs_price_err']:.2e} per 100, "
         f"max |dy| = {par['max_abs_yield_err']:.2e}, max rel Greek err = {par['max_rel_greek_err']:.2e}")
    _log(f"Z-spread parity ({zn:,} bonds, cubic bootstrapped curve): max |ds| = {zerr:.2e}")
    lo, hi = fit.epsilon_ci95
    _log(f"Demand elasticity: eps = {fit.epsilon:.2f} (95% CI {lo:.2f} to {hi:.2f}); "
         f"profit-maximizing quote P* = {fit.optimal_price:.4f} for cost 100 ({fit.optimal_markup_bp:.0f}bp markup)")
    verdict = "IDENTICAL" if deterministic else "MISMATCH"
    _log(f"Determinism (1/2/4 workers): {verdict} sha256 {next(iter(hashes.values()))[:16]}...")
    _log("")
    _log(md)
    _log(f"\nWrote {out / 'results.csv'}, {out / 'summary.json'}, {out / 'BENCHMARKS.md'} "
         f"({summary['total_secs']:.1f}s total)")
    if (not deterministic or par["max_abs_price_err"] >= 1e-9 or par["max_abs_yield_err"] >= 1e-10
            or not zerr < 1e-10):
        raise SystemExit("FAILED: parity bound or determinism check violated")
    return summary
