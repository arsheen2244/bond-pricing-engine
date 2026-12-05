"""Command line: ``python -m yubi_bond <command>``.

  price   one bond from flags (yield -> price, or --clean -> yield), JSON out
  batch   CSV in -> CSV out (sharded, deterministic)
  run     the full `make run` pipeline
  parity  fast vs oracle report on N seeded bonds
  bench   benchmark tables
  sample  write the seeded sample CSV and oracle expected outputs
  zspread Z-spread of one bond against a curve JSON file
  elasticity  demand-curve fit from a CSV (price,quantity) or seeded synthetic RFQs
  api     start the HTTP API + UI on port 8000
"""

from __future__ import annotations

import argparse
import sys
from decimal import Decimal
from pathlib import Path

from . import oracle
from .cashflows import pricing_input, settlement_date
from .dates import parse_date
from .errors import BondError
from .io import INPUT_COLUMNS, RESULT_COLUMNS, dumps, generate_sample, quote_from_row, read_quotes, write_rows


def _cmd_price(a: argparse.Namespace) -> int:
    from .engine import price
    from .instruments import TermSheet

    ts = TermSheet.from_dict(vars(a))
    settle = parse_date(a.settlement_date) if a.settlement_date else settlement_date(ts, parse_date(a.trade_date))
    res = price(ts, settle, yield_=a.yield_, clean=a.clean, engine=a.engine, cashflows=a.cashflows)
    sys.stdout.buffer.write(dumps(res) + b"\n")
    return 0


def _cmd_batch(a: argparse.Namespace) -> int:
    from .parallel import price_quotes

    quotes = read_quotes(a.input)
    res = price_quotes(quotes, workers=a.workers)
    rows = [{"id": q.id, **{c: res[c][i] for c in RESULT_COLUMNS}, "error": res["error"][i]}
            for i, q in enumerate(quotes)]
    write_rows(a.output, rows, ["id", *RESULT_COLUMNS, "error"])
    bad = sum(1 for e in res["error"] if e)
    print(f"priced {len(quotes) - bad}/{len(quotes)} -> {a.output} ({bad} rejected, see 'error' column)")
    return 0


def _cmd_sample(a: argparse.Namespace) -> int:
    rows = generate_sample(a.n, seed=a.seed)
    out = Path(a.out)
    write_rows(out / "bonds.csv", rows, INPUT_COLUMNS)
    exp = []
    for row in rows:
        q = quote_from_row(row)
        r = oracle.analytics(pricing_input(q.term_sheet, q.settlement), Decimal(str(q.yield_)))
        exp.append({**row, "exp_clean": f"{r.clean:.15f}", "exp_dirty": f"{r.dirty:.15f}",
                    "exp_accrued": f"{r.accrued:.15f}", "exp_modified": f"{r.modified:.15f}",
                    "exp_convexity": f"{r.convexity:.15f}"})
    write_rows(out / "expected.csv", exp,
               [*INPUT_COLUMNS, "exp_clean", "exp_dirty", "exp_accrued", "exp_modified", "exp_convexity"])
    print(f"wrote {len(rows)} bonds to {out / 'bonds.csv'} and oracle outputs to {out / 'expected.csv'}")
    return 0


def _cmd_run(a: argparse.Namespace) -> int:
    from .pipeline import run

    run(n=a.n, parity_n=a.parity_n, quick=a.quick)
    return 0


def _cmd_parity(a: argparse.Namespace) -> int:
    from .parity import parity_report

    rep = parity_report(a.n, seed=a.seed, workers=a.workers)
    print(dumps(rep).decode())
    return 0 if rep["max_abs_price_err"] < 1e-9 and rep["max_abs_yield_err"] < 1e-10 else 1


def _cmd_bench(a: argparse.Namespace) -> int:
    from . import bench

    r = bench.run_all(quick=a.quick)
    print(bench.to_markdown(r))
    return 0


def _cmd_zspread(a: argparse.Namespace) -> int:
    import orjson

    from .curves import curve_from_dict
    from .engine import price_on_curve
    from .instruments import TermSheet

    ts = TermSheet.from_dict(vars(a))
    curve = curve_from_dict(orjson.loads(Path(a.curve).read_bytes()))
    res = price_on_curve(ts, parse_date(a.settlement_date), curve, clean=a.clean, zspread=a.zspread, engine=a.engine)
    sys.stdout.buffer.write(dumps(res) + b"\n")
    return 0


def _cmd_elasticity(a: argparse.Namespace) -> int:
    import csv

    from .elasticity import fit_demand, synthetic_rfq

    if a.csv:
        with Path(a.csv).open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        p, q = [float(r["price"]) for r in rows], [float(r["quantity"]) for r in rows]
    else:
        p, q = synthetic_rfq(a.n, seed=a.seed, marginal_cost=a.cost or 100.0)
    print(dumps(fit_demand(p, q, a.cost if a.cost is not None else (None if a.csv else 100.0)).to_dict()).decode())
    return 0


def _cmd_api(a: argparse.Namespace) -> int:
    import uvicorn

    from .api import app

    uvicorn.run(app, host=a.host, port=a.port)
    return 0


def _add_term_sheet_args(pr: argparse.ArgumentParser) -> None:
    pr.add_argument("--issue", dest="issue_date", required=True)
    pr.add_argument("--maturity", dest="maturity_date", required=True)
    pr.add_argument("--coupon", dest="coupon_rate", default="0", help="annual decimal, 0.0725 = 7.25%%")
    pr.add_argument("--freq", dest="frequency", default=2, type=int)
    pr.add_argument("--day-count", dest="day_count", default="ACT/ACT ICMA")
    pr.add_argument("--calendar", default="WEEKENDS")
    pr.add_argument("--bdc", dest="business_day", default="FOLLOWING")
    pr.add_argument("--stub", default="SHORT_FIRST")
    pr.add_argument("--no-eom", dest="eom", action="store_false")
    pr.add_argument("--coupon-mode", dest="coupon_mode", default="FIXED")
    pr.add_argument("--redemption", default="100")
    pr.add_argument("--ex-days", dest="ex_coupon_days", default=0, type=int)
    pr.add_argument("--settle-days", dest="settlement_days", default=0, type=int)
    pr.add_argument("--compounding", default=0, type=int)
    pr.add_argument("--steps", dest="coupon_steps", default="", help="date:rate;date:rate")
    pr.add_argument("--amortization", default="", help="date:amount;...")
    pr.add_argument("--calls", default="", help="date:price;...")
    pr.add_argument("--puts", default="", help="date:price;...")
    pr.add_argument("--engine", choices=["fast", "oracle"], default="fast")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="yubi_bond", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("price", help="price one bond")
    _add_term_sheet_args(pr)
    g = pr.add_mutually_exclusive_group(required=True)
    g.add_argument("--settle", dest="settlement_date")
    g.add_argument("--trade", dest="trade_date", help="trade date; settles T+settle-days")
    y = pr.add_mutually_exclusive_group(required=True)
    y.add_argument("--yield", dest="yield_", type=float)
    y.add_argument("--clean", type=float)
    pr.add_argument("--cashflows", action="store_true")
    pr.set_defaults(func=_cmd_price)

    ba = sub.add_parser("batch", help="CSV in -> CSV out")
    ba.add_argument("input")
    ba.add_argument("-o", "--output", default="results/batch_results.csv")
    ba.add_argument("-w", "--workers", type=int, default=1)
    ba.set_defaults(func=_cmd_batch)

    sa = sub.add_parser("sample", help="write seeded sample + oracle expected outputs")
    sa.add_argument("-n", type=int, default=200)
    sa.add_argument("--seed", type=int, default=20261204)
    sa.add_argument("--out", default="data/sample")
    sa.set_defaults(func=_cmd_sample)

    ru = sub.add_parser("run", help="full pipeline")
    ru.add_argument("-n", type=int, default=None)
    ru.add_argument("--parity-n", type=int, default=None)
    ru.add_argument("--quick", action="store_true")
    ru.set_defaults(func=_cmd_run)

    pa = sub.add_parser("parity", help="fast vs oracle")
    pa.add_argument("-n", type=int, default=10_000)
    pa.add_argument("--seed", type=int, default=7)
    pa.add_argument("-w", "--workers", type=int, default=8)
    pa.set_defaults(func=_cmd_parity)

    zs = sub.add_parser("zspread", help="Z-spread against a curve JSON file")
    _add_term_sheet_args(zs)
    zs.add_argument("--settle", dest="settlement_date", required=True)
    zs.add_argument("--curve", required=True, help='JSON: {"interp": "CUBIC", "pillars": [[years, rate], ...]}')
    zg = zs.add_mutually_exclusive_group(required=True)
    zg.add_argument("--clean", type=float)
    zg.add_argument("--zspread", type=float)
    zs.set_defaults(func=_cmd_zspread)

    el = sub.add_parser("elasticity", help="demand-curve fit and optimal quote")
    el.add_argument("--csv", help="CSV with columns price,quantity (default: seeded synthetic RFQs)")
    el.add_argument("--cost", type=float, default=None, help="marginal cost / fair value per 100")
    el.add_argument("-n", type=int, default=500)
    el.add_argument("--seed", type=int, default=20261204)
    el.set_defaults(func=_cmd_elasticity)

    ap = sub.add_parser("api", help="HTTP API + UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.set_defaults(func=_cmd_api)

    be = sub.add_parser("bench", help="benchmarks")
    be.add_argument("--quick", action="store_true")
    be.set_defaults(func=_cmd_bench)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except BondError as exc:
        sys.stderr.write(f"error [{exc.code}]: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
