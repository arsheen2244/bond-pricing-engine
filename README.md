# Yubi Challenge P1: High-Precision Bond Pricing Engine

A deterministic bond pricer with **two engines that check each other**:

- **Oracle:** 50-digit `Decimal`, textbook formulas, slow and authoritative.
- **Fast engine:** NumPy float64 struct-of-arrays for batches, plus a scalar path for single bonds.

The parity harness proves they agree to **< 1e-9 per 100 face** in price and **< 1e-10** in yield. Measured: about 3e-13 and 6e-14.

## Quick start

```bash
make install        # pinned, hash-verified deps (requirements.lock)
make run            # < 3 min: sample -> both engines -> parity -> Z-spread -> elasticity -> determinism -> benchmarks
make test           # 167 tests: golden, Hypothesis property, parity, adversarial edges, determinism, API
make api            # HTTP API + UI on http://localhost:8000 (OpenAPI docs at /docs)
make docker-run     # the same `make run` inside the digest-pinned, non-root container
make docker-api     # API + UI from the container
```

Windows without `make`: `python tasks.py run|test|lint|bench|parity|api|ci`.

## Flow

```mermaid
flowchart LR
  A[Term sheet<br/>CSV / JSON / CLI] --> B[TermSheet<br/>validated, typed errors]
  B --> C[schedule.py<br/>quasi-coupon grid,<br/>stubs, EOM, BDC]
  C --> D[cashflows.py<br/>exact Fractions:<br/>amounts, times, accrued]
  D --> E[oracle.py<br/>Decimal 50 digits]
  D --> F[fast.py + solver.py<br/>float64 SoA, batched Newton]
  E --> G{parity.py<br/>error bound}
  F --> G
  F --> H[parallel.py<br/>fixed chunks, any #workers,<br/>byte-identical output]
  H --> I[results.csv / summary.json / BENCHMARKS.md]
```

Both engines consume **the same exact `PricingInput`**: cash-flow amounts and discount times as `Fraction`s. The parity test therefore isolates the arithmetic, while the golden and property tests prove the date logic.

## Reading `make run` output

| Line | Meaning |
|---|---|
| `Priced N/N bonds ... rejected with typed errors` | Every input row is either priced or carries a typed error code in the `error` column |
| `Round trip y -> P -> y: max \|dy\|` | Fast engine, yield → price → yield, over the whole universe |
| `Parity: max \|dP\|, max \|dy\|, max rel Greek err` | Fast vs Decimal oracle; must be < 1e-9 / 1e-10 or the run fails |
| `Z-spread parity: max \|ds\|` | Fast vs oracle Z-spread off a bootstrapped cubic par curve; must be < 1e-10 or the run fails |
| `Demand elasticity: eps (95% CI); P*` | Log-log fit on seeded synthetic RFQs (true ε = -60) and the profit-maximizing quote |
| `Determinism (1/2/4 workers): IDENTICAL sha256 ...` | Output hash for 1, 2 and 4 workers; a mismatch fails the run |
| Benchmark tables | Latency p50/p95/p99, throughput at 1e3/1e5/1e6, baselines, end-to-end |

Files in `results/`:
- `results.csv`: per bond, `yield, clean, dirty, accrued, macaulay, modified, convexity, dv01, error`.
- `summary.json`: all metrics, including environment and hashes.
- `BENCHMARKS.md`
- `input_bonds.csv`: the exact inputs.

Price a single bond:

```bash
PYTHONPATH=src python -m yubi_bond price --issue 2021-03-15 --maturity 2031-03-15 --coupon 0.0725 \
    --freq 2 --day-count "ACT/ACT ICMA" --calendar IN --settle 2025-06-17 --clean 98.75 --cashflows
```

Price a CSV batch (same columns as `data/sample/bonds.csv`, with either `yield` or `clean_price` per row):

```bash
PYTHONPATH=src python -m yubi_bond batch data/sample/bonds.csv -o results/out.csv -w 8
```

Z-spread of one bond against a curve file (`{"interp": "CUBIC", "pillars": [[years, zero_rate], ...]}`):

```bash
PYTHONPATH=src python -m yubi_bond zspread --issue 2020-01-15 --maturity 2030-01-15 --coupon 0.07     --settle 2024-03-01 --clean 98.5 --curve curve.json
```

Demand elasticity from a `price,quantity` CSV (or seeded synthetic RFQs when `--csv` is omitted):

```bash
PYTHONPATH=src python -m yubi_bond elasticity --csv rfqs.csv --cost 100.0
```

### HTTP API (`make api`)

| Endpoint | Body | Returns |
|---|---|---|
| `GET /` | | The UI: term-sheet form, metrics, price/yield chart, cash-flow table |
| `POST /price` | `{"term_sheet": {...}, "settlement_date": "2025-06-17", "yield": 0.068}` or `"clean_price": 98.75`; `"engine": "fast"\|"oracle"` | Price, yield, Greeks, YTC/YTP/YTW, cash flows |
| `POST /batch` | `{"rows": [<bonds.csv rows>], "workers": 4}` (up to 200,000 rows) | Per-row results; bad rows carry an `error` code |
| `POST /zspread` | Bond plus `"curve"` and `"clean_price"` or `"zspread"` | Z-spread (decimal and bp), model prices |
| `POST /elasticity` | `{"prices": [...], "quantities": [...], "marginal_cost": 100}` | ε with standard error and 95% CI, R², optimal quote with CI |
| `GET /health` | | Status and version |

Invalid input returns HTTP 422 with `{"error": "<CODE>", "detail": "..."}`, using the same typed codes as the CLI (`INVALID_PRICE`, `UNKNOWN_DAY_COUNT`, `INVALID_CURVE`, ...).

## What is covered

| Area | Implemented |
|---|---|
| Day counts | 30/360 Bond Basis, 30/360 US (SIA, Feb EOM rules), 30E/360, 30E/360 ISDA, ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA (including long and short stubs via the quasi-coupon grid) |
| Calendars | Weekends, US (SIFMA-style, Easter computed), India (rule-based national days plus a declared-holiday CSV). Pluggable via `register_calendar` |
| Business days | Following, Modified Following, Preceding, Modified Preceding, Unadjusted; T+n settlement |
| Schedules | Annual/semi/quarterly/monthly; short/long first/last stubs; EOM roll; no day drift (each date computed from the anchor) |
| Instruments | Fixed, zero coupon, step-up, amortizing, callable (YTC, YTW), puttable (YTP), redemption ≠ 100, ex-coupon (negative accrued), fixed or day-count coupon mode |
| Outputs | Clean, dirty, accrued, YTM ↔ price, Macaulay and modified duration, DV01, convexity, yield elasticity `dlnP/dlny = -y·D_mod`, cash-flow table |
| Curves | Zero curves from pillars or bootstrapped from par yields (Decimal); linear, log-linear (piecewise-flat forwards) and natural cubic spline on zero rates; Z-spread both ways, batched |
| Demand elasticity | `ln Q = ln a + ε ln P` by OLS on ≥ 30 RFQs; standard error, 95% CI, R²; profit-maximizing quote `P* = c·ε/(1+ε)` for ε < -1; its CI maps the ε CI endpoints through the monotone P*(ε) |
| Interfaces | CLI (`price`, `batch`, `zspread`, `elasticity`, `run`, `parity`, `bench`, `sample`, `api`), FastAPI, single-page UI with no external assets |

## Numerics (defense notes)

- **Times on the quasi-coupon grid.** `t_i = Q(d_i) - Q(settle)` with `Q(x) = k + days(q_k, x)/days(q_k, q_{k+1})`. The same `Q` gives ACT/ACT ICMA year fractions: `(Q(b) - Q(a))/f`. That one formula covers regular periods, short stubs and long stubs.
- **Solver.** Newton in `L = ln(1+y/f)`. Price `P(L) = Σ a_i e^{-t_i L}` is decreasing and convex. Jensen's inequality gives a seed `L0 = ln(Σa/P)/t̄` that lies left of the root, so Newton increases monotonically to the root and never overshoots. A vectorized bisection fallback handles degenerate lanes.
- **Determinism.** Each bond's sum is a fixed left fold over its cash-flow slots, and padding adds exact zeros. Chunking does not depend on the worker count, so the output is byte-identical with 1, 2 or 4 workers (hash-checked in `make run` and the tests). There is no wall clock, locale or unseeded randomness.
- **Money.** The oracle uses `Decimal` with an explicit `Context(prec=50, ROUND_HALF_EVEN)` and never the global context. Cash flows are exact `Fraction`s.

## Tests (`tests/`)

| Suite | Proves |
|---|---|
| `golden/` | 23 hand-derived 30/360-family vectors (every Feb-28/29 and 30/31 case); ISDA ACT/ACT ISDA vs ICMA worked examples as exact rationals; textbook bond; par bond = 100 exactly for all 8 day counts × 4 frequencies; zero-coupon closed form; between-coupon annuity closed form; committed oracle outputs for 200 seeded bonds |
| `property/` | Hypothesis (derandomized): round trip, strict monotonicity, convexity ≥ 0, dirty = clean + accrued, analytic duration and convexity vs finite differences, cash-flow sums, schedule invariants (increasing dates, business-day payments, Modified Following stays in month), cache hit = cache miss |
| `parity/` | Fast vs oracle on seeded random bonds (`PARITY_N`; `make parity` runs 100k sharded) |
| `edge/` | Bond maturing tomorrow, settlement on a coupon date, 100-year monthly bond, yields of -2% and 500%, one-day stub, leap-day issue, ex-coupon, 30E/360 zero-time flow (typed `YieldUndefined`), invalid inputs → typed errors |
| `unit/` | Calendars, Easter, BDCs, schedules, step-up/amortizing/callable/puttable, determinism across 1/2/4 workers, width independence, curves (interpolation, bootstrap reprices par bonds, Z-spread fast vs oracle), elasticity (recovers ε, optimal quote), API (every endpoint, typed 422s) |

## Not implemented

- Floating-rate notes (optional in the brief).
- Option-adjusted pricing of callables: calls and puts are handled by yield-to-call/put/worst, not a rate model.

See `SUBMISSION.md` for the write-up and `AI_LOG.md` for every AI mistake caught.
