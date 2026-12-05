# Yubi Challenge P1: High-Precision Bond Pricing Engine

## Problem Definition

Price bonds from term sheets (clean/dirty/accrued, YTM ↔ price, durations, DV01, convexity, YTC/YTP/YTW, Z-spread, elasticity) reproducibly, provably accurately, and fast enough for 10⁶-bond batches and single-quote latency.

## Solution Approach with use case

Two engines share one exact input. `cashflows.py` turns a validated `TermSheet` into `Fraction` amounts and discount times on the quasi-coupon grid, so stubs, EOM, ex-coupon, step-ups, amortization and call/put horizons are resolved once, exactly.

- **Oracle:** 50-digit `Decimal`, explicit context, authoritative.
- **Fast:** NumPy float64 struct-of-arrays for batches, plus a scalar path for one bond.

Yield solving uses Newton in `L = ln(1+y/f)`. Price is convex and decreasing in `L`, and Jensen's inequality places the seed left of the root, so iteration is monotone with no overshoot; bisection guards degenerate lanes. Z-spread reuses the same proof.

**Use case:** a desk gets an RFQ on a callable 7.25% IN-calendar bond. The UI returns yield, Greeks, YTW, Z-spread over the bootstrapped curve, and a profit-maximizing quote from fitted demand elasticity (ε ≈ −59, so P* = c·ε/(1+ε) ≈ 172bp over fair value).

## User Interface

- **CLI:** `price`, `batch`, `zspread`, `elasticity`, `run`, `parity`, `bench`.
- **FastAPI:** `/price`, `/batch` (≤200k rows), `/zspread`, `/elasticity`, OpenAPI at `/docs`; typed errors return HTTP 422 `{"error": CODE}`.
- **Single-page UI:** no external assets; term-sheet form, metrics, ±300bp price/yield chart, cash-flow table.
- **`make run`:** the whole pipeline in about 90 s.

## System Architecture

`TermSheet` (validated) → `schedule` (grid, BDC, calendars) → `cashflows` (exact) → `oracle` | `fast`+`solver` → `parallel` (fixed 2,048-bond chunks, power-of-two width buckets, ordered `ProcessPoolExecutor.map`) → CSV/JSON/Markdown. `curves.py` and `elasticity.py` sit beside the engines; `api.py` and `cli.py` are thin shells. The Docker image is pinned by digest, runs as non-root and installs from a hash-locked `requirements.lock`.

## Invariants/Concurrency/Edge Conditions

- **Parity:** fast vs oracle on 2,000 seeded bonds, max |ΔP| = 2.3e-13 per 100 (bound 1e-9), |Δy| = 2.8e-14, Greek relative error 2e-15; Z-spread |Δs| = 8.9e-16. A breach fails `make run`.
- **Determinism:** each bond sums in a fixed left fold, padding adds exact zeros, and chunking ignores worker count. The output sha256 is identical for 1, 2 and 4 workers, checked on every run.
- **Hypothesis properties:** round trip, monotonicity, convexity ≥ 0, dirty = clean + accrued, analytic vs finite-difference Greeks, schedule invariants, cache hit = miss.
- **Edges tested:** maturity tomorrow, coupon-date settlement, 100-year monthly bond, yields −2%/500%, one-day stub, leap day, ex-coupon, zero-time flows. Invalid input gives a typed error, never NaN.

## Benchmarks

Measured on an Intel laptop CPU (Family 6 Model 140) with 8 logical CPUs and 15.7 GB RAM, Windows 11, Python 3.12.2, NumPy 2.5.5; full tables are in `results/BENCHMARKS.md`.

| Metric | Result |
|---|---|
| Single bond, yield→price + Greeks | p50 8 us, p99 23 us (10k runs) |
| Single bond, price→yield | p50 24 us, p99 89 us |
| Batch price + Greeks | 973k / 1.07M / 1.02M bonds/s at 1e3 / 1e5 / 1e6 |
| Batch yield solve + Greeks | about 120k bonds/s |
| Vectorized vs naive Python loop | 9× |
| Vectorized vs Decimal oracle | 111× |
| End to end (term sheet → result) | about 1,200 bonds/s per core |

In the Linux container on the same machine, `make run` takes 72 s, and batch pricing reaches 1.77M bonds/s (yield solving 238k/s) at 1e6.

## Trade-Offs and Scalability

- **Exact cash flows in Python** cost throughput but make parity a pure arithmetic test, so every float error is measurable.
- **float64, not float128 or Decimal**, in the fast path: the measured error is four orders below the bound.
- **Yield-to-worst, not option-adjusted spread,** for callables; floating-rate notes are not implemented.
- **Cubic zero splines** can wiggle forwards; log-linear is offered too.

**What breaks first at 10× load:** the term sheet → cash flow stage (about 1.2k bonds/s per core), not the kernel (about 1M/s). Remedies:

1. Cache cash flows across requests (settlement dates repeat).
2. Move schedule generation to Rust or C++, or to NumPy `datetime64` vector arithmetic.
3. Use an Arrow columnar pipeline to remove per-row Python objects.
4. Shard by instrument across machines; fixed chunking keeps results byte-identical.

The yield solver is the next bottleneck; a warm start from the previous day's yield would cut Newton iterations (not yet measured).

## AI Assistance Audit Log

`AI_LOG.md` records ten real AI errors, each caught by a test or measurement: an ISDA golden vector misremembered (148/365 for 150/365), a silent 28-digit `Decimal` context, a zero clean price accepted, per-worker caches causing `MemoryError`, the scalar path returning NaN instead of a typed error, and a "revenue-maximizing" quote that does not exist under constant elasticity (replaced by the Lerner profit rule).
