"""Benchmarks: single-bond latency percentiles, batch throughput, baselines.

Kernel throughput uses synthetic struct-of-arrays batches generated with NumPy (regular
bonds, 2-60 flows), so 1e6 bonds can be measured without first building 1e6 schedules in
Python; end-to-end throughput (term sheet -> schedule -> price) is measured separately.
"""

from __future__ import annotations

import math
import os
import platform
import time
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np

from . import fast, oracle
from .cashflows import build_structure, pricing_input
from .daycount import DayCount
from .engine import _float_flows, price
from .instruments import TermSheet
from .io import generate_sample, quote_from_row
from .parallel import price_quotes
from .solver import solve_yield

SEED = 20261204
REF_BOND = TermSheet(date(2021, 3, 15), date(2031, 3, 15), Decimal("0.0725"), 2, DayCount.ACT_ACT_ICMA)
REF_SETTLE = date(2025, 6, 17)


def environment() -> dict[str, Any]:
    return {
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": SEED,
    }


def _ram_gb() -> float | None:
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        import ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = MemStatus()
        m.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))  # type: ignore[attr-defined]
        return round(m.ullTotalPhys / 2**30, 1)
    except Exception:  # noqa: BLE001 - informational only
        return None


def _pct(samples_ns: list[int]) -> dict[str, float]:
    a = np.array(samples_ns, dtype=np.float64) / 1000.0
    return {"p50_us": float(np.percentile(a, 50)), "p95_us": float(np.percentile(a, 95)),
            "p99_us": float(np.percentile(a, 99)), "runs": len(samples_ns)}


def _time_runs(fn, runs: int) -> dict[str, float]:  # noqa: ANN001
    for _ in range(min(200, runs)):
        fn()
    out = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        fn()
        out.append(time.perf_counter_ns() - t0)
    return _pct(out)


def latency(runs: int = 10_000) -> dict[str, dict[str, float]]:
    pi = pricing_input(REF_BOND, REF_SETTLE)
    b = fast.pack([pi])
    y = np.array([0.068])
    clean = fast.analytics(b, y)["clean"]
    res = {
        "API price() from yield, warm cache": _time_runs(lambda: price(REF_BOND, REF_SETTLE, yield_=0.068), runs),
        "API yield from clean price, warm cache": _time_runs(
            lambda: price(REF_BOND, REF_SETTLE, clean=float(clean[0])), runs),
        "vectorized kernel, batch of 1": _time_runs(lambda: fast.analytics(b, y), runs),
    }

    def cold() -> None:
        build_structure.cache_clear()
        pricing_input.cache_clear()
        _float_flows.cache_clear()
        price(REF_BOND, REF_SETTLE, yield_=0.068)

    res["API price(), cold (schedule rebuilt)"] = _time_runs(cold, max(1000, runs // 10))
    res["oracle price+greeks (Decimal)"] = _time_runs(lambda: oracle.analytics(pi, Decimal("0.068")), 500)
    return res


def synthetic_batch(n: int, rng: np.random.Generator) -> tuple[fast.Batch, np.ndarray]:
    """Regular fixed-coupon bonds: k = 2..60 flows at t = w, w+1, ...; returns batch and yields."""
    k = rng.integers(2, 61, n)
    w = rng.uniform(0.0, 1.0, n)
    f = rng.choice(np.array([1.0, 2.0, 4.0]), n)
    cpn = rng.integers(0, 1500, n) / 10000.0 * 100.0 / f
    width = 60
    j = np.arange(width)[:, None]
    mask = j < k[None, :]
    times = np.where(mask, w[None, :] + j, 0.0)
    amounts = np.where(mask, cpn[None, :], 0.0) + np.where(j == (k - 1)[None, :], 100.0, 0.0)
    b = fast.Batch(np.ascontiguousarray(times), np.ascontiguousarray(amounts), f, cpn * (1 - w), k)
    return b, rng.uniform(-0.005, 0.15, n)


def throughput(sizes: tuple[int, ...] = (1_000, 100_000, 1_000_000), block: int = 65_536) -> list[dict[str, Any]]:
    rng = np.random.default_rng(SEED)
    rows = []
    for n in sizes:
        t_price = t_solve = 0.0
        done = 0
        while done < n:
            m = min(block, n - done)
            b, y = synthetic_batch(m, rng)
            t0 = time.perf_counter()
            res = fast.analytics(b, y)
            t1 = time.perf_counter()
            sr = solve_yield(b, res["clean"])
            fast.analytics(b, sr.yield_)
            t2 = time.perf_counter()
            t_price += t1 - t0
            t_solve += t2 - t1
            done += m
        rows.append({"bonds": n, "price_greeks_per_s": n / t_price, "yield_solve_greeks_per_s": n / t_solve,
                     "price_secs": t_price, "solve_secs": t_solve})
    return rows


def naive_baseline(n: int = 2_000) -> dict[str, float]:
    """Pure-Python loop, math.exp per cash flow (what a straightforward implementation does)."""
    rng = np.random.default_rng(SEED)
    b, y = synthetic_batch(n, rng)
    T, A = b.times.T.tolist(), b.amounts.T.tolist()
    f, ys = b.freq.tolist(), y.tolist()
    t0 = time.perf_counter()
    for i in range(n):
        L = math.log1p(ys[i] / f[i])
        s0 = s1 = s2 = 0.0
        for t, a in zip(T[i], A[i], strict=True):
            if a:
                pv = a * math.exp(-t * L)
                s0 += pv
                s1 += pv * t
                s2 += pv * t * (t + 1)
    naive = n / (time.perf_counter() - t0)
    t0 = time.perf_counter()
    fast.analytics(b, y)
    vec = n / (time.perf_counter() - t0)
    pis = [pricing_input(REF_BOND, REF_SETTLE)] * 200
    t0 = time.perf_counter()
    for p in pis:
        oracle.analytics(p, Decimal("0.068"))
    orc = len(pis) / (time.perf_counter() - t0)
    return {"naive_python_per_s": naive, "vectorized_per_s": vec, "oracle_per_s": orc,
            "speedup_vs_naive": vec / naive, "speedup_vs_oracle": vec / orc}


def end_to_end(n: int = 10_000, workers: int | None = None) -> list[dict[str, Any]]:
    """Full pipeline (term sheet parse -> schedule -> cash flows -> price) on the sample universe."""
    quotes = [quote_from_row(r) for r in generate_sample(n, seed=SEED)]
    out = []
    for w in sorted({1, workers or (os.cpu_count() or 1)}):
        build_structure.cache_clear()
        pricing_input.cache_clear()
        t0 = time.perf_counter()
        price_quotes(quotes, workers=w)
        dt = time.perf_counter() - t0
        out.append({"bonds": n, "workers": w, "secs": dt, "bonds_per_s": n / dt})
    return out


def run_all(quick: bool = False) -> dict[str, Any]:
    return {
        "environment": environment(),
        "latency": latency(2_000 if quick else 10_000),
        "throughput": throughput((1_000, 100_000) if quick else (1_000, 100_000, 1_000_000)),
        "baseline": naive_baseline(),
        "end_to_end": end_to_end(2_000 if quick else 5_000),
    }


def to_markdown(r: dict[str, Any]) -> str:
    env = r["environment"]
    lines = [
        f"Environment: {env['cpu']} ({env['logical_cpus']} logical CPUs), RAM {env['ram_gb']} GB, {env['os']}, "
        f"Python {env['python']}, NumPy {env['numpy']}, seed {env['seed']}",
        "",
        "| Single-bond latency | p50 (us) | p95 (us) | p99 (us) | runs |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in r["latency"].items():
        lines.append(f"| {k} | {v['p50_us']:.1f} | {v['p95_us']:.1f} | {v['p99_us']:.1f} | {v['runs']} |")
    lines += ["", "| Batch size | price+Greeks (bonds/s) | yield solve+Greeks (bonds/s) |", "|---:|---:|---:|"]
    for row in r["throughput"]:
        lines.append(f"| {row['bonds']:,} | {row['price_greeks_per_s']:,.0f} "
                     f"| {row['yield_solve_greeks_per_s']:,.0f} |")
    bl = r["baseline"]
    lines += [
        "",
        "| Baseline (price+Greeks) | bonds/s | vectorized speedup |",
        "|---|---:|---:|",
        f"| Naive Python loop | {bl['naive_python_per_s']:,.0f} | {bl['speedup_vs_naive']:,.0f}x |",
        f"| Decimal oracle | {bl['oracle_per_s']:,.0f} | {bl['speedup_vs_oracle']:,.0f}x |",
        "",
        "| End-to-end (term sheet -> price) | workers | secs | bonds/s |",
        "|---:|---:|---:|---:|",
    ]
    for row in r["end_to_end"]:
        lines.append(f"| {row['bonds']:,} | {row['workers']} | {row['secs']:.2f} | {row['bonds_per_s']:,.0f} |")
    return "\n".join(lines)
