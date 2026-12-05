"""Fast engine: NumPy float64, struct-of-arrays, vectorized across bonds.

Layout: ``times`` and ``amounts`` are (W, N) C-contiguous arrays (cash-flow slot x bond),
zero padded. Each bond's sums are a fixed left fold over its slots
(``acc += a[j] * exp(-t[j] * L)`` for j = 0..W-1). Padding slots add an exact 0.0, so a
bond's result is bit-identical whatever the batch width or the other bonds in the batch;
that is what makes sharded output independent of worker count.

Formulas are identical to :mod:`yubi_bond.oracle`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .cashflows import PricingInput

F64 = np.float64


@dataclass
class Batch:
    times: np.ndarray  # (W, N) periods from settlement
    amounts: np.ndarray  # (W, N) per 100 face
    freq: np.ndarray  # (N,) compounding frequency
    accrued: np.ndarray  # (N,)
    count: np.ndarray  # (N,) number of real cash flows

    @property
    def n(self) -> int:
        return int(self.freq.shape[0])

    @property
    def width(self) -> int:
        return int(self.times.shape[0])


def pack(inputs: Sequence[PricingInput], width: int | None = None) -> Batch:
    """Convert exact pricing inputs to a padded float64 batch (Fraction -> nearest double)."""
    n = len(inputs)
    w = max((len(p.times) for p in inputs), default=0) if width is None else width
    times = np.zeros((w, n), dtype=F64)
    amounts = np.zeros((w, n), dtype=F64)
    for i, p in enumerate(inputs):
        k = len(p.times)
        times[:k, i] = [float(t) for t in p.times]
        amounts[:k, i] = [float(a) for a in p.amounts]
    return Batch(
        times=times,
        amounts=amounts,
        freq=np.array([p.compounding for p in inputs], dtype=F64),
        accrued=np.array([float(p.accrued) for p in inputs], dtype=F64),
        count=np.array([len(p.times) for p in inputs], dtype=np.int64),
    )


def _sums(b: Batch, L: np.ndarray, order: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s0 = np.zeros(b.n, dtype=F64)
    s1 = np.zeros(b.n, dtype=F64)
    s2 = np.zeros(b.n, dtype=F64)
    for j in range(b.width):
        t = b.times[j]
        pv = b.amounts[j] * np.exp(-t * L)
        s0 += pv
        if order >= 1:
            pt = pv * t
            s1 += pt
            if order >= 2:
                s2 += pt * (t + 1.0)
    return s0, s1, s2


def width_buckets(counts: Sequence[int]) -> list[list[int]]:
    """Group bond indices by power-of-two cash-flow count so a 1,200-flow bond does not force
    every bond in its chunk to loop over 1,200 padded slots. Deterministic in its input."""
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(counts):
        groups.setdefault(max(8, 1 << max(0, int(c) - 1).bit_length()), []).append(i)
    return [groups[k] for k in sorted(groups)]


# ---- scalar path: same formulas, plain floats; for single-bond latency (no NumPy call overhead)


def scalar_analytics(times: Sequence[float], amounts: Sequence[float], f: float, accrued: float,
                     y: float) -> dict[str, float]:
    if not y / f > -1.0:
        nan = float("nan")
        return dict.fromkeys(("dirty", "clean", "macaulay", "modified", "convexity", "dv01"), nan) | {
            "yield": y, "accrued": accrued}
    L = math.log1p(y / f)
    s0 = s1 = s2 = 0.0
    for t, a in zip(times, amounts, strict=True):
        pv = a * math.exp(-t * L)
        s0 += pv
        pt = pv * t
        s1 += pt
        s2 += pt * (t + 1.0)
    v = 1.0 + y / f
    mac = s1 / (f * s0)
    mod = mac / v
    return {"yield": y, "dirty": s0, "clean": s0 - accrued, "accrued": accrued, "macaulay": mac,
            "modified": mod, "convexity": s2 / (f * f * v * v * s0), "dv01": mod * s0 / 10000.0}


def scalar_solve(times: Sequence[float], amounts: Sequence[float], f: float, accrued: float, clean: float,
                 max_iter: int = 50) -> float | None:
    """Monotone Newton in L with the Jensen seed (see solver.py). None -> caller falls back."""
    if not clean > 0:
        return None
    L = scalar_solve_log_rate(times, amounts, clean + accrued, max_iter)
    return None if L is None else f * math.expm1(L)


def scalar_solve_log_rate(times: Sequence[float], amounts: Sequence[float], target: float,
                          max_iter: int = 50) -> float | None:
    """Solve sum a_j exp(-t_j L) = target (monotone Newton from the Jensen seed). None if degenerate."""
    total = math.fsum(amounts)
    weighted = math.fsum(a * t for a, t in zip(amounts, times, strict=True))
    if not (target > 0 and total > 0 and weighted > 0):
        return None
    L = math.log(total / target) / (weighted / total)
    tol = 4 * 2.220446049250313e-16
    for _ in range(max_iter):
        s0 = s1 = 0.0
        for t, a in zip(times, amounts, strict=True):
            pv = a * math.exp(-t * L)
            s0 += pv
            s1 += pv * t
        if not (s1 > 0 and math.isfinite(s0)):
            return None
        step = (s0 - target) / s1
        L += step
        if abs(step) <= tol * max(1.0, abs(L)):
            return L
    return None


def log_factor(y: np.ndarray, freq: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        L = np.log1p(np.asarray(y, dtype=F64) / freq)
    return np.where(np.asarray(y) / freq > -1.0, L, np.nan)


def dirty_price(b: Batch, y: np.ndarray) -> np.ndarray:
    return _sums(b, log_factor(y, b.freq), order=0)[0]


def analytics(b: Batch, y: np.ndarray) -> dict[str, np.ndarray]:
    """Price and analytic Greeks in a single pass (no bump-and-reprice)."""
    y = np.asarray(y, dtype=F64)
    f = b.freq
    s0, s1, s2 = _sums(b, log_factor(y, f), order=2)
    v = 1.0 + y / f
    mac = s1 / (f * s0)
    mod = mac / v
    return {
        "yield": y,
        "dirty": s0,
        "clean": s0 - b.accrued,
        "accrued": b.accrued.copy(),
        "macaulay": mac,
        "modified": mod,
        "convexity": s2 / (f * f * v * v * s0),
        "dv01": mod * s0 / 10000.0,
    }
