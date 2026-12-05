"""Batched yield solver: masked Newton in L = ln(1 + y/f), bisection fallback.

Why it converges (the defense argument):
  P(L) = sum a_i exp(-t_i L) with a_i > 0, t_i >= 0 is strictly decreasing and convex.
  Jensen: P(L) >= A exp(-t_bar L) with A = sum a_i and t_bar = sum a_i t_i / A, so the seed
  L0 = ln(A / P*) / t_bar satisfies P(L0) >= P*: it lies left of the root. For a convex
  decreasing function the tangent lies below the curve, so each Newton iterate stays left of
  the root and increases monotonically to it (quadratic convergence near the root).
  Lanes that still fail (non-finite, or degenerate t = 0) go to a vectorized bisection on a
  bracket that is checked, and are flagged if unsolvable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fast import F64, Batch, _sums

EPS = np.finfo(F64).eps


@dataclass
class SolveResult:
    yield_: np.ndarray
    iterations: np.ndarray
    converged: np.ndarray
    fallback: np.ndarray  # True where bisection was used


def solve_yield(b: Batch, clean: np.ndarray, max_iter: int = 50, tol: float = 4 * EPS) -> SolveResult:
    """Yield per bond from its clean price: L = ln(1 + y/f), then y = f * expm1(L)."""
    clean = np.asarray(clean, dtype=F64)
    L, iters, conv, failed = solve_log_rate(b, clean + b.accrued, clean > 0, max_iter, tol)
    y = np.where(conv, b.freq * np.expm1(L), np.nan)
    return SolveResult(y, iters, conv, failed)


def solve_log_rate(
    b: Batch, target: np.ndarray, extra_valid: np.ndarray | None = None, max_iter: int = 50, tol: float = 4 * EPS
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve sum_j a_j exp(-t_j L) = target per lane. Returns (L, iterations, converged, used_bisection).

    Shared by the yield solver (L = ln(1+y/f)) and the Z-spread solver (L = s, with a_j already
    discounted on the curve): both are positive sums of exponentials, so the same proof applies.
    """
    target = np.asarray(target, dtype=F64)
    total = b.amounts.sum(axis=0) if b.width else np.zeros(b.n)
    weighted = (b.amounts * b.times).sum(axis=0) if b.width else np.zeros(b.n)
    valid = (target > 0) & (total > 0) & (weighted > 0)
    if extra_valid is not None:
        valid &= extra_valid
    with np.errstate(divide="ignore", invalid="ignore"):
        tbar = weighted / total
        L = np.where(valid, np.log(total / target) / tbar, 0.0)
    active = valid.copy()
    iters = np.zeros(b.n, dtype=np.int64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_iter):
            if not active.any():
                break
            s0, s1, _ = _sums(b, L, order=1)
            step = (s0 - target) / s1
            ok = np.isfinite(step)
            upd = active & ok
            L = np.where(upd, L + step, L)
            iters += upd
            done = upd & (np.abs(step) <= tol * np.maximum(1.0, np.abs(L)))
            active &= ~done & ok
    failed = valid & (active | ~np.isfinite(L))
    if failed.any():
        L = np.where(failed, _bisect(b, target, failed), L)
    conv = valid & np.isfinite(L)
    return np.where(conv, L, np.nan), iters, conv, failed


def _bisect(b: Batch, target: np.ndarray, mask: np.ndarray, iters: int = 200) -> np.ndarray:
    tmax = b.times.max(axis=0, initial=0.0)
    tmin = np.where(b.amounts > 0, b.times, np.inf).min(axis=0, initial=np.inf)
    lo = -600.0 / np.maximum(tmax, 1e-12)  # keeps exp(-t L) <= e^600 (finite)
    hi = 700.0 / np.clip(tmin, 1e-12, 1e300)  # first flow discounted by >= e^-700
    with np.errstate(over="ignore", invalid="ignore"):
        p_lo = _sums(b, lo, order=0)[0]
        p_hi = _sums(b, hi, order=0)[0]
        bracketed = mask & (p_lo >= target) & (p_hi <= target)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            pm = _sums(b, mid, order=0)[0]
            left = pm > target
            lo = np.where(bracketed & left, mid, lo)
            hi = np.where(bracketed & ~left, mid, hi)
    return np.where(bracketed, 0.5 * (lo + hi), np.nan)
