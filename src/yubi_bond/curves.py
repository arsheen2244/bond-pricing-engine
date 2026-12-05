"""Zero curves, interpolation, par-yield bootstrapping and Z-spread pricing.

Conventions (stated, not implied):
  * Curve time is ACT/365F years from settlement: ``t = days(settle, date) / 365`` (exact).
  * Zero rates are continuously compounded: ``DF(t) = exp(-z(t) t)``.
  * Z-spread s is a parallel shift of the continuously compounded zero curve:
        P_dirty(s) = sum_i a_i exp(-(z(t_i) + s) t_i)
    which is a positive sum of exponentials in s, so the yield solver's monotone-Newton proof
    (Jensen seed, convex and decreasing) carries over unchanged.
  * Outside the pillar range the zero rate is held flat.

Interpolation (on zero rates unless stated):
  LINEAR      z linear between pillars.
  LOG_LINEAR  ln DF = -z t linear between pillars (piecewise-constant forward rates).
  CUBIC       natural cubic spline through the pillars (second derivative 0 at both ends).

The interpolation formulas are written once, generically over the number type, and run in
``Decimal`` (oracle) and ``float`` (fast path); the parity tests compare the two.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import Enum
from fractions import Fraction
from functools import cached_property
from typing import Any

import numpy as np

from . import fast
from .cashflows import PricingInput
from .errors import InvalidCurve, InvalidPrice
from .oracle import CTX, dec
from .solver import solve_log_rate


class Interp(str, Enum):
    LINEAR = "LINEAR"
    LOG_LINEAR = "LOG_LINEAR"
    CUBIC = "CUBIC"

    @classmethod
    def parse(cls, s: str | Interp) -> Interp:
        if isinstance(s, Interp):
            return s
        try:
            return cls(str(s).strip().upper().replace("-", "_").replace(" ", "_"))
        except ValueError:
            raise InvalidCurve(f"unknown interpolation {s!r}; known: {[i.value for i in cls]}") from None


# ---------------------------------------------------------------- generic interpolation math


def spline_second_derivatives(xs: Sequence[Any], ys: Sequence[Any]) -> list[Any]:
    """Natural cubic spline: solve the tridiagonal system for M_i = z''(x_i), M_0 = M_n = 0.

    Thomas algorithm; uses only + - * /, so it runs identically on float or Decimal.
    """
    n = len(xs)
    zero = ys[0] * 0
    if n < 3:
        return [zero] * n
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    # rows i = 1..n-2: h[i-1] M[i-1] + 2(h[i-1]+h[i]) M[i] + h[i] M[i+1] = 6 (d[i] - d[i-1])
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    diag = [2 * (h[i - 1] + h[i]) for i in range(1, n - 1)]
    rhs = [6 * (d[i] - d[i - 1]) for i in range(1, n - 1)]
    for k in range(1, len(diag)):  # forward elimination
        w = h[k] / diag[k - 1]
        diag[k] = diag[k] - w * h[k]
        rhs[k] = rhs[k] - w * rhs[k - 1]
    m = [zero] * len(diag)
    m[-1] = rhs[-1] / diag[-1]
    for k in range(len(diag) - 2, -1, -1):  # back substitution
        m[k] = (rhs[k] - h[k + 1] * m[k + 1]) / diag[k]
    return [zero, *m, zero]


def interp_zero(xs: Sequence[Any], ys: Sequence[Any], ms: Sequence[Any], kind: Interp, t: Any) -> Any:
    """Zero rate at time t (generic over float/Decimal). Flat outside [x_0, x_n]."""
    if t <= xs[0]:
        return ys[0]
    if t >= xs[-1]:
        return ys[-1]
    i = bisect_right(xs, t) - 1
    h = xs[i + 1] - xs[i]
    w = (t - xs[i]) / h
    if kind is Interp.LINEAR:
        return ys[i] + w * (ys[i + 1] - ys[i])
    if kind is Interp.LOG_LINEAR:
        return (ys[i] * xs[i] * (1 - w) + ys[i + 1] * xs[i + 1] * w) / t
    a = 1 - w
    return ys[i] * a + ys[i + 1] * w + ((a * a * a - a) * ms[i] + (w * w * w - w) * ms[i + 1]) * h * h / 6


# ---------------------------------------------------------------- the curve


def _d(x: Any, what: str) -> Decimal:
    try:
        v = dec(x)
    except (ArithmeticError, ValueError, TypeError):
        raise InvalidCurve(f"{what}: not a number: {x!r}") from None
    if not v.is_finite():
        raise InvalidCurve(f"{what}: must be finite")
    return v


@dataclass(frozen=True)
class ZeroCurve:
    """Continuously compounded zero curve on ACT/365F year pillars."""

    times: tuple[Decimal, ...]
    rates: tuple[Decimal, ...]
    interp: Interp = Interp.LINEAR

    def __post_init__(self) -> None:
        if not self.times or len(self.times) != len(self.rates):
            raise InvalidCurve("curve needs at least one pillar and equal numbers of times and rates")
        if any(t <= 0 for t in self.times):
            raise InvalidCurve("pillar times must be positive (years)")
        if any(b <= a for a, b in zip(self.times, self.times[1:], strict=False)):
            raise InvalidCurve("pillar times must be strictly increasing")
        if any(abs(r) >= 1 for r in self.rates):
            raise InvalidCurve("zero rates are decimals (0.07 = 7%); |rate| >= 100% rejected")

    @classmethod
    def from_pillars(cls, pillars: Iterable[tuple[Any, Any]], interp: str | Interp = Interp.LINEAR) -> ZeroCurve:
        pts = sorted((_d(t, "time"), _d(r, "rate")) for t, r in pillars)
        return cls(tuple(t for t, _ in pts), tuple(r for _, r in pts), Interp.parse(interp))

    @classmethod
    def from_par_yields(cls, tenors: Sequence[Any], par_yields: Sequence[Any], freq: int = 2,
                        interp: str | Interp = Interp.LINEAR) -> ZeroCurve:
        """Bootstrap from par yields (coupon frequency ``freq``), exactly, in 50-digit Decimal.

        Par yields are interpolated linearly in tenor onto the coupon grid k/f (flat outside), then
        for each k: 1 = (c_k/f) * sum_{j<=k} DF_j + DF_k, so
            DF_k = (1 - (c_k/f) * sum_{j<k} DF_j) / (1 + c_k/f),   z_k = -ln(DF_k) / t_k.
        Every par instrument on the grid then reprices to exactly 1 (tested).
        """
        if freq not in (1, 2, 4, 12):
            raise InvalidCurve("freq must be 1, 2, 4 or 12")
        par = ZeroCurve.from_pillars(zip(tenors, par_yields, strict=True), Interp.LINEAR)
        n = int((par.times[-1] * freq).to_integral_value(rounding="ROUND_CEILING"))
        times, rates = [], []
        with localcontext(CTX):
            acc = Decimal(0)
            for k in range(1, n + 1):
                t = Decimal(k) / freq
                c = par.zero_rate(t) / freq
                df = (1 - c * acc) / (1 + c)
                if df <= 0:
                    raise InvalidCurve(f"bootstrap failed at {t}y: non-positive discount factor")
                acc += df
                times.append(t)
                rates.append(-df.ln() / t)
        return cls(tuple(times), tuple(rates), Interp.parse(interp))

    # ---- Decimal (oracle) evaluation
    @cached_property
    def _m_dec(self) -> list[Decimal]:
        with localcontext(CTX):
            return spline_second_derivatives(self.times, self.rates)

    def zero_rate(self, t: Decimal | Fraction | int) -> Decimal:
        td = t if isinstance(t, Decimal) else dec(t)
        with localcontext(CTX):
            return interp_zero(self.times, self.rates, self._m_dec, self.interp, td)

    def discount(self, t: Decimal | Fraction | int) -> Decimal:
        with localcontext(CTX):
            td = dec(t) if not isinstance(t, Decimal) else t
            return (-self.zero_rate(td) * td).exp()

    # ---- float (fast) evaluation
    @cached_property
    def _float(self) -> tuple[list[float], list[float], list[float]]:
        xs = [float(t) for t in self.times]
        ys = [float(r) for r in self.rates]
        return xs, ys, spline_second_derivatives(xs, ys)

    def zero_rate_f(self, t: float) -> float:
        xs, ys, ms = self._float
        return interp_zero(xs, ys, ms, self.interp, t)

    def zero_rates_np(self, t: np.ndarray) -> np.ndarray:
        """Vectorized float zero rates (same formulas as :func:`interp_zero`)."""
        xs, ys, ms = (np.asarray(v, dtype=np.float64) for v in self._float)
        t = np.asarray(t, dtype=np.float64)
        if len(xs) == 1:
            return np.full_like(t, ys[0])
        tc = np.clip(t, xs[0], xs[-1])
        i = np.clip(np.searchsorted(xs, tc, side="right") - 1, 0, len(xs) - 2)
        h = xs[i + 1] - xs[i]
        w = (tc - xs[i]) / h
        if self.interp is Interp.LINEAR:
            z = ys[i] + w * (ys[i + 1] - ys[i])
        elif self.interp is Interp.LOG_LINEAR:
            with np.errstate(invalid="ignore", divide="ignore"):
                z = (ys[i] * xs[i] * (1 - w) + ys[i + 1] * xs[i + 1] * w) / tc
        else:
            a = 1 - w
            z = ys[i] * a + ys[i + 1] * w + ((a * a * a - a) * ms[i] + (w * w * w - w) * ms[i + 1]) * h * h / 6
        return np.where(t <= xs[0], ys[0], np.where(t >= xs[-1], ys[-1], z))

    def to_dict(self) -> dict[str, Any]:
        return {"interp": self.interp.value, "pillars": [[float(t), float(r)] for t, r in
                                                         zip(self.times, self.rates, strict=True)]}


def curve_from_dict(d: Mapping[str, Any]) -> ZeroCurve:
    """``{"interp": .., "pillars": [[t, z], ..]}`` or ``{"interp": .., "par_yields": [[t, y], ..], "freq": 2}``."""
    interp = d.get("interp", "LINEAR")
    if "pillars" in d:
        return ZeroCurve.from_pillars([tuple(p) for p in d["pillars"]], interp)
    if "par_yields" in d:
        pts = [tuple(p) for p in d["par_yields"]]
        return ZeroCurve.from_par_yields([p[0] for p in pts], [p[1] for p in pts], int(d.get("freq", 2)), interp)
    raise InvalidCurve("curve needs 'pillars' or 'par_yields'")


# ---------------------------------------------------------------- pricing against a curve


def curve_times(pi: PricingInput) -> tuple[Fraction, ...]:
    """ACT/365F years from settlement to each cash-flow date (exact)."""
    return tuple(Fraction((d - pi.settlement).days, 365) for d in pi.dates)


def oracle_dirty(pi: PricingInput, curve: ZeroCurve, spread: Decimal | str | float = 0) -> Decimal:
    s = dec(spread)
    with localcontext(CTX):
        total = Decimal(0)
        for t, a in zip(curve_times(pi), pi.amounts, strict=True):
            td = dec(t)
            total += dec(a) * (-(curve.zero_rate(td) + s) * td).exp()
        return total


def oracle_zspread(pi: PricingInput, curve: ZeroCurve, clean: Decimal | str | float, max_iter: int = 200) -> Decimal:
    """Z-spread for a clean price in 50-digit Decimal (monotone Newton in s)."""
    with localcontext(CTX):
        c = dec(clean)
        if c <= 0:
            raise InvalidPrice(f"clean price {clean} must be positive")
        target = c + dec(pi.accrued)
        ts = [dec(t) for t in curve_times(pi)]
        b = [dec(a) * curve.discount(t) for a, t in zip(pi.amounts, ts, strict=True)]
        total = sum(b, Decimal(0))
        weighted = sum((x * t for x, t in zip(b, ts, strict=True)), Decimal(0))
        if target <= 0 or total <= 0 or weighted <= 0:
            raise InvalidPrice("Z-spread undefined: no positive cash flows after settlement or non-positive price")
        s = (total / target).ln() / (weighted / total)
        tol = Decimal(10) ** -(CTX.prec - 6)
        for _ in range(max_iter):
            s0 = s1 = Decimal(0)
            for x, t in zip(b, ts, strict=True):
                pv = x * (-s * t).exp()
                s0 += pv
                s1 += pv * t
            step = (s0 - target) / s1
            s += step
            if abs(step) <= tol * max(1, abs(s)):
                return s
        raise InvalidPrice("Z-spread did not converge")


def _discounted(pi: PricingInput, curve: ZeroCurve) -> tuple[list[float], list[float]]:
    t = np.array([float(x) for x in curve_times(pi)])
    a = np.array([float(x) for x in pi.amounts])
    return t.tolist(), (a * np.exp(-curve.zero_rates_np(t) * t)).tolist()


def dirty_on_curve(pi: PricingInput, curve: ZeroCurve, spread: float = 0.0) -> float:
    t, b = _discounted(pi, curve)
    return math.fsum(x * math.exp(-spread * u) for x, u in zip(b, t, strict=True))


def zspread(pi: PricingInput, curve: ZeroCurve, clean: float) -> float:
    """Fast scalar Z-spread (float). Raises :class:`InvalidPrice` when undefined."""
    if not clean > 0:
        raise InvalidPrice(f"clean price {clean} must be positive")
    t, b = _discounted(pi, curve)
    s = fast.scalar_solve_log_rate(t, b, clean + float(pi.accrued))
    if s is None:
        raise InvalidPrice("Z-spread undefined for this price")
    return s


def zspread_batch(pis: Sequence[PricingInput], curve: ZeroCurve, clean: np.ndarray) -> np.ndarray:
    """Vectorized Z-spreads: discount on the curve, then the shared batched solver (L = s)."""
    out = np.full(len(pis), np.nan)
    for bucket in fast.width_buckets([len(p.times) for p in pis]):
        sub = [pis[k] for k in bucket]
        b = fast.pack(sub)
        years = np.zeros_like(b.times)
        for j, p in enumerate(sub):
            years[: len(p.dates), j] = [float(x) for x in curve_times(p)]
        disc = np.where(b.amounts != 0, b.amounts * np.exp(-curve.zero_rates_np(years) * years), 0.0)
        cb = fast.Batch(years, disc, np.ones(b.n), b.accrued, b.count)
        cl = np.asarray(clean, dtype=np.float64)[bucket]
        L, _, conv, _ = solve_log_rate(cb, cl + b.accrued, cl > 0)
        out[bucket] = np.where(conv, L, np.nan)
    return out
