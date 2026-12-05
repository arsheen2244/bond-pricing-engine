"""Reference engine: 50-significant-digit ``Decimal``, textbook formulas, slow and authoritative.

With compounding frequency f, yield y and L = ln(1 + y/f):

    P_dirty(y) = sum_i a_i (1 + y/f)^(-t_i) = sum_i a_i exp(-t_i L)
    Macaulay   = sum_i (t_i / f) a_i exp(-t_i L) / P                 (years)
    Modified   = Macaulay / (1 + y/f)
    Convexity  = sum_i a_i t_i (t_i + 1) exp(-t_i L) / (f^2 (1 + y/f)^2 P)
    DV01       = Modified * P / 10_000                                 (per 100 face, per 1bp)

Yield from price solves P(L) = target in L. P is a positive sum of exponentials, so it is
strictly decreasing and convex in L. Jensen's inequality gives a seed
L0 = ln(sum a / target) / t_bar (t_bar = cash-weighted mean time) with P(L0) >= target,
i.e. left of the root; Newton on a convex decreasing function started left of the root
increases monotonically to it and never overshoots.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction

from .cashflows import PricingInput
from .errors import InvalidPrice, InvalidYield, NoConvergence, YieldUndefined

PREC = 50
CTX = Context(prec=PREC, rounding=ROUND_HALF_EVEN, Emax=10**6, Emin=-(10**6))
_TOL = Decimal(10) ** -(PREC - 6)


def dec(x: Fraction | int | str | Decimal | float) -> Decimal:
    """Exact-to-PREC conversion. Floats go through ``repr`` (shortest round-trip string)."""
    if isinstance(x, Fraction):
        return CTX.divide(Decimal(x.numerator), Decimal(x.denominator))
    if isinstance(x, float):
        return CTX.create_decimal(repr(x))
    return CTX.create_decimal(x)


@dataclass(frozen=True)
class OracleResult:
    yield_: Decimal
    dirty: Decimal
    clean: Decimal
    accrued: Decimal
    macaulay: Decimal
    modified: Decimal
    convexity: Decimal
    dv01: Decimal


def _sums(pi: PricingInput, L: Decimal) -> tuple[Decimal, Decimal, Decimal]:
    """(S0, S1, S2) = sum a e^{-tL}, sum a t e^{-tL}, sum a t (t+1) e^{-tL}; fixed left fold."""
    with localcontext(CTX):
        e1 = (-L).exp()
        frac_cache: dict[Fraction, Decimal] = {}
        s0 = s1 = s2 = Decimal(0)
        for t, a in zip(pi.times, pi.amounts, strict=True):
            k = t.numerator // t.denominator
            r = t - k
            if r not in frac_cache:
                frac_cache[r] = (-dec(r) * L).exp() if r else Decimal(1)
            df = frac_cache[r] * (e1**k)
            td = dec(t)
            pv = dec(a) * df
            s0 += pv
            s1 += pv * td
            s2 += pv * td * (td + 1)
        return s0, s1, s2


def _log_factor(y: Decimal, f: int) -> Decimal:
    with localcontext(CTX):
        v = 1 + y / f
        if v <= 0:
            raise InvalidYield(f"yield {y} <= -{f} (1 + y/f must be positive)")
        return v.ln()


def analytics(pi: PricingInput, y: Decimal | str | float) -> OracleResult:
    y = dec(y)
    f = pi.compounding
    L = _log_factor(y, f)
    s0, s1, s2 = _sums(pi, L)
    with localcontext(CTX):
        v = 1 + y / f
        acc = dec(pi.accrued)
        mac = s1 / (f * s0)
        mod = mac / v
        conv = s2 / (f * f * v * v * s0)
        return OracleResult(y, s0, s0 - acc, acc, mac, mod, conv, mod * s0 / 10000)


def dirty_price(pi: PricingInput, y: Decimal | str | float) -> Decimal:
    return _sums(pi, _log_factor(dec(y), pi.compounding))[0]


def clean_price(pi: PricingInput, y: Decimal | str | float) -> Decimal:
    with localcontext(CTX):
        return dirty_price(pi, y) - dec(pi.accrued)


def yield_from_clean(pi: PricingInput, clean: Decimal | str | float, max_iter: int = 200) -> Decimal:
    """Solve the yield for a quoted clean price (monotone Newton in L; see module doc)."""
    with localcontext(CTX):
        if dec(clean) <= 0:
            raise InvalidPrice(f"clean price {clean} must be positive")
        target = dec(clean) + dec(pi.accrued)
        if target <= 0:
            raise InvalidPrice(f"dirty price {target} must be positive")
        total = sum((dec(a) for a in pi.amounts), Decimal(0))
        if total <= 0:
            raise InvalidPrice("no positive remaining cash flows")
        tbar = sum((dec(a) * dec(t) for a, t in zip(pi.amounts, pi.times, strict=True)), Decimal(0)) / total
        if tbar == 0:
            raise YieldUndefined("all remaining cash flows are at t = 0; price does not depend on yield")
        L = (total / target).ln() / tbar
        f = pi.compounding
        for _ in range(max_iter):
            s0, s1, _s2 = _sums(pi, L)
            step = (s0 - target) / s1
            L += step
            if abs(step) <= _TOL * max(1, abs(L)):
                return f * ((L).exp() - 1)
        raise NoConvergence(f"oracle yield did not converge in {max_iter} iterations")


def price_and_greeks_from_clean(pi: PricingInput, clean: Decimal | str | float) -> OracleResult:
    return analytics(pi, yield_from_clean(pi, clean))
