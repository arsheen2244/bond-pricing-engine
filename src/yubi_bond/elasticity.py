"""Price elasticity of demand. The brief is ambiguous, so both readings are implemented.

(a) Yield elasticity of price (a pure bond-math quantity, from the Greeks):
        eps_P = d ln P / d ln y = (y / P) dP/dy = -y * D_mod
    It says by what percentage the price moves for a 1% *relative* change in the yield.

(b) Demand elasticity of a dealer's quote (a market-microstructure quantity):
        Q = a * P^eps      =>      ln Q = ln a + eps * ln P
    estimated by ordinary least squares on (quote price, filled quantity) pairs from RFQ or
    trade data, with a 95% confidence interval. Given marginal cost c (the dealer's fair value
    or funding cost of the bond), profit (P - c) Q(P) is maximized at the Lerner markup
        P* = c * eps / (1 + eps),   which exists only if eps < -1 (elastic demand).
    Note: with constant elasticity, *revenue* P Q(P) has no interior maximum, so P* is the
    profit-maximizing quote, not a revenue-maximizing one.

All randomness is seeded; nothing depends on the clock.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .errors import InvalidDemandData

Z95 = 1.959963984540054  # two-sided 95% normal quantile


def yield_elasticity(yield_: float, modified_duration: float) -> float:
    """d ln P / d ln y = -y * D_mod."""
    return -yield_ * modified_duration


@dataclass(frozen=True)
class DemandFit:
    n: int
    epsilon: float
    epsilon_se: float
    epsilon_ci95: tuple[float, float]
    log_a: float
    r_squared: float
    marginal_cost: float | None
    optimal_price: float | None  # profit-maximizing quote, None if eps >= -1 or no cost given
    optimal_price_ci95: tuple[float, float] | None
    optimal_markup_bp: float | None  # (P* / c - 1) in basis points

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def optimal_quote(epsilon: float, marginal_cost: float) -> float | None:
    """Lerner rule P* = c * eps / (1 + eps); None when demand is not elastic (eps >= -1)."""
    if not epsilon < -1 or not marginal_cost > 0:
        return None
    return marginal_cost * epsilon / (1 + epsilon)


def fit_demand(prices: Any, quantities: Any, marginal_cost: float | None = None) -> DemandFit:
    """OLS of ln Q on ln P with a normal-approximation 95% CI (n >= 30 enforced)."""
    p = np.asarray(prices, dtype=np.float64)
    q = np.asarray(quantities, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 1:
        raise InvalidDemandData("prices and quantities must be 1-D and the same length")
    if len(p) < 30:
        raise InvalidDemandData("need at least 30 observations for a normal-approximation interval")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q)) and np.all(p > 0) and np.all(q > 0)):
        raise InvalidDemandData("prices and quantities must be finite and positive (log-log model)")
    x, y = np.log(p), np.log(q)
    xm, ym = x.mean(), y.mean()
    dx = x - xm
    sxx = float(dx @ dx)
    if sxx == 0:
        raise InvalidDemandData("all prices are identical; elasticity is not identified")
    eps = float(dx @ (y - ym)) / sxx
    log_a = float(ym - eps * xm)
    resid = y - (log_a + eps * x)
    n = len(p)
    s2 = float(resid @ resid) / (n - 2)
    se = math.sqrt(s2 / sxx)
    syy = float((y - ym) @ (y - ym))
    r2 = 1.0 - float(resid @ resid) / syy if syy > 0 else 1.0
    ci = (eps - Z95 * se, eps + Z95 * se)
    p_star = optimal_quote(eps, marginal_cost) if marginal_cost is not None else None
    p_ci = None
    if p_star is not None and ci[1] < -1:
        # P*(eps) is increasing in eps (dP*/deps = c / (1 + eps)^2 > 0), so the CI maps endpoint-wise
        p_ci = (optimal_quote(ci[0], marginal_cost), optimal_quote(ci[1], marginal_cost))
    markup = None if p_star is None else (p_star / marginal_cost - 1) * 1e4
    return DemandFit(n, eps, se, ci, log_a, r2, marginal_cost, p_star, p_ci, markup)


def synthetic_rfq(n: int = 500, seed: int = 20261204, true_epsilon: float = -60.0,
                  marginal_cost: float = 100.0, noise: float = 0.30) -> tuple[np.ndarray, np.ndarray]:
    """Seeded synthetic RFQ fills: quotes 5bp-300bp over cost, Q = A (P/c)^eps * lognormal noise.

    (P/c)^eps is the same model as a * P^eps with a = A * c^-eps, written in a numerically
    stable form (100^-60 would underflow the intercept otherwise).
    """
    rng = np.random.default_rng(seed)
    prices = marginal_cost * (1 + rng.uniform(0.0005, 0.03, n))
    qty = 5.0 * (prices / marginal_cost) ** true_epsilon * np.exp(noise * rng.standard_normal(n))
    return prices, qty
