"""Public single-bond API: price/yield/Greeks plus yield-to-call, -put and -worst."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from functools import lru_cache
from typing import Any

import numpy as np

from . import curves, fast, oracle
from .cashflows import cashflow_table, frac, pricing_input
from .errors import InvalidPrice, InvalidRequest, InvalidYield, NoConvergence, YieldUndefined
from .instruments import TermSheet
from .solver import solve_yield


@lru_cache(maxsize=4096)
def _float_flows(ts: TermSheet, settle: date) -> tuple[tuple[float, ...], tuple[float, ...], float, float]:
    pi = pricing_input(ts, settle)
    return tuple(map(float, pi.times)), tuple(map(float, pi.amounts)), float(pi.compounding), float(pi.accrued)


def _fast_one(ts: TermSheet, settle: date, *, yield_: float | None, clean: float | None) -> dict[str, float]:
    """Single bond: scalar float path (no NumPy call overhead); vectorized solver as fallback."""
    times, amounts, f, acc = _float_flows(ts, settle)
    if yield_ is None:
        # same typed errors as the oracle, never a silent NaN
        if not clean > 0:
            raise InvalidPrice(f"clean price {clean} must be positive")
        if not clean + acc > 0:
            raise InvalidPrice(f"dirty price {clean + acc} must be positive")
        if not any(t > 0 for t in times):
            raise YieldUndefined("all remaining cash flows are at t = 0; price does not depend on yield")
        y = fast.scalar_solve(times, amounts, f, acc, clean)
        if y is None:
            y = float(solve_yield(fast.pack([pricing_input(ts, settle)]), np.array([clean])).yield_[0])
        if not np.isfinite(y):
            raise NoConvergence(f"no yield reproduces clean price {clean}")
        yield_ = y
    elif not yield_ / f > -1:
        raise InvalidYield(f"yield {yield_} <= -{f:g} (1 + y/f must be positive)")
    return fast.scalar_analytics(times, amounts, f, acc, yield_)


def _oracle_one(pi, *, yield_: Any, clean: Any) -> dict[str, float]:  # noqa: ANN001
    r = oracle.analytics(pi, yield_) if yield_ is not None else oracle.price_and_greeks_from_clean(pi, clean)
    return {
        "yield": float(r.yield_), "dirty": float(r.dirty), "clean": float(r.clean), "accrued": float(r.accrued),
        "macaulay": float(r.macaulay), "modified": float(r.modified), "convexity": float(r.convexity),
        "dv01": float(r.dv01),
    }


def horizon_yields(ts: TermSheet, settle: date, clean: float) -> dict[str, Any]:
    """Yield to each future call and put date (redeemed at that date's price), and YTW.

    Yield-to-worst is the minimum over maturity and every call date: calls are the issuer's
    option, so they can only lower the investor's yield. Puts are the holder's option and are
    reported separately (yield-to-put), not folded into YTW.
    """
    out: dict[str, Any] = {"calls": [], "puts": []}
    for key, sched in (("calls", ts.calls), ("puts", ts.puts)):
        legs = [(d, px) for d, px in sched if d > settle]
        if not legs:
            continue
        pis = [pricing_input(ts, settle, d, frac(px)) for d, px in legs]
        ys = solve_yield(fast.pack(pis), np.full(len(pis), clean, dtype=float)).yield_
        out[key] = [{"date": d.isoformat(), "price": float(px), "yield": float(y)} for (d, px), y in
                    zip(legs, ys, strict=True)]
    return out


def price(
    ts: TermSheet,
    settle: date,
    *,
    yield_: float | Decimal | str | None = None,
    clean: float | Decimal | str | None = None,
    engine: str = "fast",
    cashflows: bool = False,
) -> dict[str, Any]:
    """Price from yield, or yield from clean price, with Greeks. ``engine``: fast | oracle."""
    if (yield_ is None) == (clean is None):
        raise InvalidRequest("give exactly one of yield or clean price")
    if engine not in ("fast", "oracle"):
        raise InvalidRequest(f"engine must be 'fast' or 'oracle', got {engine!r}")
    pi = pricing_input(ts, settle)
    if engine == "oracle":
        res: dict[str, Any] = _oracle_one(pi, yield_=yield_, clean=clean)
    else:
        res = _fast_one(ts, settle, yield_=None if yield_ is None else float(yield_),
                        clean=None if clean is None else float(clean))
    res["settlement"] = settle.isoformat()
    res["ex_coupon"] = pi.ex_coupon
    res["elasticity"] = -res["yield"] * res["modified"]  # d ln P / d ln y
    if ts.calls or ts.puts:
        hz = horizon_yields(ts, settle, res["clean"])
        res.update(yield_to_call=hz["calls"], yield_to_put=hz["puts"])
        res["yield_to_worst"] = min([res["yield"], *(c["yield"] for c in hz["calls"])])
    else:
        res["yield_to_worst"] = res["yield"]
    if cashflows:
        res["cashflows"] = cashflow_table(ts, settle)
    return res


def price_on_curve(
    ts: TermSheet,
    settle: date,
    curve: curves.ZeroCurve,
    *,
    clean: float | Decimal | str | None = None,
    zspread: float | Decimal | str | None = None,
    engine: str = "fast",
) -> dict[str, Any]:
    """Spread-to-curve pricing: Z-spread from a clean price, or clean price from a Z-spread.

    Also reports the model price at zero spread (the bond discounted straight off the curve).
    """
    if (clean is None) == (zspread is None):
        raise InvalidRequest("give exactly one of clean price or zspread")
    pi = pricing_input(ts, settle)
    acc = float(pi.accrued)
    if engine == "oracle":
        model = float(curves.oracle_dirty(pi, curve))
        s = float(curves.oracle_zspread(pi, curve, clean)) if clean is not None else float(zspread)
        dirty = float(curves.oracle_dirty(pi, curve, s))
    elif engine == "fast":
        model = curves.dirty_on_curve(pi, curve)
        s = curves.zspread(pi, curve, float(clean)) if clean is not None else float(zspread)
        dirty = curves.dirty_on_curve(pi, curve, s)
    else:
        raise InvalidRequest(f"engine must be 'fast' or 'oracle', got {engine!r}")
    return {
        "settlement": settle.isoformat(),
        "zspread": s,
        "zspread_bp": s * 1e4,
        "dirty": dirty,
        "clean": dirty - acc,
        "accrued": acc,
        "model_clean_zero_spread": model - acc,
        "interp": curve.interp.value,
    }
