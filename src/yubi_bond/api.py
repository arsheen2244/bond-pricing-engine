"""HTTP API (FastAPI): ``make api`` then open http://localhost:8000 for the UI, /docs for OpenAPI.

Endpoints
  POST /price       one bond: yield -> price or clean price -> yield, Greeks, YTC/YTP/YTW, cash flows
  POST /batch       many bonds (CSV-style rows), deterministic sharded pricing
  POST /zspread     spread-to-curve: Z-spread from price, or price from Z-spread
  POST /elasticity  demand-curve fit (your data, or seeded synthetic RFQs) and optimal quote
  GET  /health      liveness
  GET  /            single-page UI (cash-flow table, Greeks, price/yield curve)

Every engine error is a typed ``BondError`` and comes back as HTTP 422 with its stable code.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import orjson
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from . import __version__, engine
from .cashflows import settlement_date
from .curves import curve_from_dict
from .dates import parse_date
from .elasticity import fit_demand, synthetic_rfq
from .errors import BondError, InvalidRequest
from .instruments import TermSheet
from .io import RESULT_COLUMNS, quote_from_row
from .parallel import price_quotes

STATIC = Path(__file__).resolve().parent / "static"
MAX_BATCH = 200_000


class ORJSONResponse(Response):
    """orjson: fast, serializes NumPy scalars, and writes NaN as null instead of failing."""

    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return orjson.dumps(content, option=orjson.OPT_SERIALIZE_NUMPY)


app = FastAPI(title="Yubi bond pricing engine", version=__version__, default_response_class=ORJSONResponse)


@app.exception_handler(BondError)
async def _bond_error(_: Request, exc: BondError) -> ORJSONResponse:
    return ORJSONResponse({"error": exc.code, "detail": str(exc)}, status_code=422)


class BondRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    term_sheet: dict[str, Any] = Field(description="TermSheet fields, e.g. issue_date, maturity_date, coupon_rate")
    settlement_date: str | None = None
    trade_date: str | None = Field(None, description="used with the term sheet's settlement_days (T+n)")
    engine: Literal["fast", "oracle"] = "fast"

    def resolve(self) -> tuple[TermSheet, date]:
        ts = TermSheet.from_dict(self.term_sheet)
        if self.settlement_date:
            return ts, parse_date(self.settlement_date)
        if self.trade_date:
            return ts, settlement_date(ts, parse_date(self.trade_date))
        raise InvalidRequest("give settlement_date or trade_date")


class PriceRequest(BondRequest):
    yield_: float | None = Field(None, alias="yield")
    clean_price: float | None = None
    cashflows: bool = True


class ZSpreadRequest(BondRequest):
    curve: dict[str, Any] = Field(description='{"interp": "CUBIC", "pillars": [[years, zero_rate], ...]} '
                                              'or {"par_yields": [[years, par], ...], "freq": 2}')
    clean_price: float | None = None
    zspread: float | None = None


class BatchRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(description="same columns as data/sample/bonds.csv")
    workers: int = Field(1, ge=1, le=32)


class ElasticityRequest(BaseModel):
    prices: list[float] | None = None
    quantities: list[float] | None = None
    marginal_cost: float | None = None
    synthetic_n: int = Field(500, ge=30, le=1_000_000)
    seed: int = 20261204


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/price")
def price(req: PriceRequest) -> dict[str, Any]:
    ts, settle = req.resolve()
    return engine.price(ts, settle, yield_=req.yield_, clean=req.clean_price, engine=req.engine,
                        cashflows=req.cashflows)


@app.post("/zspread")
def zspread(req: ZSpreadRequest) -> dict[str, Any]:
    ts, settle = req.resolve()
    return engine.price_on_curve(ts, settle, curve_from_dict(req.curve), clean=req.clean_price,
                                 zspread=req.zspread, engine=req.engine)


@app.post("/batch")
def batch(req: BatchRequest) -> dict[str, Any]:
    if len(req.rows) > MAX_BATCH:
        raise InvalidRequest(f"at most {MAX_BATCH} rows per request")
    quotes = [quote_from_row({k: ("" if v is None else str(v)) for k, v in r.items()}) for r in req.rows]
    res = price_quotes(quotes, workers=req.workers)
    out = []
    for i, q in enumerate(quotes):
        row: dict[str, Any] = {"id": q.id, "error": res["error"][i] or None}
        for c in RESULT_COLUMNS:
            v = float(res[c][i])
            row[c] = v if np.isfinite(v) else None
        out.append(row)
    return {"results": out, "priced": sum(1 for r in out if r["error"] is None), "total": len(out)}


@app.post("/elasticity")
def elasticity(req: ElasticityRequest) -> dict[str, Any]:
    if req.prices is None and req.quantities is None:
        p, q = synthetic_rfq(req.synthetic_n, seed=req.seed, marginal_cost=req.marginal_cost or 100.0)
        source = f"synthetic RFQs (n={req.synthetic_n}, seed={req.seed})"
    elif req.prices is not None and req.quantities is not None:
        p, q = np.asarray(req.prices), np.asarray(req.quantities)
        source = "client data"
    else:
        raise InvalidRequest("give both prices and quantities, or neither (synthetic data)")
    mc = req.marginal_cost if req.marginal_cost is not None else (100.0 if req.prices is None else None)
    return {"source": source, **fit_demand(p, q, mc).to_dict()}


@app.get("/", response_class=HTMLResponse)
def ui() -> HTMLResponse:
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))


def main() -> None:  # pragma: no cover - launcher
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)  # noqa: S104 - container entry point
