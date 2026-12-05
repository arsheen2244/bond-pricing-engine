"""CSV/JSON I/O and the seeded sample-bond generator."""

from __future__ import annotations

import csv
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import orjson

from .calendars import BusinessDay
from .cashflows import build_structure
from .dates import add_months, parse_date
from .daycount import DayCount
from .errors import BondError
from .instruments import TermSheet

INPUT_COLUMNS = [
    "id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count", "calendar", "business_day",
    "stub", "eom", "coupon_mode", "redemption", "ex_coupon_days", "settlement_days", "compounding",
    "coupon_steps", "amortization", "calls", "puts", "settlement_date", "yield", "clean_price",
]
RESULT_COLUMNS = ["yield", "clean", "dirty", "accrued", "macaulay", "modified", "convexity", "dv01"]


@dataclass(frozen=True)
class Quote:
    """One pricing request: a bond, a settlement date and either a yield or a clean price."""

    id: str
    term_sheet: TermSheet | None
    settlement: date | None
    yield_: float | None
    clean: float | None
    error: str = ""


def _num(v: Any) -> float | None:
    return None if v is None or str(v).strip() == "" else float(v)


def quote_from_row(row: dict[str, Any]) -> Quote:
    rid = str(row.get("id", ""))
    try:
        ts = TermSheet.from_dict(row)
        settle = parse_date(row["settlement_date"])
        y, px = _num(row.get("yield")), _num(row.get("clean_price"))
        if (y is None) == (px is None):
            raise BondError("row needs exactly one of yield or clean_price")
        return Quote(rid, ts, settle, y, px)
    except (BondError, KeyError, ValueError) as exc:
        code = getattr(exc, "code", "BAD_INPUT")
        return Quote(rid, None, None, None, None, f"{code}: {exc}")


def read_quotes(path: str | Path) -> list[Quote]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return [quote_from_row(r) for r in csv.DictReader(fh)]


def write_rows(path: str | Path, rows: Iterable[dict[str, Any]], columns: Sequence[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(orjson.dumps(obj, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY))


def _pairs_str(pairs: Iterable[tuple[date, Any]]) -> str:
    return ";".join(f"{d.isoformat()}:{v}" for d, v in pairs)


def generate_sample(n: int, seed: int = 20261204) -> list[dict[str, Any]]:
    """Seeded, diverse bond universe: every day count, frequency, stub, calendar and feature."""
    rng = random.Random(seed)
    dcs = [d.value for d in DayCount]
    bdcs = [b.value for b in BusinessDay]
    rows: list[dict[str, Any]] = []
    while len(rows) < n:
        issue = date(2005, 1, 1) + timedelta(days=rng.randrange(0, 7300))
        tenor = rng.choice([1, 2, 3, 5, 5, 7, 10, 10, 15, 20, 30, 40]) if rng.random() > 0.01 else 100
        maturity = add_months(issue, 12 * tenor)
        if rng.random() < 0.3:
            maturity += timedelta(days=rng.randrange(1, 120))  # forces a stub
        freq = rng.choice([1, 2, 2, 2, 4, 12, 0])
        coupon = 0 if freq == 0 else rng.randrange(0, 1500) / 10000
        row: dict[str, Any] = {
            "id": f"B{len(rows):07d}",
            "issue_date": issue.isoformat(),
            "maturity_date": maturity.isoformat(),
            "coupon_rate": f"{coupon:.4f}",
            "frequency": freq,
            "day_count": rng.choice(dcs) if freq else rng.choice([d for d in dcs if d != "ACT/ACT ICMA"]),
            "calendar": rng.choice(["WEEKENDS", "US", "IN"]),
            "business_day": rng.choice(bdcs),
            "stub": rng.choice(["SHORT_FIRST"] * 5 + ["LONG_FIRST", "SHORT_LAST", "LONG_LAST"]),
            "eom": rng.random() < 0.7,
            "coupon_mode": "DAYCOUNT" if rng.random() < 0.1 else "FIXED",
            "redemption": 100,
            "ex_coupon_days": rng.choice([0] * 8 + [7, 15]) if freq else 0,
            "settlement_days": rng.choice([0, 1, 2]),
            "compounding": 0 if freq else rng.choice([1, 2]),
        }
        try:
            ts = TermSheet.from_dict(row)
            st = build_structure(ts)
            mids = list(st.schedule.dates[1:-1])
            if freq and mids and rng.random() < 0.1:
                row["coupon_steps"] = _pairs_str([(mids[len(mids) // 2], f"{coupon + 0.01:.4f}")])
            if len(mids) >= 4 and rng.random() < 0.05:
                row["amortization"] = _pairs_str([(mids[-3], 20), (mids[-1], 30)])
            if len(mids) >= 2 and rng.random() < 0.1:
                call_dates = mids[len(mids) // 2:][:3]
                row["calls"] = _pairs_str(list(zip(call_dates, (102, 101, 100), strict=False)))
            if len(mids) >= 2 and rng.random() < 0.05:
                row["puts"] = _pairs_str([(mids[len(mids) // 2], 100)])
            ts = TermSheet.from_dict(row)
            span = (ts.maturity_date - ts.issue_date).days
            settle = ts.issue_date + timedelta(days=rng.randrange(0, span))
            row["settlement_date"] = settle.isoformat()
            row["yield"] = f"{rng.uniform(-0.005, 0.15):.6f}"
            row["clean_price"] = ""
        except BondError:
            continue
        rows.append(row)
    return rows


def dumps(obj: Any) -> bytes:
    return orjson.dumps(obj, option=orjson.OPT_SERIALIZE_NUMPY)
