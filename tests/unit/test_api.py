"""HTTP API: happy paths, typed errors as 422, UI served."""

import pytest
from fastapi.testclient import TestClient

from yubi_bond.api import app

client = TestClient(app)
TS = {"issue_date": "2021-03-15", "maturity_date": "2031-03-15", "coupon_rate": "0.0725", "frequency": 2,
      "day_count": "ACT/ACT ICMA", "calendar": "IN"}


def test_health_and_ui():
    assert client.get("/health").json()["status"] == "ok"
    r = client.get("/")
    assert r.status_code == 200 and "Bond pricing engine" in r.text


def test_price_from_yield_and_back():
    r = client.post("/price", json={"term_sheet": TS, "settlement_date": "2025-06-17", "yield": 0.068})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["cashflows"] and body["dirty"] == pytest.approx(body["clean"] + body["accrued"])
    back = client.post("/price", json={"term_sheet": TS, "settlement_date": "2025-06-17",
                                       "clean_price": body["clean"], "engine": "oracle"}).json()
    assert back["yield"] == pytest.approx(0.068, abs=1e-12)


def test_trade_date_settles_t_plus_n():
    ts = {**TS, "settlement_days": 1}
    r = client.post("/price", json={"term_sheet": ts, "trade_date": "2025-08-14", "yield": 0.07}).json()
    assert r["settlement"] == "2025-08-18"  # 15-Aug is an Indian holiday, then the weekend


@pytest.mark.parametrize(
    "body,code",
    [
        ({"term_sheet": {**TS, "coupon_rate": "1.5"}, "settlement_date": "2025-06-17", "yield": 0.07},
         "INVALID_TERM_SHEET"),
        ({"term_sheet": {**TS, "day_count": "NL/365"}, "settlement_date": "2025-06-17", "yield": 0.07},
         "UNKNOWN_DAY_COUNT"),
        ({"term_sheet": TS, "settlement_date": "2031-03-15", "yield": 0.07}, "INVALID_SETTLEMENT"),
        ({"term_sheet": TS, "settlement_date": "2025-06-17", "clean_price": -1}, "INVALID_PRICE"),
        ({"term_sheet": TS, "settlement_date": "2025-06-17"}, "INVALID_REQUEST"),
        ({"term_sheet": TS, "settlement_date": "2025-02-30", "yield": 0.07}, "INVALID_DATE"),
    ],
)
def test_typed_errors_are_422(body, code):
    r = client.post("/price", json=body)
    assert r.status_code == 422 and r.json()["error"] == code


def test_batch_endpoint_marks_bad_rows():
    rows = [{"id": "a", **TS, "settlement_date": "2025-06-17", "yield": 0.07},
            {"id": "b", **TS, "settlement_date": "2032-01-01", "yield": 0.07}]
    r = client.post("/batch", json={"rows": rows}).json()
    assert r["priced"] == 1 and r["results"][1]["error"].startswith("INVALID_SETTLEMENT")
    assert r["results"][1]["clean"] is None


def test_zspread_endpoint():
    curve = {"interp": "CUBIC", "pillars": [[0.5, 0.062], [2, 0.066], [10, 0.071]]}
    r = client.post("/zspread", json={"term_sheet": TS, "settlement_date": "2025-06-17", "curve": curve,
                                      "clean_price": 98.75})
    assert r.status_code == 200, r.text
    s = r.json()["zspread"]
    back = client.post("/zspread", json={"term_sheet": TS, "settlement_date": "2025-06-17", "curve": curve,
                                         "zspread": s, "engine": "oracle"}).json()
    assert back["clean"] == pytest.approx(98.75, abs=1e-10)
    bad = client.post("/zspread", json={"term_sheet": TS, "settlement_date": "2025-06-17",
                                        "curve": {"pillars": [[1, 0.05], [1, 0.06]]}, "clean_price": 99})
    assert bad.status_code == 422 and bad.json()["error"] == "INVALID_CURVE"


def test_elasticity_endpoint():
    r = client.post("/elasticity", json={"synthetic_n": 500, "marginal_cost": 100}).json()
    assert r["epsilon_ci95"][0] < -60 < r["epsilon_ci95"][1] and r["optimal_price"] > 100
    bad = client.post("/elasticity", json={"prices": [1.0] * 40})
    assert bad.status_code == 422
