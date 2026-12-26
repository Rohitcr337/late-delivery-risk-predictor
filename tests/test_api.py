import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import create_app
from src.config import STAGE1_FEATURES, STAGE2_FEATURES


class _StubScorer:
    def __init__(self, thresholds=None):
        self.calls = []
        self.thresholds = {1: (0.09, 0.18), 2: (0.12, 0.24)} if thresholds is None else thresholds

    def score(self, features, stage, top_k=3):
        self.calls.append((dict(features), stage))
        return {
            "probability": 0.1234,
            "risk": "Medium",
            "reasons": ["reason one (raises risk)"] * 3,
        }


def _limits():
    return (
        {
            "ranges": {"est_days": {"min": 1.0, "max": 60.0}},
            "allowed": {
                "category": ["cat_a"],
                "seller_state": ["SP", "RJ"],
                "customer_state": ["SP", "RJ"],
                "payment_type": ["credit_card"],
            },
            "state_cities": {
                "SP": ["sao paulo"],
                "RJ": ["rio de janeiro"],
            },
        },
        {"sao paulo|SP": [-23.5, -46.6], "rio de janeiro|RJ": [-22.9, -43.2]},
        {"SP": [-23.55, -46.63], "RJ": [-22.91, -43.17]},
    )


def _order(**overrides):
    base = {
        "est_days": 20.0,
        "n_items": 2,
        "n_sellers": 1,
        "total_price": 100.0,
        "total_freight": 15.0,
        "seller_state": "SP",
        "customer_state": "SP",
        "purchase_month": 6,
        "purchase_weekday": 2,
        "purchase_hour": 10,
    }
    base.update(overrides)
    return base


def test_health_when_ready():
    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "ready": True, "stages": [1, 2]}


def test_health_when_not_ready():
    def missing():
        raise FileNotFoundError("models/stage1_calibrated.joblib")

    app = create_app(scorer_loader=missing, limits_loader=lambda: _limits())
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["ready"] is False


def test_get_scorer_raises_503_when_not_ready():
    def missing_limits():
        raise FileNotFoundError("models/limits.json")

    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=missing_limits
    )
    with TestClient(app):
        with pytest.raises(HTTPException) as exc:
            app.get_scorer()
    assert exc.value.status_code == 503
    assert "models/limits.json" in exc.value.detail or "models/" in exc.value.detail


def test_predict_valid_order_returns_expected_keys():
    scorer = _StubScorer()
    app = create_app(
        scorer_loader=lambda: scorer, limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.post("/predict", json=_order(seller_city="sao paulo"))
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {
        "probability",
        "risk",
        "reasons",
        "stage",
        "note",
    }
    assert body["stage"] == 1
    assert body["probability"] == 0.1234
    assert body["risk"] == "Medium"
    assert len(body["reasons"]) == 3


def test_predict_features_are_exactly_stage1_keys():
    scorer = _StubScorer()
    app = create_app(
        scorer_loader=lambda: scorer, limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        client.post("/predict", json=_order(seller_city="sao paulo"))
    features, stage = scorer.calls[0]
    assert stage == 1
    assert set(features) == set(STAGE1_FEATURES)


def test_predict_without_cities_uses_state_fallback():
    scorer = _StubScorer()
    app = create_app(
        scorer_loader=lambda: scorer, limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.post("/predict", json=_order())
    assert resp.status_code == 200
    features, _ = scorer.calls[0]
    assert "seller_city" not in features
    # state centroid fallback still produces a distance or NaN, never a crash
    assert "dist_km" in features


def test_predict_unknown_state_422():
    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.post("/predict", json=_order(seller_state="XX"))
    assert resp.status_code == 422
    assert any("seller_state" in p for p in resp.json()["detail"])


def test_predict_city_from_another_state_422():
    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        # "sao paulo" belongs to SP, not RJ
        resp = client.post(
            "/predict",
            json=_order(seller_state="RJ", seller_city="sao paulo"),
        )
    assert resp.status_code == 422
    assert any("state average" in p for p in resp.json()["detail"])


def test_predict_month_13_fails_schema():
    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.post("/predict", json=_order(purchase_month=13))
    assert resp.status_code == 422


def test_predict_sellers_exceed_items_fails_schema():
    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.post("/predict", json=_order(n_items=1, n_sellers=2))
    assert resp.status_code == 422


def test_predict_value_outside_limits_422():
    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.post("/predict", json=_order(est_days=999.0))
    assert resp.status_code == 422
    assert any("est_days" in p for p in resp.json()["detail"])


def test_predict_extra_field_rejected():
    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.post("/predict", json=_order(carrier_days=2.0))
    assert resp.status_code == 422


def test_predict_missing_required_field_422():
    order = _order()
    del order["est_days"]
    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.post("/predict", json=order)
    assert resp.status_code == 422


def _order2_api(**overrides):
    base = {"carrier_days": 3.0, "approve_hours": 12.0}
    base.update(overrides)
    return _order(**base)


def test_predict_stage2_valid_order():
    scorer = _StubScorer()
    app = create_app(scorer_loader=lambda: scorer, limits_loader=lambda: _limits())
    with TestClient(app) as client:
        resp = client.post("/predict/stage2", json=_order2_api())
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"probability", "risk", "reasons", "stage", "note"}
    assert body["stage"] == 2
    features, stage = scorer.calls[0]
    assert stage == 2
    assert set(features) == set(STAGE2_FEATURES)
    assert features["carrier_days"] == 3.0
    assert features["approve_hours"] == 12.0


def test_predict_stage2_missing_carrier_days_422():
    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.post("/predict/stage2", json=_order(approve_hours=12.0))
    assert resp.status_code == 422


def test_predict_stage2_negative_approve_hours_422():
    app = create_app(
        scorer_loader=lambda: _StubScorer(), limits_loader=lambda: _limits()
    )
    with TestClient(app) as client:
        resp = client.post(
            "/predict/stage2", json=_order2_api(approve_hours=-1.0)
        )
    assert resp.status_code == 422


def test_predict_stage2_carrier_days_outside_limits_422():
    limits = _limits()
    lim, city, state = limits
    lim = dict(lim)
    lim["ranges"] = dict(lim["ranges"])
    lim["ranges"]["carrier_days"] = {"min": 0.0, "max": 10.0}
    app = create_app(
        scorer_loader=lambda: _StubScorer(),
        limits_loader=lambda: (lim, city, state),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/predict/stage2", json=_order2_api(carrier_days=50.0)
        )
    assert resp.status_code == 422
    assert any("carrier_days" in p for p in resp.json()["detail"])


def test_predict_stage2_not_ready_503():
    def missing():
        raise FileNotFoundError("models/stage2_calibrated.joblib")

    app = create_app(scorer_loader=missing, limits_loader=lambda: _limits())
    with TestClient(app) as client:
        resp = client.post("/predict/stage2", json=_order2_api())
    assert resp.status_code == 503


# --- API contract tests -------------------------------------------------------


def _ready_client(scorer=None):
    scorer = scorer or _StubScorer()
    app = create_app(scorer_loader=lambda: scorer, limits_loader=lambda: _limits())
    return app, TestClient(app, raise_server_exceptions=False), scorer


def test_same_order_twice_identical_both_endpoints():
    app, client, _ = _ready_client()
    order2 = _order2_api(seller_city="sao paulo")
    with client:
        a1, a2 = client.post("/predict", json=_order()), client.post("/predict", json=_order())
        b1, b2 = client.post("/predict/stage2", json=order2), client.post("/predict/stage2", json=order2)
    assert a1.json() == a2.json()
    assert b1.json() == b2.json()


def test_response_contract_keys_and_ranges():
    app, client, _ = _ready_client()
    with client:
        body = client.post("/predict", json=_order()).json()
    assert set(body) == {"probability", "risk", "reasons", "stage", "note"}
    assert 0.0 <= body["probability"] <= 1.0
    assert len(body["reasons"]) == 3
    assert all(isinstance(r, str) for r in body["reasons"])


def test_malformed_bodies_return_422_not_500():
    app, client, _ = _ready_client()
    with client:
        r_text = client.post(
            "/predict", content="this is not json",
            headers={"Content-Type": "application/json"},
        )
        r_empty = client.post("/predict", content=b"")
        r_wrong_type = client.post("/predict", json=_order(est_days="not a number"))
    assert r_text.status_code == 422
    assert r_empty.status_code == 422
    assert r_wrong_type.status_code == 422


def test_very_large_number_rejected_by_limits():
    app, client, _ = _ready_client()
    with client:
        resp = client.post("/predict", json=_order(est_days=10**9))
    assert resp.status_code == 422
    assert any("est_days" in p for p in resp.json()["detail"])


def test_unknown_category_and_wrong_city_readable_422():
    app, client, _ = _ready_client()
    with client:
        r_cat = client.post("/predict", json=_order(category="mystery_cat"))
        r_city = client.post(
            "/predict",
            json=_order(seller_state="RJ", seller_city="sao paulo"),
        )
    assert r_cat.status_code == 422 and "category" in str(r_cat.json()["detail"])
    assert r_city.status_code == 422 and "state average" in str(r_city.json()["detail"])


def test_openapi_lists_all_routes():
    app, client, _ = _ready_client()
    with client:
        paths = client.get("/openapi.json").json()["paths"]
    assert "/health" in paths
    assert "/meta" in paths
    assert "/predict" in paths
    assert "/predict/stage2" in paths


def test_meta_returns_expected_keys_and_cutoffs():
    limits, city, state = _limits()
    limits = dict(limits)
    limits["ranges"] = {
        "est_days": {"min": 1.0, "max": 60.0},
        "carrier_days": {"min": 0.0, "max": 20.0},
        "approve_hours": {"min": 0.0, "max": 72.0},
    }
    scorer = _StubScorer(thresholds={1: (0.08, 0.16), 2: (0.11, 0.22)})
    app = create_app(
        scorer_loader=lambda: scorer,
        limits_loader=lambda: (limits, city, state),
    )
    with TestClient(app) as client:
        resp = client.get("/meta")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {
        "states",
        "cities_by_state",
        "categories",
        "payment_types",
        "ranges",
        "cutoffs",
        "note",
    }
    assert body["states"] == ["RJ", "SP"]
    assert body["cities_by_state"]["SP"] == ["sao paulo"]
    assert body["categories"] == ["cat_a"]
    assert body["payment_types"] == ["credit_card"]
    assert "carrier_days" in body["ranges"]
    assert "approve_hours" in body["ranges"]
    assert body["cutoffs"] == {
        "1": {"medium": 0.08, "high": 0.16},
        "2": {"medium": 0.11, "high": 0.22},
    }
    assert body["note"]


def test_meta_not_ready_503():
    def missing():
        raise FileNotFoundError("models/limits.json")

    app = create_app(scorer_loader=lambda: _StubScorer(), limits_loader=missing)
    with TestClient(app) as client:
        resp = client.get("/meta")
    assert resp.status_code == 503


def test_prediction_routes_reject_get():
    app, client, _ = _ready_client()
    with client:
        assert client.get("/predict").status_code == 405
        assert client.get("/predict/stage2").status_code == 405


def test_scorer_error_returns_clean_500():
    class _Boom:
        def score(self, features, stage, top_k=3):
            raise RuntimeError("kaboom internal detail")

    app, client, _ = _ready_client(scorer=_Boom())
    with client:
        resp = client.post("/predict", json=_order())
    assert resp.status_code == 500
    assert "kaboom" not in resp.text
    assert "Traceback" not in resp.text
