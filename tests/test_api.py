import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import create_app
from src.config import STAGE1_FEATURES, STAGE2_FEATURES


class _StubScorer:
    def __init__(self):
        self.calls = []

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
