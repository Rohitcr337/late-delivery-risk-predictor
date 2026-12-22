import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import create_app


class _StubScorer:
    pass


def _client_with(loader):
    app = create_app(scorer_loader=loader)
    return app, TestClient(app)


def test_health_when_ready():
    app, client = _client_with(lambda: _StubScorer())
    with client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body == {"status": "ok", "ready": True, "stages": [1, 2]}


def test_health_when_not_ready():
    def missing():
        raise FileNotFoundError("models/stage1_calibrated.joblib")

    app, client = _client_with(missing)
    with client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["ready"] is False


def test_get_scorer_raises_503_when_not_ready():
    def missing():
        raise FileNotFoundError("models/thresholds.json")

    app, client = _client_with(missing)
    with client:
        with pytest.raises(HTTPException) as exc:
            app.get_scorer()
    assert exc.value.status_code == 503
    assert "models/stage1_calibrated.joblib" in exc.value.detail
