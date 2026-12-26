"""Tests for app.client using httpx.MockTransport (no real network)."""

import json

import httpx
import pytest

from app import client as api_client


def _mock_transport(handler):
    return httpx.MockTransport(handler)


def test_get_health_success():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/health"
        return httpx.Response(200, json={"status": "ok", "ready": True, "stages": [1, 2]})

    res = api_client.get_health(transport=_mock_transport(handler))
    assert res == {"status": "ok", "ready": True, "stages": [1, 2]}


def test_get_meta_success():
    payload = {
        "states": ["RJ", "SP"],
        "cities_by_state": {"SP": ["sao paulo"]},
        "categories": ["health_beauty"],
        "payment_types": ["credit_card"],
        "ranges": {"est_days": {"min": 1.0, "max": 60.0}},
        "cutoffs": {"1": {"medium": 0.08, "high": 0.16}, "2": {"medium": 0.1, "high": 0.2}},
        "note": "Predicted risk.",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/meta"
        return httpx.Response(200, json=payload)

    res = api_client.get_meta(transport=_mock_transport(handler))
    assert res == payload


def test_predict_stage1_and_stage2_success():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content.decode())))
        return httpx.Response(
            200,
            json={
                "probability": 0.12,
                "risk": "Medium",
                "reasons": ["a (raises risk)"],
                "stage": 1 if request.url.path == "/predict" else 2,
                "note": "Predicted risk.",
            },
        )

    transport = _mock_transport(handler)
    r1 = api_client.predict_stage1({"est_days": 10.0}, transport=transport)
    r2 = api_client.predict_stage2(
        {"est_days": 10.0, "carrier_days": 2.0, "approve_hours": 1.0},
        transport=transport,
    )
    assert r1["stage"] == 1
    assert r2["stage"] == 2
    assert seen[0] == ("/predict", {"est_days": 10.0})
    assert seen[1] == (
        "/predict/stage2",
        {"est_days": 10.0, "carrier_days": 2.0, "approve_hours": 1.0},
    )


def test_422_string_list_problems():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422, json={"detail": ["est_days=999 is outside the expected range"]}
        )

    with pytest.raises(api_client.ApiError) as exc:
        api_client.predict_stage1({"est_days": 999}, transport=_mock_transport(handler))
    assert exc.value.status == 422
    assert exc.value.problems == ["est_days=999 is outside the expected range"]


def test_422_pydantic_detail_turned_into_readable_problems():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={
                "detail": [
                    {
                        "loc": ["body", "n_sellers"],
                        "msg": "Value error, n_sellers cannot exceed n_items",
                    },
                    {"loc": ["body", "est_days"], "msg": "Field required"},
                ]
            },
        )

    with pytest.raises(api_client.ApiError) as exc:
        api_client.predict_stage1({}, transport=_mock_transport(handler))
    assert exc.value.status == 422
    assert exc.value.problems == [
        "n_sellers: Value error, n_sellers cannot exceed n_items",
        "est_days: Field required",
    ]


def test_503_raises_api_error():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "Scorer is not loaded."})

    with pytest.raises(api_client.ApiError) as exc:
        api_client.get_meta(transport=_mock_transport(handler))
    assert exc.value.status == 503
    assert exc.value.problems == ["Scorer is not loaded."]


def test_connection_failure_raises_api_unreachable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(api_client.ApiUnreachable):
        api_client.get_meta(transport=_mock_transport(handler))
