"""Tests for app.ui.queue_tab pure functions and HTML rendering."""

import pytest

from app import client as api_client
from app.ui.queue_tab import (
    SORT_OPTIONS,
    filter_rows,
    queue_rows,
    queue_summary,
    render_queue_table,
    score_orders_parallel,
    sort_rows,
)


def _sample_orders():
    return [
        {
            "scenario": "Alpha local",
            "values": {
                "seller_state": "SP",
                "customer_state": "SP",
                "category": "books",
                "est_days": 5.0,
                "n_items": 1,
                "n_sellers": 1,
                "total_price": 30.0,
                "total_freight": 8.0,
                "purchase_month": 6,
                "purchase_weekday": 2,
                "purchase_hour": 10,
                "carrier_days": 1.0,
                "approve_hours": 2.0,
            },
        },
        {
            "scenario": "Beta cross-state",
            "values": {
                "seller_state": "SP",
                "customer_state": "RJ",
                "category": "electronics",
                "est_days": 12.0,
                "n_items": 2,
                "n_sellers": 1,
                "total_price": 200.0,
                "total_freight": 30.0,
                "purchase_month": 11,
                "purchase_weekday": 4,
                "purchase_hour": 14,
                "carrier_days": 6.0,
                "approve_hours": 20.0,
            },
        },
        {
            "scenario": "Gamma failed",
            "values": {
                "seller_state": "MG",
                "customer_state": "BA",
                "category": "toys",
                "est_days": 10.0,
                "n_items": 1,
                "n_sellers": 1,
                "total_price": 50.0,
                "total_freight": 10.0,
                "purchase_month": 4,
                "purchase_weekday": 1,
                "purchase_hour": 9,
                "carrier_days": 3.0,
                "approve_hours": 5.0,
            },
        },
    ]


def _sample_results():
    return [
        {
            "ok": True,
            "stage1": {"probability": 0.05, "risk": "Low", "reasons": ["local (lowers risk)"]},
            "stage2": {"probability": 0.11, "risk": "Medium", "reasons": ["slow handoff (raises risk)"]},
        },
        {
            "ok": True,
            "stage1": {"probability": 0.14, "risk": "Medium", "reasons": ["rj (raises risk)"]},
            "stage2": {"probability": 0.24, "risk": "High", "reasons": ["same state (lowers risk)"]},
        },
        {
            "ok": False,
            "unreachable": False,
            "problems": ["bad field <script>x</script>"],
        },
    ]


def test_queue_rows_summary_and_arrow_conversion():
    rows = queue_rows(_sample_orders(), _sample_results())
    assert len(rows) == 3
    assert rows[0]["route"] == "SP → SP"
    assert rows[0]["main_reason"] == "↑ slow handoff"
    assert rows[0]["delta_pp"] == pytest.approx(6.0)
    assert rows[1]["main_reason"] == "↓ same state"
    assert rows[1]["delta_pp"] == pytest.approx(10.0)
    assert rows[2]["scored"] is False
    assert "bad field" in rows[2]["error"]

    summary = queue_summary(rows)
    assert summary == {
        "orders_scored": 2,
        "high_stage2": 1,
        "medium_stage2": 1,
        "avg_delta_pp": pytest.approx(8.0),
    }


def test_filter_and_sort_rows():
    rows = queue_rows(_sample_orders(), _sample_results())
    assert len(filter_rows(rows, query="rj")) == 1
    assert len(filter_rows(rows, query="electronics")) == 1
    assert [r["scenario"] for r in filter_rows(rows, band="High")] == ["Beta cross-state"]
    assert [r["scenario"] for r in filter_rows(rows, band="Medium")] == ["Alpha local"]
    assert filter_rows(rows, band="Low") == []

    by_prob = sort_rows(rows, SORT_OPTIONS[0])
    assert [r["scenario"] for r in by_prob] == [
        "Beta cross-state",
        "Alpha local",
        "Gamma failed",
    ]
    by_label = sort_rows(rows, SORT_OPTIONS[2])
    assert [r["scenario"] for r in by_label] == [
        "Alpha local",
        "Beta cross-state",
        "Gamma failed",
    ]


def test_render_queue_table_escapes_html_and_shows_failed_row():
    orders = _sample_orders()
    orders[0]["scenario"] = "<script>alert(1)</script>"
    rows = queue_rows(orders, _sample_results())
    out = render_queue_table(rows)
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert 'scope="col"' in out
    assert "Sample orders (hand-written), scored by the API" in out
    assert "not scored" in out
    assert "24.0%" in out


def test_score_orders_parallel_handles_all_unreachable():
    orders = _sample_orders()[:2]

    def fail(_payload):
        raise api_client.ApiUnreachable("down")

    results, all_unreach = score_orders_parallel(orders, predict_s1=fail, predict_s2=fail)
    assert all_unreach is True
    assert all(not r["ok"] for r in results)
