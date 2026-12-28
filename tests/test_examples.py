"""Tests for app.examples loading, state application, and schema validity."""

from pathlib import Path

from app.dashboard import build_stage1_payload
from app.examples import (
    DEFAULT_SAMPLE_PATH,
    ExampleOrder,
    apply_example,
    load_examples,
)
from app.schemas import OrderStage1, OrderStage2


def test_load_examples_returns_three_typed_orders():
    examples = load_examples(DEFAULT_SAMPLE_PATH)
    assert len(examples) == 3
    for ex in examples:
        assert isinstance(ex, ExampleOrder)
        assert ex.label
        assert ex.description
        assert ex.scenario
        assert ex.values["category"]
        assert ex.values["payment_type"]
        assert ex.values["carrier_days"] is not None
        assert ex.values["approve_hours"] is not None
        # Button labels must stay short enough to avoid truncation.
        assert len(ex.label) <= 22


def test_load_examples_missing_or_short_file_returns_empty(tmp_path: Path):
    assert load_examples(tmp_path / "does_not_exist.csv") == []
    tiny = tmp_path / "tiny.csv"
    tiny.write_text(
        "scenario,est_days\nonly one,10\nonly two,12\n",
        encoding="utf-8",
    )
    assert load_examples(tiny) == []


def test_apply_example_fills_all_keys_and_clears_results():
    example = ExampleOrder(
        label="Sample",
        description="Desc",
        scenario="scen",
        values={
            "category": "electronics",
            "total_price": 100.0,
            "total_freight": 20.0,
            "total_weight_g": 1500.0,
            "total_volume_cm3": 4000.0,
            "n_items": 2,
            "n_sellers": 1,
            "seller_state": "SP",
            "seller_city": "sao paulo",
            "customer_state": "RJ",
            "customer_city": None,
            "est_days": 15.0,
            "ship_limit_days": 5.0,
            "purchase_month": 11,
            "purchase_weekday": 4,
            "purchase_hour": 14,
            "payment_type": "credit_card",
            "installments": 3,
            "carrier_days": 4.0,
            "approve_hours": 10.0,
        },
    )
    state = {"stage1_result": {"risk": "High"}, "score_submitted": True}
    apply_example(example, state)

    keys = list(state.keys())
    assert keys.index("score_seller_state") < keys.index("score_seller_city")
    assert keys.index("score_customer_state") < keys.index("score_customer_city")
    assert state["score_seller_state"] == "SP"
    assert state["score_seller_city"] == "sao paulo"
    assert state["score_customer_state"] == "RJ"
    assert state["score_customer_city"] == "Use state average"
    assert state["score_category"] == "electronics"
    assert state["score_purchase_month"] == "November"
    assert state["score_purchase_weekday"] == "Friday"
    assert state["score_purchase_hour"] == 14
    assert state["stage2_carrier_days"] == 4.0
    assert state["stage2_approve_hours"] == 10.0
    assert state["stage1_result"] is None
    assert state["score_submitted"] is False


def test_examples_validate_against_api_schemas():
    for ex in load_examples(DEFAULT_SAMPLE_PATH):
        payload1 = build_stage1_payload(ex.values)
        assert "carrier_days" not in payload1
        assert "approve_hours" not in payload1
        OrderStage1(**payload1)
        payload2 = dict(
            payload1,
            carrier_days=float(ex.values["carrier_days"]),
            approve_hours=float(ex.values["approve_hours"]),
        )
        OrderStage2(**payload2)
