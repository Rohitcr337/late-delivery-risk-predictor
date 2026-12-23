import numpy as np
import pytest
from pydantic import ValidationError

from app.schemas import (
    OrderStage1,
    OrderStage2,
    check_against_limits,
    order_to_features,
)
from src.config import STAGE1_FEATURES, STAGE2_FEATURES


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
    return OrderStage1(**base)


def _limits():
    return {
        "ranges": {
            "est_days": {"min": 5.0, "max": 30.0},
            "total_price": {"min": 0.0, "max": 500.0},
        },
        "allowed": {
            "category": ["cat_a", "cat_b"],
            "seller_state": ["SP", "RJ"],
            "customer_state": ["SP", "RJ", "BA"],
            "payment_type": ["credit_card", "boleto"],
        },
        "state_cities": {"SP": ["sao paulo", "campinas"], "RJ": ["rio de janeiro"]},
    }


def _centroids():
    return (
        {"sao paulo|SP": [-23.5, -46.6], "rio de janeiro|RJ": [-22.9, -43.2]},
        {"SP": [-23.55, -46.63], "RJ": [-22.91, -43.17]},
    )


def test_required_and_optional_fields():
    order = _order()
    assert order.est_days == 20.0
    assert order.category is None
    assert order.seller_city is None
    assert order.payment_type is None
    full = _order(
        category="cat_a",
        seller_city="sao paulo",
        customer_city="rio de janeiro",
        customer_state="RJ",
        payment_type="boleto",
        installments=3,
        ship_limit_days=7.5,
        total_weight_g=500.0,
        total_volume_cm3=1000.0,
        mean_photos=2.0,
    )
    assert full.installments == 3


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        _order(carrier_days=3.0)
    with pytest.raises(ValidationError):
        _order(approve_hours=12.0)
    with pytest.raises(ValidationError):
        _order(order_id="abc")


def test_fixed_checks():
    with pytest.raises(ValidationError):
        _order(est_days=-1.0)
    with pytest.raises(ValidationError):
        _order(total_price=-5.0)
    with pytest.raises(ValidationError):
        _order(total_weight_g=-1.0)
    with pytest.raises(ValidationError):
        _order(n_items=1, n_sellers=2)  # sellers cannot exceed items
    with pytest.raises(ValidationError):
        _order(purchase_month=13)
    with pytest.raises(ValidationError):
        _order(purchase_weekday=7)
    with pytest.raises(ValidationError):
        _order(purchase_hour=24)
    with pytest.raises(ValidationError):
        _order(n_items=0)


def test_missing_required_field():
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
    del base["est_days"]
    with pytest.raises(ValidationError):
        OrderStage1(**base)


def test_check_against_limits_problems():
    order = _order(est_days=99.0, category="unknown_cat", payment_type="crypto")
    problems = check_against_limits(order, _limits())
    assert any("est_days" in p and "outside the expected range" in p for p in problems)
    assert any("unknown category" in p for p in problems)
    assert any("unknown payment_type" in p for p in problems)


def test_check_against_limits_unknown_state():
    order = _order(seller_state="XX")
    problems = check_against_limits(order, _limits())
    assert any("unknown seller_state" in p for p in problems)


def test_check_against_limits_city_state_mismatch():
    order = _order(seller_city="rio de janeiro", seller_state="SP")
    problems = check_against_limits(order, _limits())
    assert any("seller city" in p and "state average" in p for p in problems)


def test_check_against_limits_valid_order_clean():
    order = _order(seller_city="sao paulo", customer_state="RJ")
    assert check_against_limits(order, _limits()) == []


def test_order_to_features_exact_keys_and_distance():
    order = _order(
        seller_city="sao paulo",
        customer_city="rio de janeiro",
        customer_state="RJ",
    )
    city_c, state_c = _centroids()
    features = order_to_features(order, city_c, state_c)
    assert set(features) == set(STAGE1_FEATURES)
    assert len(features) == len(STAGE1_FEATURES)
    assert "seller_city" not in features and "customer_city" not in features
    assert features["same_city"] == 0
    assert features["same_state"] == 0
    assert features["dist_km"] > 0
    assert features["est_days"] == 20.0
    assert features["payment_type"] is None


def test_order_to_features_same_city():
    order = _order(seller_city="sao paulo", customer_city="sao paulo")
    city_c, state_c = _centroids()
    features = order_to_features(order, city_c, state_c)
    assert features["same_city"] == 1
    assert features["same_state"] == 1
    assert features["dist_km"] == pytest.approx(0.0)


def _order2(**overrides):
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
        "carrier_days": 3.0,
        "approve_hours": 12.0,
    }
    base.update(overrides)
    return OrderStage2(**base)


def test_order_stage2_requires_stage2_fields():
    with pytest.raises(ValidationError):
        _order2(carrier_days=None)
    with pytest.raises(ValidationError):
        _order2(approve_hours=None)
    order = _order2()
    assert order.carrier_days == 3.0
    assert order.approve_hours == 12.0


def test_order_stage2_rejects_negative_and_extra():
    with pytest.raises(ValidationError):
        _order2(carrier_days=-1.0)
    with pytest.raises(ValidationError):
        _order2(approve_hours=-0.5)
    with pytest.raises(ValidationError):
        _order2(review_score=5)


def test_stage2_limits_check_covers_new_fields():
    limits = _limits()
    limits["ranges"]["carrier_days"] = {"min": 0.5, "max": 10.0}
    limits["ranges"]["approve_hours"] = {"min": 0.0, "max": 100.0}
    assert check_against_limits(_order2(carrier_days=3.0), limits) == []
    problems = check_against_limits(_order2(carrier_days=50.0), limits)
    assert any("carrier_days" in p for p in problems)
    # a Stage 1 order has no carrier_days attribute -> nothing to check
    assert check_against_limits(_order(), limits) == []


def test_order_to_features_stage2_keys():
    order = _order2(seller_city="sao paulo")
    city_c, state_c = _centroids()
    features = order_to_features(order, city_c, state_c)
    assert set(features) == set(STAGE2_FEATURES)
    assert features["carrier_days"] == 3.0
    assert features["approve_hours"] == 12.0
    assert "seller_city" not in features
