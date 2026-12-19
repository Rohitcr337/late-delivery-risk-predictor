import pandas as pd

from src.build_table import build_feature_table
from src.config import FORBIDDEN_FEATURES, STAGE1_FEATURES, STAGE2_FEATURES

# A feature name is forbidden on an exact match or on these substrings.
_FORBIDDEN_SUBSTRINGS = ("review", "delivered_customer")

CITY_CENTROIDS = {"citya|SP": [-10.0, -50.0]}
STATE_CENTROIDS = {"SP": [-10.5, -50.5]}


def _forbidden_hits(features):
    """Return the names that are forbidden, by exact match or substring."""
    return [
        name
        for name in features
        if name in FORBIDDEN_FEATURES
        or any(part in name for part in _FORBIDDEN_SUBSTRINGS)
    ]


def test_stage1_features_have_no_forbidden_names():
    assert _forbidden_hits(STAGE1_FEATURES) == []


def test_stage2_features_have_no_forbidden_names():
    assert _forbidden_hits(STAGE2_FEATURES) == []


def test_stage2_only_features_are_not_in_stage1():
    assert "carrier_days" not in STAGE1_FEATURES
    assert "approve_hours" not in STAGE1_FEATURES


def test_stage2_features_are_stage1_plus_two_in_order():
    assert STAGE2_FEATURES == STAGE1_FEATURES + ["carrier_days", "approve_hours"]


def _tables():
    orders = pd.DataFrame(
        [
            [
                "o1", "c1", "delivered",
                "2018-01-01 10:00:00", "2018-01-01 12:00:00",
                "2018-01-03 09:00:00", "2018-01-12 12:00:00", "2018-01-10 00:00:00",
            ],
        ],
        columns=[
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    for col in [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]:
        orders[col] = pd.to_datetime(orders[col])

    order_items = pd.DataFrame(
        [["o1", 1, "p1", "s1", "2018-01-04 00:00:00", 10.0, 1.0]],
        columns=[
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ],
    )
    order_items["shipping_limit_date"] = pd.to_datetime(order_items["shipping_limit_date"])

    products = pd.DataFrame(
        [["p1", "cat_a", 2, 100.0, 1.0, 2.0, 3.0]],
        columns=[
            "product_id",
            "product_category_name",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ],
    )
    translation = pd.DataFrame(
        [["cat_a", "category a english"]],
        columns=["product_category_name", "product_category_name_english"],
    )
    customers = pd.DataFrame(
        [["c1", "citya", "SP"]],
        columns=["customer_id", "customer_city", "customer_state"],
    )
    sellers = pd.DataFrame(
        [["s1", "citya", "SP"]], columns=["seller_id", "seller_city", "seller_state"]
    )
    payments = pd.DataFrame(
        [["o1", 1, "credit_card", 1, 15.0]],
        columns=[
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ],
    )
    return {
        "orders": orders,
        "order_items": order_items,
        "products": products,
        "category_translation": translation,
        "customers": customers,
        "sellers": sellers,
        "order_payments": payments,
    }


def test_feature_table_has_exact_columns_and_no_leakage():
    table, _ = build_feature_table(_tables(), CITY_CENTROIDS, STATE_CENTROIDS)

    assert list(table.columns) == [
        "order_id",
        "order_purchase_timestamp",
        "late",
    ] + STAGE2_FEATURES
    assert _forbidden_hits(table.columns) == []


def test_check_flags_a_forbidden_name_added_to_a_copy():
    # canary: the same check must fail when a forbidden name is added,
    # so the leakage test above is not vacuous.
    assert _forbidden_hits(list(STAGE1_FEATURES) + ["order_delivered_customer_date"]) == [
        "order_delivered_customer_date"
    ]
    assert _forbidden_hits(list(STAGE2_FEATURES) + ["review_score"]) == ["review_score"]
