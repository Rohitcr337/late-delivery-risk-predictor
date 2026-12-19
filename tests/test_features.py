import pandas as pd
import pytest

from src.config import STAGE1_FEATURES
from src.features import (
    ITEM_FEATURE_COLUMNS,
    PARTY_FEATURE_COLUMNS,
    PRODUCT_FEATURE_COLUMNS,
    STAGE2_FEATURE_COLUMNS,
    TIME_FEATURE_COLUMNS,
    build_label,
    item_features,
    party_features,
    product_features,
    stage2_features,
    time_features,
)
from src.geo import DISTANCE_FEATURE_COLUMNS

COLUMNS = [
    "order_id",
    "order_status",
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def _frame(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def _to_datetimes(df):
    df["order_delivered_customer_date"] = pd.to_datetime(
        df["order_delivered_customer_date"]
    )
    df["order_estimated_delivery_date"] = pd.to_datetime(df["order_estimated_delivery_date"])
    return df


def test_build_label_cases():
    df = _to_datetimes(
        _frame(
            [
                # delivered later on the estimated date -> not late
                ["o1", "delivered", "2018-01-01", "2018-01-10 23:00:00", "2018-01-10 00:00:00"],
                # delivered the day after the estimate, just after midnight -> late
                ["o2", "delivered", "2018-01-01", "2018-01-11 00:30:00", "2018-01-10 23:59:00"],
                # delivered the day before the estimate -> not late
                ["o3", "delivered", "2018-01-01", "2018-01-09 23:59:00", "2018-01-10 00:00:00"],
                # delivered exactly at the estimate -> not late
                ["o4", "delivered", "2018-01-01", "2018-01-10 12:00:00", "2018-01-10 12:00:00"],
                # delivered status but no delivered date -> dropped
                ["o5", "delivered", "2018-01-01", None, "2018-01-10 12:00:00"],
                # non-delivered status with a delivered date -> dropped
                ["o6", "shipped", "2018-01-01", "2018-01-12 00:00:00", "2018-01-10 12:00:00"],
            ]
        )
    )

    result = build_label(df)

    assert list(result["order_id"]) == ["o1", "o2", "o3", "o4"]
    assert result["late"].tolist() == [0, 1, 0, 0]
    assert result["late"].dtype == "int64"
    # all original columns are kept
    assert list(result.columns) == COLUMNS + ["late"]


def test_build_label_does_not_modify_input():
    df = _to_datetimes(
        _frame(
            [
                ["o1", "delivered", "2018-01-01", "2018-01-11", "2018-01-10"],
                ["o2", "canceled", "2018-01-01", None, "2018-01-10"],
            ]
        )
    )
    before = df.copy(deep=True)

    build_label(df)

    pd.testing.assert_frame_equal(df, before)
    assert "late" not in df.columns


def _items_frame(rows):
    return pd.DataFrame(
        rows,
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


def test_item_features_aggregates_per_order():
    df = _items_frame(
        [
            # order a: 3 items, 2 sellers
            ["a", 1, "p1", "s1", "2018-01-01", 10.0, 1.0],
            ["a", 2, "p2", "s1", "2018-01-01", 20.0, 2.0],
            ["a", 3, "p3", "s2", "2018-01-01", 30.0, 3.0],
            # order b: 2 items, 2 sellers
            ["b", 1, "p1", "s1", "2018-01-01", 5.0, 4.0],
            ["b", 2, "p2", "s2", "2018-01-01", 5.0, 5.0],
            # order c: 1 item, 1 seller
            ["c", 1, "p1", "s1", "2018-01-01", 7.0, 6.0],
        ]
    )

    result = item_features(df).set_index("order_id")

    assert result.loc["a", "n_items"] == 3
    assert result.loc["a", "n_sellers"] == 2
    assert result.loc["a", "total_price"] == 60.0
    assert result.loc["a", "total_freight"] == 6.0
    assert result.loc["b", "n_items"] == 2
    assert result.loc["b", "n_sellers"] == 2
    assert result.loc["b", "total_price"] == 10.0
    assert result.loc["b", "total_freight"] == 9.0
    assert result.loc["c", "n_items"] == 1
    assert result.loc["c", "n_sellers"] == 1
    assert result.loc["c", "total_price"] == 7.0
    assert result.loc["c", "total_freight"] == 6.0


def test_item_features_does_not_modify_input():
    df = _items_frame([["a", 1, "p1", "s1", "2018-01-01", 1.0, 1.0]])
    before = df.copy(deep=True)
    item_features(df)
    pd.testing.assert_frame_equal(df, before)


PRODUCTS_COLS = [
    "product_id",
    "product_category_name",
    "product_photos_qty",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]


def _products_frame():
    return pd.DataFrame(
        [
            ["p1", "cat_a", 2, 100.0, 1.0, 2.0, 3.0],
            ["p2", "cat_b_no_translation", 4, 200.0, 2.0, 3.0, 4.0],
            ["p3", "cat_a", 1, None, 1.0, 1.0, 1.0],
            ["p4", None, 3, 50.0, 1.0, 1.0, 1.0],
            ["p5", "cat_c", 5, 10.0, None, 1.0, 1.0],
            ["p6", "cat_b_no_translation", 1, 1.0, 1.0, 1.0, 1.0],
        ],
        columns=PRODUCTS_COLS,
    )


def _translation_frame():
    return pd.DataFrame(
        [
            ["cat_a", "category A english"],
            ["cat_c", "category C english"],
        ],
        columns=["product_category_name", "product_category_name_english"],
    )


def _product_items_frame():
    # rows deliberately shuffled: order a has item_id 2 before item_id 1
    return _items_frame(
        [
            ["a", 2, "p2", "s1", "2018-01-01", 1.0, 1.0],
            ["a", 1, "p1", "s1", "2018-01-01", 1.0, 1.0],
            ["b", 1, "p3", "s1", "2018-01-01", 1.0, 1.0],
            ["c", 1, "p4", "s1", "2018-01-01", 1.0, 1.0],
            ["d", 1, "p5", "s1", "2018-01-01", 1.0, 1.0],
            ["e", 1, "p6", "s1", "2018-01-01", 1.0, 1.0],
        ]
    )


def test_product_features_values():
    result = product_features(
        _product_items_frame(), _products_frame(), _translation_frame()
    ).set_index("order_id")

    # first item is the lowest order_item_id (p1), not the first row (p2)
    assert result.loc["a", "category"] == "category A english"
    assert result.loc["a", "total_weight_g"] == 300.0
    assert result.loc["a", "total_volume_cm3"] == pytest.approx(30.0)
    assert result.loc["a", "mean_photos"] == pytest.approx(3.0)


def test_product_features_missing_weight_and_volume():
    result = product_features(
        _product_items_frame(), _products_frame(), _translation_frame()
    ).set_index("order_id")

    # order b: one item has no weight -> empty total weight, volume still sums
    assert pd.isna(result.loc["b", "total_weight_g"])
    assert result.loc["b", "total_volume_cm3"] == pytest.approx(1.0)
    # order d: missing dimensions -> empty total volume, weight still sums
    assert pd.isna(result.loc["d", "total_volume_cm3"])
    assert result.loc["d", "total_weight_g"] == 10.0


def test_product_features_category_fallbacks():
    result = product_features(
        _product_items_frame(), _products_frame(), _translation_frame()
    ).set_index("order_id")

    assert result.loc["c", "category"] == "unknown"  # missing category
    assert result.loc["d", "category"] == "category C english"
    # category exists but has no English translation -> keep original name
    assert result.loc["e", "category"] == "cat_b_no_translation"


def test_party_features_first_item_and_payment():
    orders = pd.DataFrame(
        [
            ["o1", "c1"],
            ["o2", "c2"],
            ["o3", "c3"],
        ],
        columns=["order_id", "customer_id"],
    )
    customers = pd.DataFrame(
        [["c1", "SP"], ["c2", "RJ"], ["c3", "MG"]],
        columns=["customer_id", "customer_state"],
    )
    sellers = pd.DataFrame(
        [["s1", "SP"], ["s2", "RJ"]],
        columns=["seller_id", "seller_state"],
    )
    # o1 rows shuffled: item_id 2 (seller s2) appears before item_id 1 (seller s1)
    order_items = _items_frame(
        [
            ["o1", 2, "p2", "s2", "2018-01-01", 1.0, 1.0],
            ["o1", 1, "p1", "s1", "2018-01-01", 1.0, 1.0],
            ["o2", 1, "p1", "s2", "2018-01-01", 1.0, 1.0],
        ]
    )
    payments = pd.DataFrame(
        [
            ["o1", 2, "credit_card", 3, 100.0],
            ["o1", 1, "boleto", 1, 50.0],
            ["o2", 1, "voucher", 2, 20.0],
        ],
        columns=[
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ],
    )

    result = party_features(orders, order_items, customers, sellers, payments).set_index(
        "order_id"
    )

    # customer_state from orders.customer_id
    assert result.loc["o1", "customer_state"] == "SP"
    assert result.loc["o2", "customer_state"] == "RJ"
    # seller_state from the first item (lowest order_item_id -> s1 -> SP)
    assert result.loc["o1", "seller_state"] == "SP"
    assert result.loc["o2", "seller_state"] == "RJ"
    # payment_type from the first payment (lowest payment_sequential -> boleto)
    assert result.loc["o1", "payment_type"] == "boleto"
    assert result.loc["o2", "payment_type"] == "voucher"
    # installments is the maximum
    assert result.loc["o1", "installments"] == 3
    assert result.loc["o2", "installments"] == 2


def test_party_features_order_without_payment_or_items():
    orders = pd.DataFrame(
        [["o1", "c1"], ["o2", "c2"]], columns=["order_id", "customer_id"]
    )
    customers = pd.DataFrame(
        [["c1", "SP"], ["c2", "RJ"]], columns=["customer_id", "customer_state"]
    )
    sellers = pd.DataFrame(
        [["s1", "SP"]], columns=["seller_id", "seller_state"]
    )
    order_items = _items_frame(
        [["o1", 1, "p1", "s1", "2018-01-01", 1.0, 1.0]]
    )
    payments = pd.DataFrame(
        [["o1", 1, "credit_card", 1, 10.0]],
        columns=[
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ],
    )

    result = party_features(orders, order_items, customers, sellers, payments).set_index(
        "order_id"
    )

    assert pd.isna(result.loc["o2", "payment_type"])
    assert pd.isna(result.loc["o2", "installments"])
    assert pd.isna(result.loc["o2", "seller_state"])
    assert result.loc["o2", "customer_state"] == "RJ"


def _time_orders_frame():
    df = pd.DataFrame(
        [
            ["o1", "2018-03-05 14:30:00", "2018-03-28 00:00:00"],
            ["o2", "2018-04-01 09:00:00", "2018-04-11 00:00:00"],
        ],
        columns=["order_id", "order_purchase_timestamp", "order_estimated_delivery_date"],
    )
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["order_estimated_delivery_date"] = pd.to_datetime(
        df["order_estimated_delivery_date"]
    )
    return df


def _time_items_frame():
    df = pd.DataFrame(
        [
            ["o1", "2018-03-08 10:00:00"],
            ["o1", "2018-03-09 10:00:00"],
        ],
        columns=["order_id", "shipping_limit_date"],
    )
    df["shipping_limit_date"] = pd.to_datetime(df["shipping_limit_date"])
    return df


def test_time_features_known_values():
    result = time_features(_time_orders_frame(), _time_items_frame()).set_index("order_id")

    assert result.loc["o1", "est_days"] == pytest.approx(22.3958333, abs=1e-4)
    assert result.loc["o1", "purchase_month"] == 3
    assert result.loc["o1", "purchase_weekday"] == 0  # Monday
    assert result.loc["o1", "purchase_hour"] == 14
    # latest shipping_limit_date among the items (2018-03-09 10:00)
    assert result.loc["o1", "ship_limit_days"] == pytest.approx(3.8125, abs=1e-4)

    assert result.loc["o2", "purchase_month"] == 4
    assert result.loc["o2", "purchase_weekday"] == 6  # Sunday
    assert result.loc["o2", "purchase_hour"] == 9


def test_time_features_order_without_items():
    result = time_features(_time_orders_frame(), _time_items_frame()).set_index("order_id")

    # no items -> empty ship_limit_days but est_days is still there
    assert pd.isna(result.loc["o2", "ship_limit_days"])
    assert result.loc["o2", "est_days"] == pytest.approx(9.625, abs=1e-4)


def test_time_features_columns_and_input_unchanged():
    orders = _time_orders_frame()
    order_items = _time_items_frame()
    orders_before = orders.copy(deep=True)
    items_before = order_items.copy(deep=True)

    result = time_features(orders, order_items)

    assert list(result.columns) == TIME_FEATURE_COLUMNS
    pd.testing.assert_frame_equal(orders, orders_before)
    pd.testing.assert_frame_equal(order_items, items_before)


def test_every_stage1_feature_is_produced():
    produced = set(
        ITEM_FEATURE_COLUMNS
        + PRODUCT_FEATURE_COLUMNS
        + PARTY_FEATURE_COLUMNS
        + TIME_FEATURE_COLUMNS
        + DISTANCE_FEATURE_COLUMNS
    )
    missing = [name for name in STAGE1_FEATURES if name not in produced]
    assert missing == []


def _stage2_orders_frame():
    df = pd.DataFrame(
        [
            ["o1", "2018-01-01 10:00:00", "2018-01-03 09:00:00", "2018-01-01 11:30:00"],
            ["o2", "2018-01-01 10:00:00", None, None],
        ],
        columns=[
            "order_id",
            "order_purchase_timestamp",
            "order_delivered_carrier_date",
            "order_approved_at",
        ],
    )
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["order_delivered_carrier_date"] = pd.to_datetime(
        df["order_delivered_carrier_date"]
    )
    df["order_approved_at"] = pd.to_datetime(df["order_approved_at"])
    return df


def _stage2_signs_frame():
    df = pd.DataFrame(
        [
            ["pos", "2018-01-01 10:00:00", "2018-01-02 10:00:00", "2018-01-01 12:00:00"],
            ["zero", "2018-01-01 10:00:00", "2018-01-01 10:00:00", "2018-01-01 10:00:00"],
            ["neg", "2018-01-01 10:00:00", "2018-01-01 09:00:00", "2018-01-01 08:00:00"],
        ],
        columns=[
            "order_id",
            "order_purchase_timestamp",
            "order_delivered_carrier_date",
            "order_approved_at",
        ],
    )
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["order_delivered_carrier_date"] = pd.to_datetime(
        df["order_delivered_carrier_date"]
    )
    df["order_approved_at"] = pd.to_datetime(df["order_approved_at"])
    return df


def test_stage2_features_known_values():
    result = stage2_features(_stage2_orders_frame()).set_index("order_id")

    assert list(result.columns) == ["carrier_days", "approve_hours"]
    # 2018-01-01 10:00 -> 2018-01-03 09:00 = 47 hours = 1.958333 days
    assert result.loc["o1", "carrier_days"] == pytest.approx(47 / 24, abs=1e-6)
    assert result.loc["o1", "approve_hours"] == pytest.approx(1.5, abs=1e-6)


def test_stage2_features_missing_dates_are_empty():
    result = stage2_features(_stage2_orders_frame()).set_index("order_id")

    assert pd.isna(result.loc["o2", "carrier_days"])
    assert pd.isna(result.loc["o2", "approve_hours"])


def test_stage2_features_negative_becomes_empty():
    result = stage2_features(_stage2_signs_frame()).set_index("order_id")

    # positive values are kept
    assert result.loc["pos", "carrier_days"] == pytest.approx(1.0, abs=1e-6)
    assert result.loc["pos", "approve_hours"] == pytest.approx(2.0, abs=1e-6)
    # an exact zero is kept
    assert result.loc["zero", "carrier_days"] == 0.0
    assert result.loc["zero", "approve_hours"] == 0.0
    # negative (impossible) values become empty
    assert pd.isna(result.loc["neg", "carrier_days"])
    assert pd.isna(result.loc["neg", "approve_hours"])
