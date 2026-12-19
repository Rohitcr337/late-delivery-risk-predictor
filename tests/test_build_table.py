import pandas as pd

from src.build_table import build_feature_table, load_table, save_table
from src.config import STAGE2_FEATURES
from src.features import build_label

CITY_CENTROIDS = {"citya|SP": [-10.0, -50.0], "cityd|SP": [-11.0, -51.0]}
STATE_CENTROIDS = {"SP": [-10.5, -50.5]}


def _orders_frame():
    df = pd.DataFrame(
        [
            # o1 delivered on the estimated date -> not late
            [
                "o1", "c1", "delivered",
                "2018-01-01 10:00:00", "2018-01-01 12:00:00",
                "2018-01-03 09:00:00", "2018-01-09 12:00:00", "2018-01-10 00:00:00",
            ],
            # o2 delivered after the estimate -> late
            [
                "o2", "c2", "delivered",
                "2018-01-01 10:00:00", "2018-01-01 11:00:00",
                "2018-01-03 09:00:00", "2018-01-12 12:00:00", "2018-01-10 00:00:00",
            ],
            # o3 not delivered -> not labelled
            ["o3", "c3", "shipped", "2018-01-01 10:00:00", None, None, None, "2018-01-10 00:00:00"],
            # o4 delivered but has no items -> dropped
            [
                "o4", "c4", "delivered",
                "2018-01-01 10:00:00", "2018-01-01 11:00:00",
                "2018-01-03 09:00:00", "2018-01-09 12:00:00", "2018-01-10 00:00:00",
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
        df[col] = pd.to_datetime(df[col])
    return df


def _order_items_frame():
    df = pd.DataFrame(
        [
            ["o1", 1, "p1", "s1", "2018-01-04 00:00:00", 10.0, 1.0],
            ["o2", 1, "p1", "s1", "2018-01-04 00:00:00", 20.0, 2.0],
        ],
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
    df["shipping_limit_date"] = pd.to_datetime(df["shipping_limit_date"])
    return df


def _products_frame():
    return pd.DataFrame(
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


def _translation_frame():
    return pd.DataFrame(
        [["cat_a", "category a english"]],
        columns=["product_category_name", "product_category_name_english"],
    )


def _customers_frame():
    return pd.DataFrame(
        [
            ["c1", "citya", "SP"],
            ["c2", "citya", "SP"],
            ["c3", "citya", "SP"],
            ["c4", "citya", "SP"],
        ],
        columns=["customer_id", "customer_city", "customer_state"],
    )


def _sellers_frame():
    return pd.DataFrame(
        [["s1", "cityd", "SP"]], columns=["seller_id", "seller_city", "seller_state"]
    )


def _payments_frame():
    return pd.DataFrame(
        [
            ["o1", 1, "credit_card", 1, 15.0],
            ["o2", 1, "boleto", 2, 22.0],
        ],
        columns=[
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ],
    )


def _tables():
    return {
        "orders": _orders_frame(),
        "order_items": _order_items_frame(),
        "products": _products_frame(),
        "category_translation": _translation_frame(),
        "customers": _customers_frame(),
        "sellers": _sellers_frame(),
        "order_payments": _payments_frame(),
    }


def test_feature_table_has_exact_columns():
    table, _ = build_feature_table(_tables(), CITY_CENTROIDS, STATE_CENTROIDS)
    assert list(table.columns) == ["order_id", "order_purchase_timestamp", "late"] + STAGE2_FEATURES


def test_feature_table_one_row_per_order():
    table, _ = build_feature_table(_tables(), CITY_CENTROIDS, STATE_CENTROIDS)
    assert table["order_id"].is_unique
    assert set(table["order_id"]) == {"o1", "o2"}


def test_feature_table_excludes_undelivered_orders():
    table, _ = build_feature_table(_tables(), CITY_CENTROIDS, STATE_CENTROIDS)
    assert "o3" not in set(table["order_id"])


def test_feature_table_drops_orders_without_items():
    table, n_dropped = build_feature_table(_tables(), CITY_CENTROIDS, STATE_CENTROIDS)
    assert "o4" not in set(table["order_id"])
    assert n_dropped == 1


def test_feature_table_late_matches_build_label():
    tables = _tables()
    table, _ = build_feature_table(tables, CITY_CENTROIDS, STATE_CENTROIDS)
    labels = build_label(tables["orders"]).set_index("order_id")["late"]
    late = table.set_index("order_id")["late"]
    for order_id in late.index:
        assert late.loc[order_id] == labels.loc[order_id]


def test_save_and_load_round_trip(tmp_path):
    table, _ = build_feature_table(_tables(), CITY_CENTROIDS, STATE_CENTROIDS)
    path = tmp_path / "features.csv"

    save_table(table, path)
    loaded = load_table(path)

    assert list(loaded.columns) == list(table.columns)
    assert pd.api.types.is_datetime64_any_dtype(loaded["order_purchase_timestamp"])
    assert len(loaded) == len(table)
