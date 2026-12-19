import pandas as pd

from src.features import build_label, item_features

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
