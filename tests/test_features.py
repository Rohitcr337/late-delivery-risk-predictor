import pandas as pd

from src.features import build_label

COLUMNS = [
    "order_id",
    "order_status",
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def _frame(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def test_build_label_cases():
    df = _frame(
        [
            # delivered 2h after estimate -> late
            ["o1", "delivered", "2018-01-01", "2018-01-10 14:00:00", "2018-01-10 12:00:00"],
            # delivered before estimate -> not late
            ["o2", "delivered", "2018-01-01", "2018-01-09 10:00:00", "2018-01-10 12:00:00"],
            # delivered exactly at estimate -> not late
            ["o3", "delivered", "2018-01-01", "2018-01-10 12:00:00", "2018-01-10 12:00:00"],
            # delivered status but no delivered date -> dropped
            ["o4", "delivered", "2018-01-01", None, "2018-01-10 12:00:00"],
            # non-delivered status with a delivered date -> dropped
            ["o5", "shipped", "2018-01-01", "2018-01-12 00:00:00", "2018-01-10 12:00:00"],
        ]
    )
    df["order_delivered_customer_date"] = pd.to_datetime(
        df["order_delivered_customer_date"]
    )
    df["order_estimated_delivery_date"] = pd.to_datetime(df["order_estimated_delivery_date"])

    result = build_label(df)

    assert list(result["order_id"]) == ["o1", "o2", "o3"]
    assert result["late"].tolist() == [1, 0, 0]
    assert result["late"].dtype == "int64"
    # all original columns are kept
    assert list(result.columns) == COLUMNS + ["late"]


def test_build_label_does_not_modify_input():
    df = _frame(
        [
            ["o1", "delivered", "2018-01-01", "2018-01-11", "2018-01-10"],
            ["o2", "canceled", "2018-01-01", None, "2018-01-10"],
        ]
    )
    df["order_delivered_customer_date"] = pd.to_datetime(
        df["order_delivered_customer_date"]
    )
    df["order_estimated_delivery_date"] = pd.to_datetime(df["order_estimated_delivery_date"])
    before = df.copy(deep=True)

    build_label(df)

    pd.testing.assert_frame_equal(df, before)
    assert "late" not in df.columns
