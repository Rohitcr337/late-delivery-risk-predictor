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
