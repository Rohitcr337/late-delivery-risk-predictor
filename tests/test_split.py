import pandas as pd
import pytest

from src.split import time_split


def _table(rows):
    """rows: list of (order_id, purchase_timestamp)"""
    return pd.DataFrame(
        rows, columns=["order_id", "order_purchase_timestamp"]
    ).assign(
        order_purchase_timestamp=lambda d: pd.to_datetime(
            d["order_purchase_timestamp"], format="mixed"
        )
    )


def _big_table(n=1000, freq="h"):
    ts = pd.date_range("2018-01-01", periods=n, freq=freq)
    return pd.DataFrame(
        {
            "order_id": [f"o{i:05d}" for i in range(n)],
            "order_purchase_timestamp": ts,
        }
    )


def test_parts_disjoint_and_complete():
    df = _big_table(400)
    train, valid, test = time_split(df)
    ids = pd.concat([train["order_id"], valid["order_id"], test["order_id"]])
    assert ids.is_unique
    assert set(ids) == set(df["order_id"])
    assert len(train) + len(valid) + len(test) == len(df)


def test_strictly_increasing_boundaries():
    df = _big_table(400)
    train, valid, test = time_split(df)
    assert train["order_purchase_timestamp"].max() < valid[
        "order_purchase_timestamp"
    ].min()
    assert valid["order_purchase_timestamp"].max() < test[
        "order_purchase_timestamp"
    ].min()


def test_equal_timestamps_never_split():
    rows = []
    # 20 rows sharing one timestamp at the start
    for i in range(20):
        rows.append((f"o{i:03d}", "2018-01-01 00:00:00"))
    # 80 rows with distinct February timestamps
    for i in range(20, 100):
        rows.append((f"o{i:03d}", f"2018-02-{(i % 28) + 1:02d} {(i % 24):02d}:00:00"))
    # 20 rows sharing one timestamp in the middle (across a boundary)
    for i in range(100, 120):
        rows.append((f"o{i:03d}", "2018-03-01 12:00:00"))
    # 20 rows with distinct later timestamps
    for i in range(120, 140):
        rows.append((f"o{i:03d}", f"2018-04-{i - 119:02d} 00:00:00"))
    df = _table(rows)
    train, valid, test = time_split(df)

    # sanity: the shared middle block is not alone in its part and parts are non-empty
    assert len(train) > 0 and len(valid) > 0 and len(test) > 0

    # every timestamp group lies entirely in one part
    all_ts = pd.concat([train["order_purchase_timestamp"], valid["order_purchase_timestamp"], test["order_purchase_timestamp"]])
    for ts in all_ts.unique():
        mask_train = (train["order_purchase_timestamp"] == ts).sum()
        mask_valid = (valid["order_purchase_timestamp"] == ts).sum()
        mask_test = (test["order_purchase_timestamp"] == ts).sum()
        present = [mask_train > 0, mask_valid > 0, mask_test > 0]
        assert sum(present) == 1, f"timestamp {ts} split across parts"


def test_sizes_close_to_fractions():
    df = _big_table(1000)
    train, valid, test = time_split(df)
    assert len(test) == pytest.approx(250, abs=30)
    assert len(valid) == pytest.approx(150, abs=30)
    assert len(train) == pytest.approx(600, abs=60)


def test_input_not_modified_and_deterministic():
    df = _big_table(300)
    before = df.copy(deep=True)
    t1 = time_split(df)
    pd.testing.assert_frame_equal(df, before)
    t2 = time_split(df)
    for a, b in zip(t1, t2):
        pd.testing.assert_frame_equal(a, b)


def test_sorted_by_timestamp_then_id():
    df = _table(
        [
            ("b", "2018-01-02"),
            ("a", "2018-01-01"),
            ("c", "2018-01-02"),
        ]
    )
    train, valid, test = time_split(df)
    combined = pd.concat([train, valid, test])
    expected = df.sort_values(["order_purchase_timestamp", "order_id"])["order_id"]
    assert list(combined["order_id"]) == list(expected)
