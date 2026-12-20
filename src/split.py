"""Time-based train/validation/test split."""

import pandas as pd

from src.config import TEST_FRACTION, VALID_FRACTION_OF_TRAIN

_SORT_COLUMNS = ["order_purchase_timestamp", "order_id"]


def _snap_boundary(sorted_df, idx, hi):
    """Move a split boundary later so no equal-timestamp group is split.

    ``idx`` is the candidate first row of the later part and ``hi`` the first
    row of the part after it. While the boundary sits inside a group of equal
    timestamps, the whole group goes to the earlier part, so ``idx`` moves
    forward past the group.
    """
    ts = sorted_df["order_purchase_timestamp"]
    n = len(sorted_df)
    while idx < hi and idx < n and ts.iloc[idx - 1] == ts.iloc[idx]:
        idx += 1
    return idx


def time_split(table):
    """Split the feature table by purchase time into (train, valid, test).

    Rows are sorted by order_purchase_timestamp then order_id. The newest
    TEST_FRACTION of rows becomes the test set; inside the older part the
    newest VALID_FRACTION_OF_TRAIN rows become validation. Rows sharing a
    purchase timestamp are never split across parts: a boundary inside a
    group of equal timestamps moves later so the whole group stays in the
    earlier part, making the fractions approximate. Returns three new
    DataFrames with the index reset; the input is not modified.
    """
    sorted_df = table.sort_values(_SORT_COLUMNS).reset_index(drop=True)
    n = len(sorted_df)

    test_count = int(round(n * TEST_FRACTION))
    valid_count = int(round((n - test_count) * VALID_FRACTION_OF_TRAIN))

    idx_test = _snap_boundary(sorted_df, n - test_count, n)
    idx_valid = _snap_boundary(sorted_df, idx_test - valid_count, idx_test)

    train = sorted_df.iloc[:idx_valid].reset_index(drop=True)
    valid = sorted_df.iloc[idx_valid:idx_test].reset_index(drop=True)
    test = sorted_df.iloc[idx_test:].reset_index(drop=True)
    return train, valid, test
