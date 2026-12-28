"""Tests for src.monitor PSI drift helpers on small hand-made data."""

import math

import numpy as np
import pandas as pd
import pytest

from src.config import PSI_EPSILON, PSI_SHIFT, PSI_WATCH, STAGE2_FEATURES
from src.monitor import (
    drift_status,
    monthly_drift,
    psi_categorical,
    psi_numeric,
)


def test_identical_samples_give_zero_psi():
    values = [1.0, 2.0, 3.0, 4.0, 5.0] * 4
    assert psi_numeric(values, values) == pytest.approx(0.0, abs=1e-12)
    cats = ["a", "b", "c"] * 4
    assert psi_categorical(cats, cats) == pytest.approx(0.0, abs=1e-12)


def test_shifted_categorical_psi_matches_hand_computation():
    # reference: 9x "a", 1x "b"; current: 10x "b" (all mass moves a -> b)
    reference = ["a"] * 9 + ["b"]
    current = ["b"] * 10
    eps = PSI_EPSILON
    # bins: a, b, other, missing -> floored proportions
    ref_p = np.array([0.9, 0.1, eps, eps])
    cur_p = np.array([eps, 1.0, eps, eps])
    expected = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
    assert psi_categorical(reference, current) == pytest.approx(expected)
    assert psi_categorical(reference, current) > PSI_SHIFT


def test_unseen_category_lands_in_other_bucket():
    reference = ["a", "b"] * 5
    with_c = ["a", "b", "c"] * 4  # "c" is unseen
    without_c = ["a", "b"] * 6
    # replacing half the mass with unseen values must raise PSI vs the stable case
    assert psi_categorical(reference, with_c) > psi_categorical(reference, without_c)
    # an unseen value behaves exactly like any other unseen value
    assert psi_categorical(reference, ["c"] * 6) == pytest.approx(
        psi_categorical(reference, ["zzz"] * 6)
    )


def test_missing_values_get_their_own_bucket():
    reference = [1.0, 2.0, np.nan, 3.0, np.nan]
    current = [1.0, 2.0, np.nan, 3.0, 4.0]
    assert math.isfinite(psi_numeric(reference, current))
    # identical missing pattern contributes nothing extra
    same = [1.0, 2.0, np.nan, 3.0, np.nan]
    assert psi_numeric(reference, same) == pytest.approx(0.0, abs=1e-12)
    cats = ["a", None, "b", None]
    assert math.isfinite(psi_categorical(cats, cats))


def test_empty_current_raises_clear_error():
    with pytest.raises(ValueError, match="current sample is empty"):
        psi_numeric([1, 2, 3], [])
    with pytest.raises(ValueError, match="current sample is empty"):
        psi_categorical(["a", "b"], [])


def test_drift_status_threshold_boundaries():
    assert drift_status(PSI_WATCH - 1e-9) == "stable"
    assert drift_status(PSI_WATCH) == "watch"
    assert drift_status(PSI_SHIFT) == "watch"
    assert drift_status(PSI_SHIFT + 1e-9) == "shifted"
    assert drift_status(1.0) == "shifted"


def _drift_table():
    """Train month (Jan, 6 rows), one full later month (Feb, 4 rows) and a
    small later month (Mar, 2 rows) that must be skipped."""
    rows = []
    base = pd.Timestamp("2018-01-01")
    for i in range(6):
        rows.append(
            {
                "order_id": f"train{i}",
                "order_purchase_timestamp": base + pd.Timedelta(days=i),
                "est_days": 5.0 + i,
                "category": ["a", "b", "a", "b", "a", "b"][i],
            }
        )
    for i in range(6):
        rows.append(
            {
                "order_id": f"feb{i}",
                "order_purchase_timestamp": pd.Timestamp("2018-02-01") + pd.Timedelta(days=i + 1),
                "est_days": 5.0 + i,
                "category": ["a", "b", "a", "b", "a", "b"][i],
            }
        )
    for i in range(2):
        rows.append(
            {
                "order_id": f"mar{i}",
                "order_purchase_timestamp": pd.Timestamp("2018-03-01") + pd.Timedelta(days=i + 1),
                "est_days": 20.0 + i,
                "category": "a",
            }
        )
    return pd.DataFrame(rows)


def test_monthly_drift_skips_small_months_and_lists_them():
    table = _drift_table()
    train = table[table["order_id"].str.startswith("train")]
    out = monthly_drift(table, train, ["est_days", "category"], min_rows=3)
    assert out.attrs["skipped_months"] == ["2018-03"]
    assert set(out["month"]) == {"2018-02"}
    # one row per (month, feature)
    assert len(out) == 2
    assert set(out["feature"]) == {"est_days", "category"}
    # identical distributions drift ~0 -> stable
    assert set(out["status"]) == {"stable"}
    assert (out["rows"] == 6).all()
    assert list(out.columns) == ["month", "feature", "psi", "status", "rows"]


def test_monthly_drift_accepts_a_boolean_mask():
    table = _drift_table()
    mask = table["order_id"].str.startswith("train").to_numpy()
    out = monthly_drift(table, mask, ["est_days"], min_rows=3)
    assert set(out["month"]) == {"2018-02"}
    assert out.attrs["skipped_months"] == ["2018-03"]


def test_monthly_drift_detects_a_real_shift():
    table = _drift_table()
    # make February's est_days wildly different from train
    table.loc[table["order_id"].str.startswith("feb"), "est_days"] = 90.0
    train = table[table["order_id"].str.startswith("train")]
    out = monthly_drift(table, train, ["est_days", "category"], min_rows=3)
    feb = out[out["feature"] == "est_days"].iloc[0]
    assert feb["status"] == "shifted"
    cat = out[out["feature"] == "category"].iloc[0]
    assert cat["status"] == "stable"


def test_monthly_drift_rejects_the_label_and_bad_inputs():
    table = _drift_table()
    train = table[table["order_id"].str.startswith("train")]
    with pytest.raises(ValueError, match="late"):
        monthly_drift(table, train, ["est_days", "late"], min_rows=3)
    with pytest.raises(ValueError, match="missing column"):
        monthly_drift(table, train, ["no_such_feature"], min_rows=3)
    # 'late' is never a model feature
    assert "late" not in STAGE2_FEATURES
