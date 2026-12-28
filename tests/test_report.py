"""Tests for src.report on small hand-made frames (no real data or models)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import STAGE2_FEATURES
from src.report import (
    drift_status_counts,
    monthly_actuals,
    monthly_predictions,
    month_rows,
    render_report,
    month_lift_rows,
    top_drift_features,
)


def _drift():
    rows = []
    # 2018-04: monitored month, mixed statuses
    specs = [
        ("est_days", 0.50, "shifted"),
        ("total_freight", 0.30, "shifted"),
        ("approve_hours", 0.15, "watch"),
        ("category", 0.05, "stable"),
        ("dist_km", 0.02, "stable"),
    ]
    for feat, psi, status in specs:
        rows.append({"month": "2018-04", "feature": feat, "psi": psi, "status": status, "rows": 100})
    # 2018-05: test month, never scored
    for feat, psi, status in [("est_days", 0.01, "stable"), ("category", 0.60, "shifted")]:
        rows.append({"month": "2018-05", "feature": feat, "psi": psi, "status": status, "rows": 90})
    return pd.DataFrame(rows)


def _actuals():
    return pd.DataFrame(
        {
            "month": ["2018-04", "2018-05"],
            "orders": [100, 90],
            "late_rate": [0.05, 0.04],
        }
    )


def _predictions():
    # validation months only: 2018-04 has predictions, 2018-05 (test) does not
    return {"2018-04": 0.083}


def test_drift_status_counts_and_top_features():
    drift = _drift()
    counts = drift_status_counts(drift)
    assert counts["2018-04"] == {"stable": 2, "watch": 1, "shifted": 2}
    assert counts["2018-05"] == {"stable": 1, "watch": 0, "shifted": 1}
    tops = top_drift_features(drift, n=3)
    assert tops["2018-04"] == ["est_days (0.50)", "total_freight (0.30)", "approve_hours (0.15)"]


def test_month_rows_marks_test_months_not_scored():
    rows = month_rows(_drift(), _actuals(), _predictions())
    assert [r["month"] for r in rows] == ["2018-04", "2018-05"]
    apr, may = rows
    assert apr["orders"] == 100
    assert apr["pred"] == pytest.approx(0.083)
    assert may["pred"] is None  # test month never gets a probability
    assert apr["top"].startswith("est_days (0.50)")


def test_render_report_contains_rows_notes_and_no_timestamps():
    rows = month_rows(_drift(), _actuals(), _predictions())
    lift = month_lift_rows(
        {
            "monthly": {
                "lgbm_stage1": {"months": {"2018-05": {"pr_auc": 0.12, "base_rate": 0.04, "lift": 3.0}}},
                "lgbm_stage2": {"months": {"2018-05": {"pr_auc": 0.20, "base_rate": 0.04, "lift": 5.0}}},
            }
        }
    )
    text = render_report(rows, lift, {"2": {"medium_cutoff": 0.075, "high_cutoff": 0.15}})
    assert "# Feature drift report" in text
    assert "| 2018-04 | 100 | 5.0% | 8.3% | 2 | 1 | 2 |" in text
    assert "| 2018-05 | 90 | 4.0% | not scored here | 1 | 0 | 1 |" in text
    assert "one-time test evaluation" in text
    assert "3.00x" in text and "5.00x" in text
    # required notes
    for note in (
        "purchase_month",
        "not proof of worse model performance",
        "expected to run high",
        "in-sample for the calibrator",
    ):
        assert note in text
    assert "## What to do" in text
    # deterministic: identical inputs render identical output
    assert render_report(rows, lift, {"2": {"medium_cutoff": 0.075, "high_cutoff": 0.15}}) == text
    # no timestamp-like content
    import re
    assert not re.search(r"20\d\d-\d\d-\d\d[T ]\d\d:", text)


def test_monthly_actuals_counts_and_late_rate():
    df = pd.DataFrame(
        {
            "order_purchase_timestamp": pd.to_datetime(
                ["2018-04-01", "2018-04-15", "2018-05-02", "2018-05-20"]
            ),
            "late": [0, 1, 0, 0],
        }
    )
    out = monthly_actuals(df)
    assert list(out["month"]) == ["2018-04", "2018-05"]
    assert out.loc[0, "orders"] == 2
    assert out.loc[0, "late_rate"] == pytest.approx(0.5)
    assert out.loc[1, "orders"] == 2
    assert out.loc[1, "late_rate"] == pytest.approx(0.0)


def test_monthly_predictions_uses_only_given_rows():
    n = 4
    valid = pd.DataFrame(
        {f: [np.nan] * n for f in STAGE2_FEATURES}
        | {
            "order_id": [f"o{i}" for i in range(n)],
            "order_purchase_timestamp": pd.to_datetime(
                ["2018-04-01", "2018-04-10", "2018-04-20", "2018-05-05"]
            ),
            "late": [0, 1, 0, 0],
        }
    )

    class _StubCalibrated:
        def predict_proba(self, X):
            assert len(X) == n
            return np.tile([0.7, 0.3], (n, 1))

    preds = monthly_predictions(valid, _StubCalibrated())
    assert preds == {"2018-04": pytest.approx(0.3), "2018-05": pytest.approx(0.3)}


def test_missing_drift_file_names_file_and_command(tmp_path: Path):
    from src.report import build_report

    missing = tmp_path / "feature_drift.csv"
    with pytest.raises(FileNotFoundError) as exc:
        build_report(
            drift_path=missing,
            results_path=tmp_path / "r.json",
            features_path=tmp_path / "f.csv",
            thresholds_path=tmp_path / "t.json",
        )
    message = str(exc.value)
    assert str(missing) in message
    assert "python -m src.monitor" in message
