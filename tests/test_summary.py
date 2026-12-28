"""Tests for src.summary pure helpers and the summary writer."""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.summary import (
    build_limits_statements,
    build_model_table,
    build_monthly_lift,
    build_summary,
    compute_lift,
    compute_month_aggregates,
    compute_period_stats,
    compute_state_aggregates,
    extract_calibration,
    format_cutoff_pair,
    format_pct,
    holdout_metrics,
    resolve_calibration,
    write_summary,
)
from src.train import log_run


@pytest.fixture(autouse=True)
def _restore_tracking_uri():
    """Keep the MLflow global tracking uri from leaking between tests."""
    original = mlflow.get_tracking_uri()
    yield
    mlflow.set_tracking_uri(original)


def _metric(pr_auc, base_rate, roc_auc, lift=None):
    block = {"pr_auc": pr_auc, "base_rate": base_rate, "roc_auc": roc_auc}
    if lift is not None:
        block["lift"] = lift
    return block


def _results():
    return {
        "parts": {
            "train": {"rows": 10, "first_purchase": "2017-01-01", "last_purchase": "2017-06-01", "late_rate": 0.08},
            "valid": {"rows": 4, "first_purchase": "2017-06-01", "last_purchase": "2017-08-01", "late_rate": 0.10},
            "test": {"rows": 4, "first_purchase": "2017-08-01", "last_purchase": "2017-10-01", "late_rate": 0.05},
        },
        "models": {
            "logreg_stage1": {
                "valid": _metric(0.26, 0.105, 0.748, 2.478),
                "test": _metric(0.088, 0.044, 0.701, 1.99),
            },
            "lgbm_stage1": {
                "valid": _metric(0.308, 0.105, 0.771),
                "test": _metric(0.091, 0.044, 0.714),
            },
            "logreg_stage2": {
                "valid": _metric(0.33, 0.105, 0.776, 3.13),
                "test": _metric(0.17, 0.044, 0.807, 3.85),
            },
            "lgbm_stage2": {
                "valid": _metric(0.40, 0.105, 0.80),
                "test": _metric(0.20, 0.044, 0.82),
            },
        },
        "monthly": {
            "lgbm_stage1": {
                "months": {
                    "2018-05": {"base_rate": 0.04, "pr_auc": 0.12, "lift": 3.0},
                    "2018-06": {"base_rate": 0.05, "pr_auc": 0.10, "lift": 2.0},
                }
            },
            "lgbm_stage2": {
                "months": {
                    "2018-05": {"base_rate": 0.04, "pr_auc": 0.20},
                    "2018-06": {"base_rate": 0.05, "pr_auc": 0.22, "lift": 4.4},
                }
            },
        },
        "ablations": {"est_days_only": {"test": {"pr_auc": 0.05}}},
    }


def _thresholds():
    return {
        "cost_false_alarm": 1.0,
        "cost_missed_late": 5.0,
        "note": "costs are assumptions",
        "stages": {
            "1": {"medium_cutoff": 0.09000000000000001, "high_cutoff": 0.18},
            "2": {"medium_cutoff": 0.075, "high_cutoff": 0.15},
        },
    }


def _features_df():
    rows = []
    for i in range(40):
        rows.append(
            {
                "order_id": f"o{i:03d}",
                "order_purchase_timestamp": pd.Timestamp("2018-01-01") + pd.Timedelta(days=i),
                "late": 1 if i % 4 == 0 else 0,
                "customer_state": ["SP", "RJ", "MG"][i % 3],
                "purchase_month": 1 + (i % 2),
            }
        )
    return pd.DataFrame(rows)


def test_compute_lift_handles_zero_base_rate():
    assert compute_lift(0.2, 0.1) == pytest.approx(2.0)
    assert compute_lift(0.2, 0.0) == 0.0


def test_format_pct_and_cutoff_pair_hide_float_artifacts():
    assert format_pct(0.0442) == "4.4%"
    pair = format_cutoff_pair(0.09000000000000001, 0.30000000000000004)
    assert pair == {"medium_pct": "9.0%", "high_pct": "30.0%"}


def test_build_model_table_order_and_fallbacks():
    rows = build_model_table(_results())
    assert [r["key"] for r in rows] == [
        "logreg_stage1",
        "lgbm_stage1",
        "logreg_stage2",
        "lgbm_stage2",
    ]
    assert rows[0]["stage"] == 1
    assert rows[2]["stage"] == 2
    # explicit lift is used as-is
    assert rows[0]["test"]["lift"] == pytest.approx(1.99)
    # missing lift is computed from pr_auc / base_rate
    assert rows[1]["test"]["lift"] == pytest.approx(0.091 / 0.044)
    assert rows[1]["label"] == "LightGBM (Stage 1)"


def test_build_monthly_lift_rows():
    rows = build_monthly_lift(_results())
    keys = {(r["stage"], r["month"]) for r in rows}
    assert keys == {
        ("Stage 1", "2018-05"),
        ("Stage 1", "2018-06"),
        ("Stage 2", "2018-05"),
        ("Stage 2", "2018-06"),
    }
    stage2_may = next(r for r in rows if r["stage"] == "Stage 2" and r["month"] == "2018-05")
    assert stage2_may["lift"] == pytest.approx(0.20 / 0.04)


def test_state_aggregates_filter_and_sort():
    df = pd.DataFrame(
        {
            "customer_state": ["SP", "SP", "SP", "RJ", "RJ", "MG"],
            "late": [1, 1, 0, 1, 1, 0],
        }
    )
    out = compute_state_aggregates(df, min_orders=2)
    assert [r["state"] for r in out] == ["RJ", "SP"]
    assert out[0]["orders"] == 2
    assert out[0]["late_rate"] == pytest.approx(1.0)
    assert out[1]["orders"] == 3
    assert out[1]["late_rate"] == pytest.approx(2 / 3)
    # the default 200-order threshold excludes every tiny state
    assert compute_state_aggregates(df) == []


def test_month_aggregates_sorted_with_counts():
    df = pd.DataFrame({"purchase_month": [3, 3, 3, 1, 1], "late": [0, 1, 1, 0, 0]})
    out = compute_month_aggregates(df)
    assert [r["month"] for r in out] == [1, 3]
    assert out[0]["orders"] == 2
    assert out[0]["late_rate"] == pytest.approx(0.0)
    assert out[1]["orders"] == 3
    assert out[1]["late_rate"] == pytest.approx(2 / 3)


def test_period_stats_split_sums_and_ranges():
    stats = compute_period_stats(_features_df())
    assert stats["test"]["rows"] == int(round(40 * 0.25))
    total = stats["train"]["rows"] + stats["valid"]["rows"] + stats["test"]["rows"]
    assert total == 40
    assert stats["train"]["first_purchase"] == "2018-01-01"
    assert stats["test"]["first_purchase"] > stats["train"]["first_purchase"]
    assert 0.0 <= stats["test"]["late_rate"] <= 1.0


def test_build_limits_statements_from_values_only():
    model_rows = build_model_table(_results())
    periods = compute_period_stats(_features_df())
    statements = build_limits_statements(model_rows, periods, {"cost_false_alarm": 1.0, "cost_missed_late": 5.0})
    assert len(statements) == 5
    text = " ".join(statements)
    assert "Stage 1 LightGBM adds" in text
    assert format_pct(periods["test"]["late_rate"]) in text
    assert "city-level centroids" in text
    assert "2018-01-01" in text


def _log_calibration_runs(tracking_dir, holdout=False):
    """Log the two calibration runs; ``holdout`` adds *_holdout metrics."""
    extra1 = extra2 = {}
    params_extra1 = params_extra2 = {}
    if holdout:
        extra1 = {
            "brier_before_holdout": 0.139,
            "brier_after_holdout": 0.038,
            "ece_before_holdout": 0.286,
            "ece_after_holdout": 0.042,
        }
        params_extra1 = {"holdout_base_rate": 0.081, "holdout_rows": 4341}
        extra2 = {
            "brier_before_holdout": 0.113,
            "brier_after_holdout": 0.033,
            "ece_before_holdout": 0.243,
            "ece_after_holdout": 0.034,
        }
        params_extra2 = {"holdout_base_rate": 0.080, "holdout_rows": 4341}
    log_run(
        "calibration_stage1",
        {"method": "isotonic", "n_valid": 111, **params_extra1},
        {
            "brier_before": 0.09,
            "brier_after": 0.08,
            "ece_before": 0.03,
            "ece_after": 0.01,
            **extra1,
        },
        ["a", "b"],
        tracking_dir=tracking_dir,
    )
    log_run(
        "calibration_stage2",
        {"method": "sigmoid", "n_valid": 222, **params_extra2},
        {
            "brier_before": 0.11,
            "brier_after": 0.07,
            "ece_before": 0.05,
            "ece_after": 0.02,
            **extra2,
        },
        ["a"],
        tracking_dir=tracking_dir,
    )


def test_extract_calibration_from_temp_mlflow(tmp_path: Path):
    tracking_dir = tmp_path / "mlruns"
    _log_calibration_runs(tracking_dir)
    uri = f"sqlite:///{(tracking_dir / 'mlflow.db').resolve().as_posix()}"
    out = extract_calibration(uri, "late-delivery-risk")
    assert out["1"]["method"] == "isotonic"
    assert out["1"]["n_valid"] == 111
    # plain metrics are kept raw for traceability; holdout must be recomputed
    assert out["1"]["mlflow_metrics"]["brier_before"] == pytest.approx(0.09)
    assert out["1"]["mlflow_metrics"]["ece_after"] == pytest.approx(0.01)
    assert out["1"]["holdout"] is None
    assert out["2"]["method"] == "sigmoid"
    assert out["2"]["n_valid"] == 222


def test_extract_calibration_prefers_holdout_metric_names(tmp_path: Path):
    tracking_dir = tmp_path / "mlruns"
    _log_calibration_runs(tracking_dir, holdout=True)
    uri = f"sqlite:///{(tracking_dir / 'mlflow.db').resolve().as_posix()}"
    out = extract_calibration(uri, "late-delivery-risk")
    hold = out["1"]["holdout"]
    assert hold["brier_before"] == pytest.approx(0.139)
    assert hold["brier_after"] == pytest.approx(0.038)
    assert hold["ece_before"] == pytest.approx(0.286)
    assert hold["ece_after"] == pytest.approx(0.042)
    assert hold["base_rate"] == pytest.approx(0.081)
    assert hold["n_rows"] == 4341
    assert hold["slice_label"] == "later holdout slice of the validation part"
    # the raw MLflow metrics stay separate from the holdout values
    assert out["1"]["mlflow_metrics"]["brier_before"] == pytest.approx(0.09)


def test_extract_calibration_missing_metric_names_it(tmp_path: Path):
    tracking_dir = tmp_path / "mlruns"
    log_run(
        "calibration_stage1",
        {"method": "isotonic", "n_valid": 10},
        {"brier_before": 0.09, "ece_before": 0.03, "ece_after": 0.01},
        ["a"],
        tracking_dir=tracking_dir,
    )
    log_run(
        "calibration_stage2",
        {"method": "sigmoid", "n_valid": 10},
        {"brier_before": 0.11, "brier_after": 0.07, "ece_before": 0.05, "ece_after": 0.02},
        ["a"],
        tracking_dir=tracking_dir,
    )
    uri = f"sqlite:///{(tracking_dir / 'mlflow.db').resolve().as_posix()}"
    with pytest.raises(ValueError, match="brier_after"):
        extract_calibration(uri, "late-delivery-risk")


def test_holdout_metrics_uncalibrated_and_method():
    # 10 rows, sorted; latest 30% = last 3 rows (cut = int(10*0.7) = 7)
    y = np.array([0, 0, 0, 0, 1, 0, 0, 1, 0, 1])
    p = np.array([0.05] * 7 + [0.5, 0.4, 0.6])
    out = holdout_metrics(y, p, "sigmoid")
    # uncalibrated Brier on the last 3 rows, hand-computed
    expected = ((0.5 - 1) ** 2 + (0.4 - 0) ** 2 + (0.6 - 1) ** 2) / 3
    assert out["brier_before"] == pytest.approx(expected)
    assert out["n_rows"] == 3
    assert out["base_rate"] == pytest.approx(2 / 3)
    assert out["slice_label"] == "later holdout slice of the validation part"
    # the chosen method's after-score comes from the same holdout procedure
    assert 0.0 <= out["brier_after"] <= 1.0
    assert 0.0 <= out["ece_after"] <= 1.0
    with pytest.raises(ValueError, match="no holdout score"):
        holdout_metrics(y, p, "not-a-method")


def _stub_validation(monkeypatch):
    """Patch the validation loader and model probabilities with tiny arrays."""
    y = np.array([0, 0, 0, 0, 1, 0, 0, 1, 0, 1], dtype=float)
    valid = pd.DataFrame(
        {
            "order_purchase_timestamp": pd.date_range("2018-01-01", periods=10),
            "late": y.astype(int),
        }
    )
    raw = {1: np.array([0.05] * 7 + [0.5, 0.4, 0.6]),
           2: np.array([0.04] * 7 + [0.45, 0.35, 0.55])}
    cal = {1: np.clip(raw[1] * 0.8, 0, 1), 2: np.clip(raw[2] * 0.8, 0, 1)}
    monkeypatch.setattr("src.summary._load_validation", lambda path: valid)
    monkeypatch.setattr(
        "src.summary._stage_probabilities",
        lambda v, stage, d: (raw[int(stage)], cal[int(stage)]),
    )
    return y, raw, cal


def test_resolve_calibration_recomputes_when_mlflow_lacks_holdout(tmp_path, monkeypatch):
    tracking_dir = tmp_path / "mlruns"
    _log_calibration_runs(tracking_dir)
    uri = f"sqlite:///{(tracking_dir / 'mlflow.db').resolve().as_posix()}"
    cal = extract_calibration(uri, "late-delivery-risk")
    y, raw, cal_prob = _stub_validation(monkeypatch)

    resolved = resolve_calibration(cal, tmp_path / "features.csv", models_dir=tmp_path)
    assert resolved["1"]["source"] == "recomputed on validation data"
    assert resolved["1"]["brier_before"] == pytest.approx(
        ((0.5 - 1) ** 2 + (0.4 - 0) ** 2 + (0.6 - 1) ** 2) / 3
    )
    assert resolved["1"]["n_rows"] == 3
    # in-sample is recomputed on all 10 validation rows and labelled as such
    ins = resolved["1"]["in_sample"]
    assert ins["label"] == "in-sample on all validation"
    assert ins["brier_before"] == pytest.approx(float(np.mean((raw[1] - y) ** 2)))
    assert ins["brier_after"] == pytest.approx(float(np.mean((cal_prob[1] - y) ** 2)))
    assert ins["base_rate"] == pytest.approx(float(y.mean()))


def test_resolve_calibration_uses_mlflow_holdout_when_present(tmp_path, monkeypatch):
    tracking_dir = tmp_path / "mlruns"
    _log_calibration_runs(tracking_dir, holdout=True)
    uri = f"sqlite:///{(tracking_dir / 'mlflow.db').resolve().as_posix()}"
    cal = extract_calibration(uri, "late-delivery-risk")
    _stub_validation(monkeypatch)
    resolved = resolve_calibration(cal, tmp_path / "features.csv", models_dir=tmp_path)
    assert resolved["1"]["source"] == "mlflow"
    assert resolved["1"]["brier_before"] == pytest.approx(0.139)
    assert resolved["1"]["n_rows"] == 4341


def test_build_summary_end_to_end(tmp_path: Path, monkeypatch):
    tracking_dir = tmp_path / "mlruns"
    _log_calibration_runs(tracking_dir, holdout=True)
    _stub_validation(monkeypatch)
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps(_results()), encoding="utf-8")
    thresholds_path = tmp_path / "thresholds.json"
    thresholds_path.write_text(json.dumps(_thresholds()), encoding="utf-8")
    features_path = tmp_path / "features.csv"
    _features_df().to_csv(features_path, index=False)

    summary = build_summary(
        results_path=results_path,
        thresholds_path=thresholds_path,
        features_path=features_path,
        mlflow_dir=tracking_dir,
        experiment_name="late-delivery-risk",
    )
    assert len(summary["models"]) == 4
    assert summary["bands"]["1"]["medium_pct"] == "9.0%"
    assert summary["bands"]["2"]["high_pct"] == "15.0%"
    assert summary["costs"]["cost_missed_late"] == 5.0
    assert summary["calibration"]["1"]["method"] == "isotonic"
    assert summary["calibration"]["1"]["brier_before"] == pytest.approx(0.139)
    assert summary["calibration"]["1"]["in_sample"]["label"] == "in-sample on all validation"
    assert summary["periods"]["test"]["rows"] == 10
    assert summary["descriptive"]["min_state_orders"] == 200
    assert summary["descriptive"]["by_state"] == []
    assert [r["month"] for r in summary["descriptive"]["by_month"]] == [1, 2]
    assert len(summary["limits"]) == 5


def test_build_summary_missing_results_names_file_and_command(tmp_path: Path):
    missing = tmp_path / "no_results.json"
    with pytest.raises(FileNotFoundError) as exc:
        build_summary(
            results_path=missing,
            thresholds_path=tmp_path / "t.json",
            features_path=tmp_path / "f.csv",
            mlflow_dir=tmp_path / "mlruns",
        )
    message = str(exc.value)
    assert str(missing) in message
    assert "python -m src.evaluate" in message


def test_build_summary_missing_features_names_build_table(tmp_path: Path):
    results_path = tmp_path / "r.json"
    results_path.write_text("{}", encoding="utf-8")
    thresholds_path = tmp_path / "t.json"
    thresholds_path.write_text(json.dumps(_thresholds()), encoding="utf-8")
    with pytest.raises(FileNotFoundError) as exc:
        build_summary(
            results_path=results_path,
            thresholds_path=thresholds_path,
            features_path=tmp_path / "missing_features.csv",
            mlflow_dir=tmp_path / "mlruns",
        )
    assert "python -m src.build_table" in str(exc.value)


def test_write_summary_refuses_overwrite_unless_forced(tmp_path: Path):
    out = tmp_path / "summary.json"
    write_summary({"a": 1}, out)
    assert json.loads(out.read_text(encoding="utf-8")) == {"a": 1}
    with pytest.raises(FileExistsError) as exc:
        write_summary({"a": 2}, out)
    assert str(out) in str(exc.value)
    write_summary({"a": 3}, out, force=True)
    assert json.loads(out.read_text(encoding="utf-8")) == {"a": 3}
