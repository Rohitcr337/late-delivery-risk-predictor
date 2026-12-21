import json

import numpy as np
import pandas as pd
import pytest

from src.config import CATEGORICAL_FEATURES, STAGE2_FEATURES
from src.evaluate import lift, monthly_metrics, run_evaluation


def test_monthly_metrics_skips_and_scores():
    # three months: one scored, one too small, one single-class
    rows = (
        [(f"a{i}", "2018-01-05", i % 2) for i in range(10)]
        + [(f"b{i}", "2018-02-05", i % 2) for i in range(3)]
        + [(f"c{i}", "2018-03-05", 0) for i in range(8)]
    )
    test = pd.DataFrame(
        rows, columns=["order_id", "order_purchase_timestamp", "late"]
    )
    test["order_purchase_timestamp"] = pd.to_datetime(test["order_purchase_timestamp"])
    scores = np.linspace(0.9, 0.1, len(test))

    months, skipped = monthly_metrics(test, scores, min_rows=5)

    assert set(months) == {"2018-01"}
    assert months["2018-01"]["base_rate"] == pytest.approx(0.5)
    assert "lift" in months["2018-01"]
    reasons = {s["month"]: s["reason"] for s in skipped}
    assert "2018-02" in reasons and "rows" in reasons["2018-02"]
    assert "2018-03" in reasons and "single class" in reasons["2018-03"]


def test_lift_is_pr_auc_over_base_rate():
    metrics = {"pr_auc": 0.2, "base_rate": 0.1}
    assert lift(metrics) == pytest.approx(2.0)


def _small_table(n=240):
    """Hand-made feature table: hourly purchases, every 7th order late."""
    ts = pd.date_range("2018-01-01", periods=n, freq="h")
    data = {
        "order_id": [f"o{i:04d}" for i in range(n)],
        "order_purchase_timestamp": ts,
        "late": [1 if i % 7 == 0 else 0 for i in range(n)],
    }
    rng = np.random.default_rng(0)
    for f in STAGE2_FEATURES:
        if f in CATEGORICAL_FEATURES:
            data[f] = [f"cat_{i % 3}" for i in range(n)]
        else:
            col = rng.uniform(0, 100, n)
            col[::11] = np.nan  # exercise the imputers
            data[f] = col
    return pd.DataFrame(data)


def test_run_evaluation_json_keys(tmp_path):
    out = tmp_path / "results.json"
    results = run_evaluation(_small_table(), results_path=out)

    assert set(results) == {"parts", "models", "monthly", "ablations"}
    for part in ("train", "valid", "test"):
        assert set(results["parts"][part]) == {
            "rows",
            "first_purchase",
            "last_purchase",
            "late_rate",
        }
    assert set(results["models"]) == {
        "logreg_stage1",
        "lgbm_stage1",
        "logreg_stage2",
        "lgbm_stage2",
    }
    expected_metric_keys = {
        "base_rate",
        "pr_auc",
        "roc_auc",
        "recall_at_30pct_precision",
        "recall_at_50pct_precision",
        "precision_top_5pct",
        "lift",
    }
    for model in results["models"].values():
        assert set(model) == {"valid", "test"}
        assert set(model["valid"]) == expected_metric_keys
        assert set(model["test"]) == expected_metric_keys
    assert set(results["monthly"]) == {"lgbm_stage1", "lgbm_stage2"}
    for entry in results["monthly"].values():
        assert set(entry) == {"months", "skipped"}
    assert set(results["ablations"]) == {"est_days_only", "geography_only"}
    for ablation in results["ablations"].values():
        assert set(ablation) == expected_metric_keys

    # the file on disk matches what was returned
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    assert on_disk["parts"] == results["parts"]


def test_run_evaluation_refuses_to_overwrite(tmp_path):
    out = tmp_path / "results.json"
    table = _small_table(120)
    run_evaluation(table, results_path=out)
    before = out.read_text(encoding="utf-8")

    with pytest.raises(FileExistsError):
        run_evaluation(table, results_path=out)
    assert out.read_text(encoding="utf-8") == before

    # --force path overwrites
    results = run_evaluation(table, results_path=out, force=True)
    assert results["parts"]["test"]["rows"] > 0
