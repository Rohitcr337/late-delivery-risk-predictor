import json

import pytest
from mlflow import MlflowClient

from src.config import EXPERIMENT_NAME
from src.train import _artifact_location, _tracking_uri, log_run


def _client(tracking_dir):
    return MlflowClient(tracking_uri=_tracking_uri(tracking_dir))


def test_log_run_records_params_metrics_and_features(tmp_path):
    run_id = log_run(
        "test-run",
        params={"n_estimators": 100, "lr": 0.05},
        metrics={"pr_auc": 0.21, "roc_auc": 0.7},
        features=["est_days", "total_price"],
        tracking_dir=tmp_path,
    )
    client = _client(tmp_path)
    run = client.get_run(run_id)

    assert run.info.run_id == run_id
    assert run.data.tags["mlflow.runName"] == "test-run"
    assert run.data.params == {"n_estimators": "100", "lr": "0.05"}
    assert run.data.metrics["pr_auc"] == pytest.approx(0.21)
    assert run.data.metrics["roc_auc"] == pytest.approx(0.7)

    artifact_dir = tmp_path / "artifacts_out"
    local = client.download_artifacts(run_id, "features.json", dst_path=str(artifact_dir))
    with open(local, encoding="utf-8") as f:
        assert json.load(f) == ["est_days", "total_price"]


def test_log_run_uses_experiment_name(tmp_path):
    run_id = log_run(
        "exp-check",
        params={},
        metrics={},
        features=[],
        tracking_dir=tmp_path,
    )
    client = _client(tmp_path)
    exp_id = client.get_run(run_id).info.experiment_id
    assert client.get_experiment(exp_id).name == EXPERIMENT_NAME


def test_empty_metrics_are_skipped(tmp_path):
    run_id = log_run(
        "skip-empty",
        params={},
        metrics={"keep": 0.5, "missing": None, "nan": float("nan"), "text": "x"},
        features=[],
        tracking_dir=tmp_path,
    )
    run = _client(tmp_path).get_run(run_id)
    assert run.data.metrics == {"keep": 0.5}


def test_two_calls_create_two_runs(tmp_path):
    r1 = log_run("r1", {}, {"m": 1.0}, ["a"], tracking_dir=tmp_path)
    r2 = log_run("r2", {}, {"m": 2.0}, ["a"], tracking_dir=tmp_path)
    assert r1 != r2
    client = _client(tmp_path)
    exp_id = client.get_run(r1).info.experiment_id
    runs = client.search_runs([exp_id])
    assert len(runs) == 2
