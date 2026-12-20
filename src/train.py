"""MLflow logging helpers (local tracking only, never a remote server)."""

import json
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from src.config import EXPERIMENT_NAME, MLFLOW_DIR


def _tracking_uri(tracking_dir):
    """SQLite-backed local tracking URI inside ``tracking_dir``."""
    db_path = Path(tracking_dir) / "mlflow.db"
    return f"sqlite:///{db_path.as_posix()}"


def _artifact_location(tracking_dir):
    return f"file:///{(Path(tracking_dir) / 'artifacts').as_posix()}"


def log_run(name, params, metrics, features, tracking_dir=MLFLOW_DIR):
    """Log one MLflow run and return its run id.

    Uses a local SQLite store inside ``tracking_dir`` (the plain file store
    is deprecated in MLflow 3). Params are logged as strings, metrics as
    floats (empty/NaN values skipped), and ``features`` is saved as a
    ``features.json`` artifact.
    """
    tracking_dir = Path(tracking_dir)
    tracking_dir.mkdir(parents=True, exist_ok=True)
    uri = _tracking_uri(tracking_dir)
    mlflow.set_tracking_uri(uri)

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = client.create_experiment(
            EXPERIMENT_NAME, artifact_location=_artifact_location(tracking_dir)
        )
    else:
        experiment_id = experiment.experiment_id

    clean_metrics = {}
    for key, value in metrics.items():
        if value is None:
            continue
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if v == v:  # skip NaN
            clean_metrics[key] = v

    with mlflow.start_run(experiment_id=experiment_id, run_name=name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        if clean_metrics:
            mlflow.log_metrics(clean_metrics)
        with tempfile.TemporaryDirectory() as tmp:
            features_path = Path(tmp) / "features.json"
            features_path.write_text(json.dumps(list(features)), encoding="utf-8")
            mlflow.log_artifact(str(features_path))
        return run.info.run_id
