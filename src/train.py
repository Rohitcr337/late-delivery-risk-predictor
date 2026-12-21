"""Model pipelines, fitting, MLflow logging and the training CLI.

Local MLflow tracking only, never a remote server. The test part of the
time split is never used here: ``load_train_valid`` returns only the train
and validation parts.
"""

import argparse
import json
import tempfile
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.build_table import load_table
from src.config import (
    CATEGORICAL_FEATURES,
    EXPERIMENT_NAME,
    FEATURES_PATH,
    MLFLOW_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    STAGE1_FEATURES,
    STAGE2_FEATURES,
)
from src.metrics import evaluate
from src.split import time_split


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


# --- feature lists and data loading ---------------------------------------


def features_for_stage(stage):
    """Return the feature list for a stage: 1 -> Stage 1, 2 -> Stage 2."""
    if stage == 1:
        return STAGE1_FEATURES
    if stage == 2:
        return STAGE2_FEATURES
    raise ValueError(f"unknown stage: {stage!r}")


def load_train_valid(path=FEATURES_PATH):
    """Load the feature table and return ``(train, valid)`` only.

    The newest test part from ``time_split`` is discarded here and is never
    used for fitting, scoring, early stopping or printing.
    """
    table = load_table(path)
    train, valid, _test = time_split(table)
    return train, valid


def _split_columns(features):
    """Split a feature list into (numeric, categorical), keeping order."""
    categorical = [f for f in features if f in CATEGORICAL_FEATURES]
    numeric = [f for f in features if f not in CATEGORICAL_FEATURES]
    return numeric, categorical


# --- pipelines -------------------------------------------------------------


def build_logreg_pipeline(features):
    """Logistic-regression pipeline (Stage 1 or 2).

    Numeric columns get median imputation with missing-value indicators and
    standard scaling; categorical columns get a constant "missing" fill and
    one-hot encoding that ignores unseen categories at prediction time.
    """
    numeric, categorical = _split_columns(features)

    numeric_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical_steps = Pipeline(
        [
            ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric_steps, numeric),
            ("categorical", categorical_steps, categorical),
        ]
    )
    model = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


class _CategoryCaster(BaseEstimator, TransformerMixin):
    """Cast categorical columns to pandas ``category`` with training levels.

    Remembers the categories seen during ``fit`` and, at ``transform`` time,
    blanks any value that was not seen (so LightGBM treats it as missing).
    """

    def __init__(self, features, categorical_features):
        self.features = features
        self.categorical_features = categorical_features

    def fit(self, X, y=None):
        self.categories_ = {
            col: pd.Index(pd.unique(X[col].dropna()))
            for col in self.categorical_features
        }
        return self

    def transform(self, X):
        out = X[self.features].copy()
        for col, categories in self.categories_.items():
            known = out[col].isin(categories)
            out[col] = pd.Categorical(out[col].where(known), categories=categories)
        return out


def build_lgbm_pipeline(features):
    """LightGBM pipeline (Stage 1 or 2).

    A small preprocessing step casts each categorical column to the pandas
    ``category`` dtype using exactly the categories seen in training (an
    unseen category becomes missing); LightGBM then handles them natively.
    Settings are fixed: no early stopping and no tuning.
    """
    _, categorical = _split_columns(features)
    prep = _CategoryCaster(features, categorical)
    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    return Pipeline([("prep", prep), ("model", model)])


# --- fitting and the CLI ---------------------------------------------------


def fit_and_evaluate(model, train, valid, features):
    """Fit on train, score valid, return ``(fitted model, metrics dict)``."""
    model.fit(train[features], train["late"])
    scores = model.predict_proba(valid[features])[:, 1]
    return model, evaluate(valid["late"], scores)


_LOGREG_SETTINGS = {
    "class_weight": "balanced",
    "max_iter": 1000,
    "random_state": RANDOM_STATE,
}

_LGBM_SETTINGS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}


def _run_params(model_name, stage, features, n_train, n_valid):
    settings = _LOGREG_SETTINGS if model_name == "logreg" else _LGBM_SETTINGS
    return {
        "model": model_name,
        "stage": stage,
        "n_features": len(features),
        "n_train": n_train,
        "n_valid": n_valid,
        **settings,
    }


def _build_pipeline(model_name, features):
    if model_name == "logreg":
        return build_logreg_pipeline(features)
    if model_name == "lgbm":
        return build_lgbm_pipeline(features)
    raise ValueError(f"unknown model: {model_name!r}")


def train_model(model_name, stage, path=FEATURES_PATH, tracking_dir=MLFLOW_DIR):
    """Train one model/stage on train+valid and log a run. Returns
    ``(run_name, run_id, metrics)``."""
    features = features_for_stage(stage)
    train, valid = load_train_valid(path)
    model = _build_pipeline(model_name, features)
    model, metrics = fit_and_evaluate(model, train, valid, features)

    run_name = f"{model_name}_stage{stage}"
    params = _run_params(model_name, stage, features, len(train), len(valid))
    logged = {f"valid_{key}": value for key, value in metrics.items()}
    run_id = log_run(run_name, params, logged, features, tracking_dir=tracking_dir)
    return run_name, run_id, metrics


# --- saved pipelines --------------------------------------------------------

MODELS_DIR = PROJECT_ROOT / "models"


def _model_path(stage, models_dir):
    return Path(models_dir) / f"stage{stage}_lgbm.joblib"


def save_models(table=None, models_dir=MODELS_DIR):
    """Fit the two LightGBM pipelines on the train part only and save them.

    Writes ``stage1_lgbm.joblib`` and ``stage2_lgbm.joblib`` into
    ``models_dir`` and returns ``{stage: path}``.
    """
    if table is None:
        table = load_table(FEATURES_PATH)
    train, _valid, _test = time_split(table)

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for stage in (1, 2):
        features = features_for_stage(stage)
        model = build_lgbm_pipeline(features)
        model.fit(train[features], train["late"])
        path = _model_path(stage, models_dir)
        joblib.dump(model, path)
        paths[stage] = path
    return paths


def load_model(stage, models_dir=MODELS_DIR):
    """Load a saved LightGBM pipeline for stage 1 or 2."""
    if stage not in (1, 2):
        raise ValueError(f"unknown stage: {stage!r}")
    return joblib.load(_model_path(stage, models_dir))


def main(argv=None):
    """CLI entry point: python -m src.train --model logreg --stage {1,2}."""
    parser = argparse.ArgumentParser(description="Train a late-delivery model.")
    parser.add_argument("--model", choices=["logreg", "lgbm"], required=True)
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True)
    args = parser.parse_args(argv)

    print("settings: fixed, no hyperparameter tuning; validation part only")
    run_name, run_id, metrics = train_model(args.model, args.stage)
    print(f"run: {run_name}")
    print(f"run id: {run_id}")
    print(f"n_features: {len(features_for_stage(args.stage))}")
    for key, value in metrics.items():
        print(f"valid_{key}: {value:.4f}")
    print(f"valid_lift (pr_auc / base_rate): {metrics['pr_auc'] / metrics['base_rate']:.4f}")


if __name__ == "__main__":
    main()
