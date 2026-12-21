import json

import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.build_table import load_table, save_table
from src.config import (
    CATEGORICAL_FEATURES,
    EXPERIMENT_NAME,
    STAGE1_FEATURES,
    STAGE2_FEATURES,
)
from src.metrics import evaluate
from src.split import time_split
from src.train import (
    _artifact_location,
    _tracking_uri,
    build_lgbm_pipeline,
    build_logreg_pipeline,
    features_for_stage,
    load_model,
    load_train_valid,
    log_run,
    save_models,
    train_model,
)

FEATURE_TABLE_COLUMNS = ["order_id", "order_purchase_timestamp", "late"] + STAGE2_FEATURES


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


def _sample_table(n=40):
    """A small hand-made feature table with missing values in it."""
    rows = []
    for i in range(n):
        rows.append(
            {
                "order_id": f"o{i:03d}",
                "order_purchase_timestamp": pd.Timestamp("2018-01-01")
                + pd.Timedelta(hours=i),
                "late": i % 2,
                "est_days": 20.0 + (i % 5),
                "n_items": 1 + (i % 3),
                "n_sellers": 1,
                "total_price": 50.0 + i,
                "total_freight": 10.0 + (i % 7),
                "total_weight_g": 500.0 + 10 * i,
                "total_volume_cm3": 1000.0 + 20 * i,
                "category": ["a", "b", "c"][i % 3],
                "mean_photos": 2.0,
                "seller_state": ["SP", "RJ"][i % 2],
                "customer_state": ["SP", "MG"][i % 2],
                "dist_km": 100.0 + i,
                "same_city": i % 2,
                "same_state": i % 2,
                "payment_type": ["credit_card", "boleto"][i % 2],
                "installments": 1 + (i % 4),
                "purchase_month": 1 + (i % 12),
                "purchase_weekday": i % 7,
                "purchase_hour": i % 24,
                "ship_limit_days": 2.0 + (i % 3),
                "carrier_days": 2.0 + (i % 4),
                "approve_hours": 0.5 + (i % 5),
            }
        )
    df = pd.DataFrame(rows, columns=FEATURE_TABLE_COLUMNS)
    # missing values: one numeric, one categorical
    df.loc[3, "est_days"] = float("nan")
    df.loc[7, "total_weight_g"] = float("nan")
    df.loc[5, "payment_type"] = None
    return df


def test_load_train_valid_returns_two_parts_without_test(tmp_path):
    table = _sample_table()
    path = tmp_path / "features.csv"
    save_table(table, path)

    train, valid = load_train_valid(path)

    assert isinstance(train, pd.DataFrame) and isinstance(valid, pd.DataFrame)
    assert len(train) > 0 and len(valid) > 0
    # the newest test part (discarded by load_train_valid) must not be included
    _, _, test = time_split(load_table(path))
    seen = set(train["order_id"]) | set(valid["order_id"])
    assert seen.isdisjoint(set(test["order_id"]))
    assert len(seen) == len(train) + len(valid)


def test_logreg_pipeline_fits_with_missing_values():
    table = _sample_table()
    pipe = build_logreg_pipeline(STAGE1_FEATURES)

    pipe.fit(table[STAGE1_FEATURES], table["late"])
    proba = pipe.predict_proba(table[STAGE1_FEATURES])[:, 1]

    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_logreg_predicts_unseen_category_without_crashing():
    table = _sample_table()
    pipe = build_logreg_pipeline(STAGE1_FEATURES)
    pipe.fit(table[STAGE1_FEATURES], table["late"])

    new_row = table.iloc[[0]].copy()
    new_row["category"] = "brand_new_category"
    new_row["payment_type"] = "crypto"

    proba = pipe.predict_proba(new_row[STAGE1_FEATURES])

    assert proba.shape == (1, 2)
    assert 0.0 <= proba[0, 1] <= 1.0


def test_train_model_logs_a_run_to_temp_folder(tmp_path):
    table = _sample_table()
    path = tmp_path / "features.csv"
    save_table(table, path)

    run_name, run_id, metrics = train_model(
        "logreg", 1, path=path, tracking_dir=tmp_path / "mlruns"
    )

    assert run_name == "logreg_stage1"
    assert set(metrics) == set(evaluate([0, 1], [0.1, 0.9]))
    run = _client(tmp_path / "mlruns").get_run(run_id)
    assert run.data.tags["mlflow.runName"] == run_name
    assert run.data.params["model"] == "logreg"
    assert run.data.params["stage"] == "1"
    assert run.data.params["n_features"] == str(len(STAGE1_FEATURES))
    assert any(key.startswith("valid_") for key in run.data.metrics)


def test_lgbm_pipeline_fits_with_missing_values():
    table = _sample_table()
    pipe = build_lgbm_pipeline(STAGE1_FEATURES)

    pipe.fit(table[STAGE1_FEATURES], table["late"])
    proba = pipe.predict_proba(table[STAGE1_FEATURES])[:, 1]

    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_lgbm_predicts_unseen_category_without_crashing():
    table = _sample_table()
    pipe = build_lgbm_pipeline(STAGE1_FEATURES)
    pipe.fit(table[STAGE1_FEATURES], table["late"])

    new_row = table.iloc[[0]].copy()
    new_row["category"] = "brand_new_category"
    new_row["payment_type"] = "crypto"

    proba = pipe.predict_proba(new_row[STAGE1_FEATURES])

    assert proba.shape == (1, 2)
    assert 0.0 <= proba[0, 1] <= 1.0


def test_lgbm_same_seed_gives_identical_predictions():
    table = _sample_table()
    p1 = build_lgbm_pipeline(STAGE1_FEATURES)
    p2 = build_lgbm_pipeline(STAGE1_FEATURES)
    p1.fit(table[STAGE1_FEATURES], table["late"])
    p2.fit(table[STAGE1_FEATURES], table["late"])

    a = p1.predict_proba(table[STAGE1_FEATURES])[:, 1]
    b = p2.predict_proba(table[STAGE1_FEATURES])[:, 1]

    np.testing.assert_allclose(a, b)


def test_lgbm_uses_training_categories_at_prediction_time():
    table = _sample_table()
    pipe = build_lgbm_pipeline(STAGE1_FEATURES)
    pipe.fit(table[STAGE1_FEATURES], table["late"])

    prep = pipe.named_steps["prep"]
    assert list(prep.categories_["category"]) == ["a", "b", "c"]

    new_row = table.iloc[[0]].copy()
    new_row["category"] = "brand_new_category"
    transformed = prep.transform(new_row[STAGE1_FEATURES])

    assert pd.isna(transformed.loc[0, "category"])
    assert list(transformed["category"].cat.categories) == ["a", "b", "c"]


def test_features_for_stage():
    assert features_for_stage(1) == STAGE1_FEATURES
    assert features_for_stage(2) == STAGE1_FEATURES + ["carrier_days", "approve_hours"]
    assert features_for_stage(2) == STAGE2_FEATURES
    with pytest.raises(ValueError):
        features_for_stage(3)


def _small_feature_table(n=200):
    ts = pd.date_range("2018-01-01", periods=n, freq="h")
    data = {
        "order_id": [f"o{i:04d}" for i in range(n)],
        "order_purchase_timestamp": ts,
        "late": [1 if i % 6 == 0 else 0 for i in range(n)],
    }
    rng = np.random.default_rng(1)
    for f in STAGE2_FEATURES:
        if f in CATEGORICAL_FEATURES:
            data[f] = [f"cat_{i % 2}" for i in range(n)]
        else:
            data[f] = rng.uniform(0, 50, n)
    return pd.DataFrame(data)


def test_save_and_load_model_roundtrip(tmp_path):
    table = _small_feature_table()
    paths = save_models(table, models_dir=tmp_path)
    assert set(paths) == {1, 2}
    assert paths[1].name == "stage1_lgbm.joblib"
    assert paths[2].name == "stage2_lgbm.joblib"

    train, valid, _test = time_split(table)
    for stage in (1, 2):
        features = features_for_stage(stage)
        reference = build_lgbm_pipeline(features)
        reference.fit(train[features], train["late"])
        loaded = load_model(stage, models_dir=tmp_path)
        X = valid[features].head(20)
        np.testing.assert_allclose(
            loaded.predict_proba(X)[:, 1], reference.predict_proba(X)[:, 1]
        )
