import numpy as np
import pandas as pd
import pytest

from src.explain import global_importance, plot_importance, shap_values
from src.train import build_lgbm_pipeline

FEATURES = ["num_a", "num_b", "category"]


def _tiny_table(n=150):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "num_a": rng.uniform(0, 100, n),
            "num_b": rng.uniform(0, 10, n),
            "category": rng.choice(["red", "blue", "green"], n),
        }
    )
    df.loc[df.index[::17], "num_b"] = np.nan  # some missing values
    # late is more likely with high num_a
    df["late"] = (df["num_a"] + rng.normal(0, 20, n) > 60).astype(int)
    return df


@pytest.fixture(scope="module")
def fitted():
    df = _tiny_table()
    pipe = build_lgbm_pipeline(FEATURES)
    pipe.fit(df[FEATURES], df["late"])
    return pipe, df


def test_shap_columns_and_reconstruction(fitted):
    pipe, df = fitted
    X = df[FEATURES].head(40)
    shap_df, base = shap_values(pipe, X)

    assert list(shap_df.columns) == FEATURES
    assert len(shap_df) == len(X)
    assert list(shap_df.index) == list(X.index)

    # contributions + base value reproduce the raw margin score
    X_in = pipe[:-1].transform(X)
    raw = pipe.named_steps["model"].predict(X_in, raw_score=True)
    reconstructed = shap_df.sum(axis=1).to_numpy() + np.asarray(base)
    np.testing.assert_allclose(reconstructed, raw, atol=1e-6)


def test_global_importance_sorted_and_complete(fitted):
    pipe, df = fitted
    shap_df, _ = shap_values(pipe, df[FEATURES].head(60))
    importance = global_importance(shap_df)

    assert list(importance["feature"]) == FEATURES or set(
        importance["feature"]
    ) == set(FEATURES)
    values = importance["mean_abs_shap"].to_numpy()
    assert (np.diff(values) <= 1e-12).all()  # sorted descending
    assert len(importance) == len(FEATURES)


def test_plot_importance_writes_file(fitted, tmp_path):
    pipe, df = fitted
    shap_df, _ = shap_values(pipe, df[FEATURES].head(40))
    importance = global_importance(shap_df)
    out = tmp_path / "importance.png"
    plot_importance(importance, out)
    assert out.exists() and out.stat().st_size > 0
