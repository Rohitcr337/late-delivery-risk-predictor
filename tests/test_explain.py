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


# --- plain-English reasons --------------------------------------------------

from src.config import STAGE2_FEATURES
from src.explain import FEATURE_PHRASES, _describe, build_explainer, explain_order

REASON_FEATURES = [
    "est_days",
    "total_price",
    "dist_km",
    "category",
    "payment_type",
    "same_city",
    "carrier_days",
    "approve_hours",
]


def _reason_table(n=200):
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {
            "est_days": rng.uniform(5, 30, n),
            "total_price": rng.uniform(10, 500, n),
            "dist_km": rng.uniform(0, 3000, n),
            "category": rng.choice(["cat_a", "cat_b"], n),
            "payment_type": rng.choice(["credit_card", "boleto"], n),
            "same_city": rng.integers(0, 2, n),
            "carrier_days": rng.uniform(0, 20, n),
            "approve_hours": rng.uniform(0, 100, n),
        }
    )
    df.loc[df.index[::13], "est_days"] = np.nan
    df["late"] = (df["dist_km"] + rng.normal(0, 300, n) > 1500).astype(int)
    return df


@pytest.fixture(scope="module")
def reason_fitted():
    df = _reason_table()
    pipe = build_lgbm_pipeline(REASON_FEATURES)
    pipe.fit(df[REASON_FEATURES], df["late"])
    return pipe, df


def test_every_stage2_feature_has_phrases():
    for feature in STAGE2_FEATURES:
        assert feature in FEATURE_PHRASES, f"missing phrase for {feature}"
        entry = FEATURE_PHRASES[feature]
        assert "name" in entry
        if feature in ("category", "seller_state", "customer_state", "payment_type"):
            assert "cat" in entry and "{value}" in entry["cat"]
        else:
            assert "high" in entry and "low" in entry


def test_explain_order_returns_three_readable_strings(reason_fitted):
    pipe, df = reason_fitted
    explainer = build_explainer(pipe, df)
    reasons = explain_order(explainer, df[REASON_FEATURES].iloc[[7]])

    assert len(reasons) == 3
    for reason in reasons:
        assert reason.endswith(" (raises risk)") or reason.endswith(" (lowers risk)")
        # no raw column name (underscore names) leaks into the text
        for feature in REASON_FEATURES:
            if "_" in feature:
                assert feature not in reason


def test_direction_matches_shap_sign(reason_fitted):
    pipe, df = reason_fitted
    explainer = build_explainer(pipe, df)
    row = df[REASON_FEATURES].iloc[[11]]
    reasons = explain_order(explainer, row)

    shap_df, _ = shap_values(pipe, row)
    contrib = shap_df.iloc[0]
    top = contrib.abs().sort_values(ascending=False).head(3)
    expected_suffixes = [
        " (raises risk)" if contrib[name] > 0 else " (lowers risk)"
        for name in top.index
    ]
    # reasons follow the same order as the top contributions
    assert [r[-14:] for r in reasons] == expected_suffixes


def test_missing_numeric_value_is_handled():
    text = _describe("est_days", np.nan, 15.0, 0.4)
    assert text == "missing information about estimated delivery window (raises risk)"


def test_explain_order_is_deterministic(reason_fitted):
    pipe, df = reason_fitted
    explainer = build_explainer(pipe, df)
    row = df[REASON_FEATURES].iloc[[3]]
    assert explain_order(explainer, row) == explain_order(explainer, row)
