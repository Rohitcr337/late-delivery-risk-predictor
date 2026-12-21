"""SHAP explanations for the LightGBM pipelines."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def _transform_features(pipeline, X):
    """Apply the pipeline's preprocessing steps (everything before the model)."""
    return pipeline[:-1].transform(X)


def _as_2d_positive_class(raw):
    """Normalise whatever shap returns into an (n_rows, n_features) array
    for the positive (late) class."""
    if hasattr(raw, "values"):
        arr = np.asarray(raw.values, dtype=float)
    elif isinstance(raw, list):
        arr = np.asarray(raw[-1], dtype=float)
    else:
        arr = np.asarray(raw, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]  # binary model: last axis is the positive class
    return arr


def _base_value(raw_expected, n_rows):
    """Return the base value as a scalar or a per-row array of length n."""
    if hasattr(raw_expected, "values"):
        raw_expected = raw_expected.values
    arr = np.asarray(raw_expected, dtype=float)
    if arr.ndim >= 1:
        arr = arr.reshape(-1)
        if arr.size == 1:
            return float(arr[0])
        if arr.size == n_rows:
            return arr
        # per-class expected values: take the positive (last) class
        if arr.size % n_rows == 0:
            return arr.reshape(n_rows, -1)[:, -1]
        return float(arr.reshape(-1)[-1])
    return float(arr)


def shap_values(pipeline, X):
    """SHAP contributions of the positive class for a fitted pipeline.

    Applies the pipeline's category-casting step to ``X`` first. Returns
    ``(shap_df, base_value)`` where ``shap_df`` has one column per feature
    and the same index as ``X``, and ``base_value`` reproduces the model's
    raw score when added to each row's contributions.
    """
    X_in = _transform_features(pipeline, X)
    model = pipeline.named_steps["model"]

    try:
        explainer = shap.TreeExplainer(model)
        raw = explainer.shap_values(X_in)
        base = explainer.expected_value
    except Exception:
        # LightGBM's built-in contributions give the same values.
        contrib = np.asarray(model.predict(X_in, pred_contrib=True), dtype=float)
        raw = contrib[:, :-1]
        base = contrib[:, -1]

    values = _as_2d_positive_class(raw)
    if values.shape[0] != len(X_in):
        raise ValueError(
            f"SHAP output shape {values.shape} does not match {len(X_in)} rows"
        )
    shap_df = pd.DataFrame(values, columns=list(X_in.columns), index=X_in.index)
    return shap_df, _base_value(base, len(X_in))


def global_importance(shap_df):
    """Mean absolute SHAP per feature, sorted largest first."""
    importance = shap_df.abs().mean().sort_values(ascending=False)
    return pd.DataFrame(
        {"feature": importance.index, "mean_abs_shap": importance.values}
    )


def plot_importance(importance_df, path, top_n=15):
    """Save a horizontal bar chart of the top features to ``path``."""
    top = importance_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(top))))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#4c78a8")
    ax.set_xlabel("mean |SHAP|")
    ax.set_title("Global feature importance (SHAP)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
