"""SHAP explanations and plain-English reasons for the LightGBM pipelines."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import CATEGORICAL_FEATURES, STAGE2_FEATURES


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


# --- plain-English reasons --------------------------------------------------

# Every Stage 2 feature maps to wording that never shows the raw column name.
# Numeric features get a "name" phrase (used for missing values), plus "high"
# and "low" phrases compared against the training median. Categorical features
# get a "name" phrase and a "cat" template containing {value}.
FEATURE_PHRASES = {
    "est_days": {
        "name": "estimated delivery window",
        "high": "long estimated delivery window",
        "low": "short estimated delivery window",
    },
    "n_items": {
        "name": "number of items",
        "high": "many items in the order",
        "low": "few items in the order",
    },
    "n_sellers": {
        "name": "number of sellers",
        "high": "items split across many sellers",
        "low": "items from a single seller",
    },
    "total_price": {
        "name": "order price",
        "high": "high order value",
        "low": "low order value",
    },
    "total_freight": {
        "name": "shipping cost",
        "high": "high shipping cost",
        "low": "low shipping cost",
    },
    "total_weight_g": {
        "name": "parcel weight",
        "high": "heavy parcel",
        "low": "light parcel",
    },
    "total_volume_cm3": {
        "name": "parcel size",
        "high": "large parcel",
        "low": "small parcel",
    },
    "category": {
        "name": "product category",
        "cat": "product in the {value} category",
    },
    "mean_photos": {
        "name": "product photos",
        "high": "many product photos",
        "low": "few product photos",
    },
    "seller_state": {
        "name": "seller state",
        "cat": "seller located in {value}",
    },
    "customer_state": {
        "name": "customer state",
        "cat": "customer located in {value}",
    },
    "dist_km": {
        "name": "seller-to-customer distance",
        "high": "long seller-to-customer distance",
        "low": "short seller-to-customer distance",
    },
    "same_city": {
        "name": "same-city flag",
        "high": "customer and seller are in the same city",
        "low": "customer and seller are in different cities",
    },
    "same_state": {
        "name": "same-state flag",
        "high": "customer and seller are in the same state",
        "low": "customer and seller are in different states",
    },
    "payment_type": {
        "name": "payment type",
        "cat": "paid by {value}",
    },
    "installments": {
        "name": "payment installments",
        "high": "many payment installments",
        "low": "few payment installments",
    },
    "purchase_month": {
        "name": "purchase month",
        "high": "purchase in the second half of the year",
        "low": "purchase in the first half of the year",
    },
    "purchase_weekday": {
        "name": "purchase weekday",
        "high": "purchase on Friday to Sunday",
        "low": "purchase on Monday to Thursday",
    },
    "purchase_hour": {
        "name": "purchase hour",
        "high": "purchase later in the day",
        "low": "purchase earlier in the day",
    },
    "ship_limit_days": {
        "name": "seller shipping window",
        "high": "long seller shipping window",
        "low": "short seller shipping window",
    },
    "carrier_days": {
        "name": "carrier handoff time",
        "high": "slow carrier handoff",
        "low": "fast carrier handoff",
    },
    "approve_hours": {
        "name": "approval delay",
        "high": "long approval delay",
        "low": "short approval delay",
    },
}


class OrderExplainer:
    """Holds a fitted pipeline plus the training medians needed for reasons."""

    def __init__(self, pipeline, medians, features):
        self.pipeline = pipeline
        self.medians = medians
        self.features = list(features)


def build_explainer(pipeline, train):
    """Build an OrderExplainer from a fitted pipeline and the train part."""
    features = list(pipeline[:-1].transform(train.head(0)).columns)
    numeric = [f for f in features if f not in CATEGORICAL_FEATURES]
    medians = train[numeric].median(numeric_only=True).to_dict()
    return OrderExplainer(pipeline, medians, features)


def _direction(contribution):
    return " (raises risk)" if contribution > 0 else " (lowers risk)"


def _describe(feature, value, median, contribution):
    """Turn one feature's value and SHAP contribution into a reason string."""
    phrase = FEATURE_PHRASES[feature]
    if feature in CATEGORICAL_FEATURES:
        if pd.isna(value):
            text = f"{phrase['name']} is unknown"
        else:
            text = phrase["cat"].format(value=value)
    else:
        if pd.isna(value):
            text = f"missing information about {phrase['name']}"
        elif value > median:
            text = phrase["high"]
        else:
            text = phrase["low"]
    return text + _direction(contribution)


def explain_order(explainer, row, top_k=3):
    """Return the top_k plain-English reasons for one order.

    ``row`` is a one-row DataFrame with the model's feature columns. Reasons
    are ordered by absolute SHAP contribution; ties keep feature order, so
    the output is deterministic.
    """
    shap_df, _base = shap_values(explainer.pipeline, row)
    contributions = shap_df.iloc[0]
    order = np.argsort(-np.abs(contributions.to_numpy()), kind="stable")[:top_k]

    reasons = []
    for pos in order:
        feature = contributions.index[pos]
        value = row[feature].iloc[0]
        median = explainer.medians.get(feature, np.nan)
        reasons.append(_describe(feature, value, median, contributions.iloc[pos]))
    return reasons
