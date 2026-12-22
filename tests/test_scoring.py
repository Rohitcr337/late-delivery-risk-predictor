import json

import numpy as np
import pandas as pd
import pytest

from src.config import COST_FALSE_ALARM, COST_MISSED_LATE, STAGE1_FEATURES, STAGE2_FEATURES
from src.explain import build_explainer
from src.scoring import (
    assign_risk,
    bands_from_threshold,
    CalibratedModel,
    Calibrator,
    best_threshold,
    brier,
    cost_curve,
    expected_calibration_error,
    expected_cost,
    load_thresholds,
    plot_cost_curve,
    reliability_table,
    save_thresholds,
)
from src.train import build_lgbm_pipeline


def test_reliability_table_counts_and_columns():
    y = np.array([0, 1] * 50)
    p = np.linspace(0.05, 0.95, 100)
    table = reliability_table(y, p, n_bins=5)
    assert list(table.columns) == [
        "bin",
        "count",
        "mean_predicted",
        "observed_late_rate",
    ]
    assert table["count"].sum() == 100
    assert (table["mean_predicted"] >= 0).all() and (table["mean_predicted"] <= 1).all()


def test_brier_known_value():
    assert brier([0, 1], [0.1, 0.9]) == pytest.approx(0.01)


def test_ece_near_zero_when_calibrated():
    # each probability level has exactly that observed rate
    p = np.array([0.2] * 10 + [0.8] * 10)
    y = np.array([0] * 8 + [1] * 2 + [1] * 8 + [0] * 2, dtype=float)
    # p=0.2 group: 2/10 positive = 0.2; p=0.8 group: 8/10 = 0.8
    assert expected_calibration_error(y, p, n_bins=10) == pytest.approx(0.0, abs=1e-9)


def _miscalibrated():
    # raw scores are anti-correlated with the label
    y = np.array([0] * 80 + [1] * 20, dtype=float)
    p = 0.8 - 0.6 * y  # on-time orders score 0.8, late orders score 0.2
    return y, p


@pytest.mark.parametrize("method", ["isotonic", "sigmoid"])
def test_calibrator_lowers_brier_on_miscalibrated(method):
    y, p = _miscalibrated()
    cal = Calibrator(method).fit(p, y)
    p_cal = cal.predict(p)
    assert brier(y, p_cal) < brier(y, p)


@pytest.mark.parametrize("method", ["isotonic", "sigmoid"])
def test_calibrator_output_monotone_and_bounded(method):
    # positively correlated scores: higher raw prob -> higher true rate
    y = np.array([0] * 60 + [1] * 40, dtype=float)
    p = 0.3 + 0.4 * y
    cal = Calibrator(method).fit(p, y)
    grid = np.linspace(0.01, 0.99, 50)
    out = cal.predict(grid)
    assert (out >= 0).all() and (out <= 1).all()
    assert (np.diff(out) >= -1e-9).all()


def _tiny_table(n=120):
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "est_days": rng.uniform(5, 30, n),
            "dist_km": rng.uniform(0, 2000, n),
            "category": rng.choice(["a", "b"], n),
            "payment_type": rng.choice(["x", "y"], n),
        }
    )
    df["late"] = (df["dist_km"] > 1000).astype(int)
    return df


def test_calibrated_model_predict_proba_shape():
    features = ["est_days", "dist_km", "category", "payment_type"]
    df = _tiny_table()
    pipe = build_lgbm_pipeline(features)
    pipe.fit(df[features], df["late"])

    raw = pipe.predict_proba(df[features])[:, 1]
    calibrator = Calibrator("isotonic").fit(raw, df["late"].to_numpy())
    model = CalibratedModel(pipe, calibrator)

    proba = model.predict_proba(df[features])
    assert proba.shape == (len(df), 2)
    assert (proba >= 0).all() and (proba <= 1).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)

# --- cost-based threshold ----------------------------------------------------


def _cost_example():
    # two on-time orders score low, two late orders score high
    y = np.array([0, 0, 1, 1])
    p = np.array([0.05, 0.35, 0.65, 0.95])
    return y, p


def test_expected_cost_hand_computed():
    y, p = _cost_example()
    # t=0.5 flags the two late orders only -> zero cost
    assert expected_cost(y, p, 0.5) == pytest.approx(0.0)
    # t=0.3 also flags the 0.35 on-time order -> one false alarm / 4 orders
    assert expected_cost(y, p, 0.3) == pytest.approx(0.25)
    # t=0.96 flags nothing -> both late orders missed -> 2*5/4
    assert expected_cost(y, p, 0.96) == pytest.approx(2.5)


def test_best_threshold_ties_pick_highest():
    y, p = _cost_example()
    best = best_threshold(y, p, step=0.1)
    # cost 0 for any t in (0.35, 0.65]; grid ties -> highest is ~0.6
    assert best["cost"] == pytest.approx(0.0)
    assert best["threshold"] == pytest.approx(0.6)
    assert best["theoretical_threshold"] == pytest.approx(1 / 6)


def test_best_threshold_never_worse_than_extremes():
    y, p = _cost_example()
    best = best_threshold(y, p, step=0.1)
    assert best["cost"] <= best["cost_flag_none"]
    assert best["cost_flag_all"] == pytest.approx(0.5)
    assert best["cost_flag_none"] == pytest.approx(2.5)


def test_cheap_miss_makes_flagging_nothing_optimal():
    # anti-informative scores plus a nearly free miss -> flag nothing wins
    y = np.array([0, 1])
    p = np.array([0.9, 0.1])
    best = best_threshold(y, p, cost_false_alarm=1.0, cost_missed_late=0.01, step=0.1)
    assert best["cost"] == pytest.approx(best["cost_flag_none"])
    assert best["threshold"] > 0.9


def test_cost_curve_grid_inside_unit_interval():
    y, p = _cost_example()
    curve = cost_curve(y, p, step=0.1)
    assert list(curve.columns) == [
        "threshold",
        "cost",
        "flagged_share",
        "precision",
        "recall",
    ]
    assert (curve["threshold"] > 0).all() and (curve["threshold"] < 1).all()
    # at the best region precision and recall are both 1
    row = curve.loc[(curve["threshold"] - 0.6).abs() < 1e-9].iloc[0]
    assert row["precision"] == pytest.approx(1.0)
    assert row["recall"] == pytest.approx(1.0)


def test_plot_cost_curve_writes_file(tmp_path):
    y, p = _cost_example()
    curve = cost_curve(y, p, step=0.1)
    best = best_threshold(y, p, step=0.1)
    out = tmp_path / "curve.png"
    plot_cost_curve(curve, best, out)
    assert out.exists() and out.stat().st_size > 0

# --- risk bands ---------------------------------------------------------------


def test_bands_from_threshold_boundaries():
    medium, high = bands_from_threshold(0.4, medium_fraction=0.5)
    assert medium == pytest.approx(0.2)
    assert high == pytest.approx(0.4)
    with pytest.raises(ValueError):
        bands_from_threshold(0.4, medium_fraction=1.0)
    with pytest.raises(ValueError):
        bands_from_threshold(0.4, medium_fraction=0.0)


def test_assign_risk_exact_boundaries():
    assert assign_risk(0.199, 0.2, 0.4) == "Low"
    assert assign_risk(0.2, 0.2, 0.4) == "Medium"
    assert assign_risk(0.399, 0.2, 0.4) == "Medium"
    assert assign_risk(0.4, 0.2, 0.4) == "High"


def test_assign_risk_array_matches_scalar():
    probs = np.array([0.05, 0.2, 0.35, 0.4, 0.9])
    arr = assign_risk(probs, 0.2, 0.4)
    for p, label in zip(probs, arr):
        assert label == assign_risk(p, 0.2, 0.4)
    assert list(arr) == ["Low", "Medium", "Medium", "High", "High"]


def test_medium_always_below_high():
    for t in (0.05, 0.18, 0.33, 0.9):
        medium, high = bands_from_threshold(t)
        assert medium < high


def test_thresholds_round_trip(tmp_path):
    bands = {1: (0.09, 0.18), 2: (0.075, 0.15)}
    path = tmp_path / "thresholds.json"
    save_thresholds(bands, path)
    loaded = load_thresholds(path)
    assert loaded[1] == pytest.approx((0.09, 0.18))
    assert loaded[2] == pytest.approx((0.075, 0.15))
    payload = json.loads(path.read_text())
    assert payload["cost_false_alarm"] == COST_FALSE_ALARM
    assert payload["cost_missed_late"] == COST_MISSED_LATE

# --- Scorer / score_order -----------------------------------------------------

from src.config import STAGE1_FEATURES, STAGE2_FEATURES
from src.scoring import Scorer, score_order
from src.train import build_lgbm_pipeline

_STAGE1_NUMERIC = [
    "est_days", "n_items", "n_sellers", "total_price", "total_freight",
    "total_weight_g", "total_volume_cm3", "mean_photos", "dist_km",
    "same_city", "same_state", "installments", "purchase_month",
    "purchase_weekday", "purchase_hour", "ship_limit_days",
]
_STAGE_CATEGORICAL = ["category", "seller_state", "customer_state", "payment_type"]


def _scorer_table(n=160):
    rng = np.random.default_rng(7)
    df = pd.DataFrame(index=range(n))
    for col in _STAGE1_NUMERIC:
        df[col] = rng.uniform(0, 100, n)
    df["same_city"] = rng.integers(0, 2, n)
    df["same_state"] = rng.integers(0, 2, n)
    df["purchase_month"] = rng.integers(1, 13, n)
    df["purchase_weekday"] = rng.integers(0, 7, n)
    df["purchase_hour"] = rng.integers(0, 24, n)
    df["category"] = rng.choice(["cat_a", "cat_b"], n)
    df["seller_state"] = rng.choice(["SP", "RJ"], n)
    df["customer_state"] = rng.choice(["SP", "BA", "AL"], n)
    df["payment_type"] = rng.choice(["credit_card", "boleto"], n)
    df["carrier_days"] = rng.uniform(0, 30, n)
    df["approve_hours"] = rng.uniform(0, 200, n)
    df.loc[df.index[::11], "est_days"] = np.nan
    df.loc[df.index[::13], "carrier_days"] = np.nan
    df["late"] = (df["dist_km"] + rng.normal(0, 500, n) > 1500).astype(int)
    return df


@pytest.fixture(scope="module")
def scorer():
    df = _scorer_table()
    models, explainers = {}, {}
    for stage, features in [(1, STAGE1_FEATURES), (2, STAGE2_FEATURES)]:
        pipe = build_lgbm_pipeline(features)
        pipe.fit(df[features], df["late"])
        raw = pipe.predict_proba(df[features])[:, 1]
        cal = Calibrator("isotonic").fit(raw, df["late"].to_numpy())
        models[stage] = CalibratedModel(pipe, cal)
        explainers[stage] = build_explainer(pipe, df)
    thresholds = {1: (0.05, 0.15), 2: (0.04, 0.12)}
    return Scorer(models, explainers, thresholds), df


def _sample_order(df, idx=0, stage=2):
    features = STAGE1_FEATURES if stage == 1 else STAGE2_FEATURES
    row = df.iloc[[idx]]
    return {c: row[c].iloc[0] for c in features}


def test_score_return_shape_and_ranges(scorer):
    sc, df = scorer
    out = sc.score(_sample_order(df, stage=1), stage=1)
    assert set(out) == {"probability", "risk", "reasons"}
    assert 0.0 <= out["probability"] <= 1.0
    assert out["risk"] in ("Low", "Medium", "High")
    assert len(out["reasons"]) == 3
    for r in out["reasons"]:
        assert r.endswith(" (raises risk)") or r.endswith(" (lowers risk)")


def test_score_accepts_one_row_dataframe(scorer):
    sc, df = scorer
    row = df.iloc[[3]][STAGE1_FEATURES]
    out = sc.score(row, stage=1)
    assert 0.0 <= out["probability"] <= 1.0
    assert len(out["reasons"]) == 3


def test_score_missing_optional_fields(scorer):
    sc, _df = scorer
    out = sc.score({"est_days": 12.0, "customer_state": "SP"}, stage=1)
    assert 0.0 <= out["probability"] <= 1.0
    assert len(out["reasons"]) == 3


def test_score_unseen_category_is_missing(scorer):
    sc, df = scorer
    order = _sample_order(df, stage=1)
    order["category"] = "never_seen_category"
    out = sc.score(order, stage=1)
    assert 0.0 <= out["probability"] <= 1.0


def test_stage1_rejects_stage2_fields(scorer):
    sc, df = scorer
    order = _sample_order(df)
    with pytest.raises(ValueError, match="Stage 2"):
        sc.score(order, stage=1)
    order.pop("carrier_days")
    order.pop("approve_hours")
    sc.score(order, stage=1)  # no error without them


def test_score_unknown_key_names_it(scorer):
    sc, df = scorer
    order = _sample_order(df)
    order.pop("carrier_days")
    order.pop("approve_hours")
    order["not_a_feature"] = 1
    with pytest.raises(ValueError, match="not_a_feature"):
        sc.score(order, stage=1)


def test_score_invalid_stage(scorer):
    sc, df = scorer
    with pytest.raises(ValueError, match="stage"):
        sc.score(_sample_order(df), stage=3)


def test_score_is_deterministic(scorer):
    sc, df = scorer
    order = _sample_order(df, idx=5)
    assert sc.score(order, stage=2) == sc.score(order, stage=2)


def test_score_order_module_function_uses_injected_scorer(scorer):
    sc, df = scorer
    order = _sample_order(df, stage=1)
    out = score_order(order, stage=1, scorer=sc)
    assert set(out) == {"probability", "risk", "reasons"}


def test_monotone_model_probability_order(scorer):
    sc, df = scorer

    class _Monotone:
        def predict_proba(self, X):
            p = np.clip(X["dist_km"].to_numpy() / 5000.0, 0.0, 1.0)
            return np.column_stack([1 - p, p])

    sc.calibrated_models[1] = _Monotone()
    near = _sample_order(df, idx=0, stage=1)
    far = dict(near)
    far["dist_km"] = near["dist_km"] + 4000
    p_near = sc.score(near, stage=1)["probability"]
    p_far = sc.score(far, stage=1)["probability"]
    assert p_far >= p_near
