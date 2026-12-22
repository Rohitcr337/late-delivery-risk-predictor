import json

import numpy as np
import pandas as pd
import pytest

from src.config import COST_FALSE_ALARM, COST_MISSED_LATE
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
