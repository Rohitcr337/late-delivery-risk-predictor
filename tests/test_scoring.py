import numpy as np
import pandas as pd
import pytest

from src.scoring import (
    CalibratedModel,
    Calibrator,
    brier,
    expected_calibration_error,
    reliability_table,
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
