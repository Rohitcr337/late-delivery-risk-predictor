"""Probability calibration, risk bands inputs and reliability reporting."""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.config import CALIBRATION_METHODS, RELIABILITY_BINS

_EPS = 1e-6


def reliability_table(y_true, y_prob, n_bins=RELIABILITY_BINS):
    """Quantile-binned calibration table.

    Returns a DataFrame with columns bin, count, mean_predicted and
    observed_late_rate, one row per non-empty quantile bin.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    binned = pd.qcut(pd.Series(y_prob), q=n_bins, duplicates="drop")
    tmp = pd.DataFrame({"y": y_true, "p": y_prob, "bin": binned})
    table = (
        tmp.groupby("bin", observed=True)
        .agg(
            count=("y", "size"),
            mean_predicted=("p", "mean"),
            observed_late_rate=("y", "mean"),
        )
        .reset_index(drop=True)
    )
    table.insert(0, "bin", np.arange(len(table)))
    return table


def brier(y_true, y_prob):
    """Brier score: mean squared error of the predicted probabilities."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.mean((y_prob - y_true) ** 2))


def expected_calibration_error(y_true, y_prob, n_bins=RELIABILITY_BINS):
    """Count-weighted mean absolute gap between predicted and observed rate."""
    table = reliability_table(y_true, y_prob, n_bins=n_bins)
    total = table["count"].sum()
    gaps = (table["mean_predicted"] - table["observed_late_rate"]).abs()
    return float((table["count"] * gaps).sum() / total)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


class Calibrator:
    """Maps raw probabilities to calibrated ones.

    method="isotonic" fits IsotonicRegression; method="sigmoid" is Platt
    scaling (logistic regression on the logit of the raw probability).
    """

    def __init__(self, method):
        if method not in CALIBRATION_METHODS:
            raise ValueError(f"unknown calibration method: {method!r}")
        self.method = method

    def fit(self, prob, y_true):
        prob = np.asarray(prob, dtype=float)
        y_true = np.asarray(y_true, dtype=int)
        if self.method == "isotonic":
            self._model = IsotonicRegression(out_of_bounds="clip")
            self._model.fit(prob, y_true)
        else:
            self._model = LogisticRegression()
            self._model.fit(_logit(prob).reshape(-1, 1), y_true)
        return self

    def predict(self, prob):
        prob = np.asarray(prob, dtype=float)
        if self.method == "isotonic":
            out = self._model.predict(prob)
        else:
            out = self._model.predict_proba(_logit(prob).reshape(-1, 1))[:, 1]
        return np.clip(out, 0.0, 1.0)


class CalibratedModel:
    """Wraps a fitted pipeline plus a Calibrator, sklearn predict_proba style."""

    def __init__(self, pipeline, calibrator):
        self.pipeline = pipeline
        self.calibrator = calibrator

    def predict_proba(self, X):
        raw = self.pipeline.predict_proba(X)[:, 1]
        cal = self.calibrator.predict(raw)
        return np.column_stack([1 - cal, cal])


def _fit_calibrator(method, prob, y_true):
    return Calibrator(method).fit(prob, y_true)


def select_calibration(y_true, raw_prob):
    """Choose a calibration method without touching the test part.

    ``y_true``/``raw_prob`` must already be sorted by purchase time.
    Each method is fitted on the earliest 70% and scored (Brier and ECE)
    on the latest 30%; the method with the lower Brier on that later part
    wins. Returns ``(method, report)`` where report holds the per-method
    holdout scores plus the uncalibrated baseline.
    """
    y_true = np.asarray(y_true)
    raw_prob = np.asarray(raw_prob, dtype=float)
    n = len(y_true)
    cut = int(n * 0.7)
    p_early, y_early = raw_prob[:cut], y_true[:cut]
    p_late, y_late = raw_prob[cut:], y_true[cut:]

    report = {
        "uncalibrated": {
            "brier": brier(y_late, p_late),
            "ece": expected_calibration_error(y_late, p_late),
        }
    }
    best_method, best_brier = None, np.inf
    for method in CALIBRATION_METHODS:
        cal = _fit_calibrator(method, p_early, y_early)
        p_cal = cal.predict(p_late)
        score = {
            "brier": brier(y_late, p_cal),
            "ece": expected_calibration_error(y_late, p_cal),
        }
        report[method] = score
        if score["brier"] < best_brier:
            best_method, best_brier = method, score["brier"]
    report["chosen"] = best_method
    return best_method, report


def calibrate_stage(pipeline, features, valid):
    """Pick, refit on all of valid and wrap a calibrator for one stage.

    ``valid`` must be sorted by purchase time. Returns
    ``(CalibratedModel, report)``; the report holds the selection scores
    and the all-valid before/after numbers for the chosen method.
    """
    valid = valid.sort_values("order_purchase_timestamp")
    raw = pipeline.predict_proba(valid[features])[:, 1]
    y = valid["late"].to_numpy()

    method, report = select_calibration(y, raw)

    # refit the chosen calibrator on all of valid
    calibrator = _fit_calibrator(method, raw, y)
    calibrated = CalibratedModel(pipeline, calibrator)
    cal_prob = calibrated.predict_proba(valid[features])[:, 1]

    report["all_valid"] = {
        "base_rate": float(y.mean()),
        "mean_calibrated_prob": float(cal_prob.mean()),
        "brier_before": brier(y, raw),
        "brier_after": brier(y, cal_prob),
        "ece_before": expected_calibration_error(y, raw),
        "ece_after": expected_calibration_error(y, cal_prob),
    }
    return calibrated, report
