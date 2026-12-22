"""Probability calibration, risk bands inputs and reliability reporting."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.config import (
    CALIBRATION_METHODS,
    CATEGORICAL_FEATURES,
    COST_FALSE_ALARM,
    COST_MISSED_LATE,
    MEDIUM_CUTOFF_FRACTION,
    RELIABILITY_BINS,
    THRESHOLDS_PATH,
    THRESHOLD_GRID_STEP,
)
from src.train import features_for_stage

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


# --- cost-based flagging threshold ------------------------------------------


def expected_cost(
    y_true,
    y_prob,
    threshold,
    cost_false_alarm=COST_FALSE_ALARM,
    cost_missed_late=COST_MISSED_LATE,
):
    """Average cost per order when flagging every order with prob >= threshold.

    A false alarm is a flagged order that is not late; a miss is an unflagged
    late order. Flagged late orders and unflagged on-time orders cost nothing.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    flagged = y_prob >= threshold
    false_alarms = int((flagged & (y_true == 0)).sum())
    misses = int(((~flagged) & (y_true == 1)).sum())
    total = false_alarms * cost_false_alarm + misses * cost_missed_late
    return float(total / len(y_true))


def _precision_recall(y_true, flagged):
    positives = int((y_true == 1).sum())
    tp = int((flagged & (y_true == 1)).sum())
    flagged_n = int(flagged.sum())
    precision = tp / flagged_n if flagged_n else 0.0
    recall = tp / positives if positives else 0.0
    return precision, recall


def cost_curve(
    y_true,
    y_prob,
    cost_false_alarm=COST_FALSE_ALARM,
    cost_missed_late=COST_MISSED_LATE,
    step=THRESHOLD_GRID_STEP,
):
    """Cost, flagged share, precision and recall over a threshold grid."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    rows = []
    for t in np.arange(step, 1.0, step):
        flagged = y_prob >= t
        precision, recall = _precision_recall(y_true, flagged)
        rows.append(
            {
                "threshold": float(t),
                "cost": expected_cost(
                    y_true, y_prob, t, cost_false_alarm, cost_missed_late
                ),
                "flagged_share": float(flagged.mean()),
                "precision": precision,
                "recall": recall,
            }
        )
    return pd.DataFrame(rows)


def best_threshold(
    y_true,
    y_prob,
    cost_false_alarm=COST_FALSE_ALARM,
    cost_missed_late=COST_MISSED_LATE,
    step=THRESHOLD_GRID_STEP,
):
    """Lowest-cost threshold; ties go to the highest threshold.

    The candidate set is the cost-curve grid plus two sentinels that express
    "flag nothing" (just above 1) and "flag everything" (0), so the result is
    never worse than either extreme policy.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    positives = int((y_true == 1).sum())
    cost_flag_none = positives * cost_missed_late / n
    cost_flag_all = (n - positives) * cost_false_alarm / n

    candidates = np.concatenate(
        [
            [0.0],
            np.arange(step, 1.0, step),
            [np.nextafter(1.0, 2.0)],
        ]
    )
    scored = [
        (expected_cost(y_true, y_prob, t, cost_false_alarm, cost_missed_late), t)
        for t in candidates
    ]
    best_cost = min(c for c, _ in scored)
    best_t = max(t for c, t in scored if c == best_cost)
    return {
        "threshold": float(best_t),
        "cost": float(best_cost),
        "cost_flag_none": float(cost_flag_none),
        "cost_flag_all": float(cost_flag_all),
        "theoretical_threshold": float(
            cost_false_alarm / (cost_false_alarm + cost_missed_late)
        ),
    }


def plot_cost_curve(curve, best, path):
    """Save the cost-versus-threshold curve with the best threshold marked."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve["threshold"], curve["cost"], label="cost per order")
    ax.axvline(
        best["threshold"],
        color="red",
        linestyle="--",
        label=f"best t={best['threshold']:.3f}",
    )
    ax.axhline(
        best["cost_flag_none"],
        color="gray",
        linestyle=":",
        label="flag none",
    )
    ax.axhline(
        best["cost_flag_all"],
        color="gray",
        linestyle="-.",
        label="flag all",
    )
    ax.set_xlabel("threshold")
    ax.set_ylabel("average cost per order")
    ax.set_title("Cost curve")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

# --- risk bands ---------------------------------------------------------------


def bands_from_threshold(threshold, medium_fraction=MEDIUM_CUTOFF_FRACTION):
    """Return (medium_cutoff, high_cutoff) for a cost-optimal threshold."""
    if not 0 < medium_fraction < 1:
        raise ValueError("medium_fraction must be inside (0, 1)")
    return float(threshold) * medium_fraction, float(threshold)


def assign_risk(prob, medium_cutoff, high_cutoff):
    """Map probability/probabilities to Low / Medium / High risk bands.

    Low below the medium cutoff, Medium up to the high cutoff, High at or
    above it. Accepts a scalar or an array and returns the same shape.
    """
    arr = np.asarray(prob, dtype=float)
    labels = np.select(
        [arr >= high_cutoff, arr >= medium_cutoff],
        ["High", "Medium"],
        default="Low",
    )
    if arr.ndim == 0:
        return str(labels)
    return labels


def save_thresholds(bands, path=THRESHOLDS_PATH):
    """Save per-stage cutoffs plus the cost assumptions to a JSON file."""
    payload = {
        "cost_false_alarm": COST_FALSE_ALARM,
        "cost_missed_late": COST_MISSED_LATE,
        "note": "costs are assumptions in arbitrary units; only their ratio matters",
        "stages": {
            str(stage): {
                "medium_cutoff": float(medium),
                "high_cutoff": float(high),
            }
            for stage, (medium, high) in bands.items()
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def load_thresholds(path=THRESHOLDS_PATH):
    """Load the saved thresholds; returns {stage_int: (medium, high)}."""
    payload = json.loads(Path(path).read_text())
    return {
        int(stage): (vals["medium_cutoff"], vals["high_cutoff"])
        for stage, vals in payload["stages"].items()
    }

# --- single-order scoring -----------------------------------------------------

_STAGE2_ONLY_FIELDS = {"carrier_days", "approve_hours"}
_SCORER = None


class Scorer:
    """Scores one order at a time for Stage 1 or Stage 2.

    Holds, per stage, a CalibratedModel, an OrderExplainer built from the raw
    pipeline inside it, and the (medium, high) risk-band cutoffs.
    """

    def __init__(self, calibrated_models, explainers, thresholds):
        self.calibrated_models = calibrated_models
        self.explainers = explainers
        self.thresholds = thresholds

    def _feature_dict(self, features, stage):
        if stage not in (1, 2):
            raise ValueError(f"unknown stage: {stage!r}")
        stage_features = features_for_stage(stage)
        if isinstance(features, pd.DataFrame):
            if len(features) != 1:
                raise ValueError("features must be a dict or a one-row DataFrame")
            given = features.iloc[0].to_dict()
        else:
            given = dict(features)
        unknown = sorted(set(given) - set(stage_features))
        if stage == 1 and set(unknown) & _STAGE2_ONLY_FIELDS:
            raise ValueError(
                "carrier_days and approve_hours are Stage 2 only "
                "(they would leak delivery outcomes into Stage 1)"
            )
        if unknown:
            raise ValueError(f"unknown feature(s) for stage {stage}: {unknown}")
        row = pd.DataFrame(
            [{f: given.get(f, np.nan) for f in stage_features}]
        )
        for f in stage_features:
            if f not in CATEGORICAL_FEATURES:
                row[f] = pd.to_numeric(row[f], errors="coerce")
        return row

    def score(self, features, stage, top_k=3):
        """Return {"probability", "risk", "reasons"} for one order."""
        from src.explain import explain_order

        row = self._feature_dict(features, stage)
        model = self.calibrated_models[stage]
        explainer = self.explainers[stage]
        medium, high = self.thresholds[stage]

        prob = float(model.predict_proba(row)[:, 1][0])
        risk = assign_risk(prob, medium, high)
        reasons = explain_order(explainer, row, top_k=top_k)
        return {"probability": prob, "risk": risk, "reasons": reasons}


def load_scorer():
    """Load calibrated models, thresholds and train-based explainers."""
    import joblib

    from src.explain import build_explainer
    from src.train import MODELS_DIR, load_train_valid

    train, _valid = load_train_valid()
    calibrated_models, explainers = {}, {}
    for stage in (1, 2):
        calibrated = joblib.load(MODELS_DIR / f"stage{stage}_calibrated.joblib")
        calibrated_models[stage] = calibrated
        explainers[stage] = build_explainer(calibrated.pipeline, train)
    return Scorer(calibrated_models, explainers, load_thresholds())


def score_order(features, stage, scorer=None):
    """Score one order; reuses a single Scorer across calls."""
    global _SCORER
    if scorer is None:
        if _SCORER is None:
            _SCORER = load_scorer()
        scorer = _SCORER
    return scorer.score(features, stage)
