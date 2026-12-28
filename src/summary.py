"""Build reports/model_summary.json from existing outputs without scoring test."""

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from src.config import (
    EXPERIMENT_NAME,
    FEATURES_PATH,
    MLFLOW_DIR,
    RESULTS_PATH,
    SUMMARY_PATH,
    THRESHOLDS_PATH,
)
from src.split import time_split

MODEL_ORDER = (
    ("logreg_stage1", "Logistic regression (Stage 1)", 1),
    ("lgbm_stage1", "LightGBM (Stage 1)", 1),
    ("logreg_stage2", "Logistic regression (Stage 2)", 2),
    ("lgbm_stage2", "LightGBM (Stage 2)", 2),
)

_MIN_STATE_ORDERS = 200

_MISSING_HINTS = {
    "results": "Run python -m src.evaluate to create it.",
    "thresholds": "Run the calibration and threshold step to create it.",
    "features": "Run python -m src.build_table to create it.",
    "mlflow": "Run the calibration step so calibration_stage1 and calibration_stage2 exist in mlruns.",
}


def compute_lift(pr_auc: float, base_rate: float) -> float:
    """Return PR-AUC divided by base rate, or 0.0 when base rate is non-positive."""
    base = float(base_rate)
    if base <= 0:
        return 0.0
    return float(pr_auc) / base


def format_pct(value: float, decimals: int = 1) -> str:
    """Format a 0..1 fraction as a percentage string (e.g. ``9.0%``)."""
    return f"{float(value) * 100.0:.{decimals}f}%"


def format_cutoff_pair(medium: float, high: float) -> dict[str, str]:
    """Return human-formatted cutoff percentages with no raw float artifacts."""
    return {
        "medium_pct": format_pct(medium),
        "high_pct": format_pct(high),
    }


def _require_file(path: Path, kind: str) -> Path:
    if not path.is_file():
        hint = _MISSING_HINTS.get(kind, "Create the missing input file first.")
        raise FileNotFoundError(f"Missing required file: {path}. {hint}")
    return path


def _metric_block(raw: dict[str, Any]) -> dict[str, float]:
    base_rate = float(raw["base_rate"])
    pr_auc = float(raw["pr_auc"])
    lift = float(raw["lift"]) if "lift" in raw else compute_lift(pr_auc, base_rate)
    return {
        "base_rate": base_rate,
        "pr_auc": pr_auc,
        "lift": lift,
        "roc_auc": float(raw["roc_auc"]),
    }


def build_model_table(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Return ordered comparison rows for the four trained models."""
    models = results.get("models", {})
    rows: list[dict[str, Any]] = []
    for key, label, stage in MODEL_ORDER:
        entry = models.get(key)
        if not entry:
            continue
        rows.append(
            {
                "key": key,
                "label": label,
                "stage": stage,
                "valid": _metric_block(entry["valid"]),
                "test": _metric_block(entry["test"]),
            }
        )
    return rows


def build_monthly_lift(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Return tidy monthly test lift rows for the two LightGBM stages."""
    monthly = results.get("monthly", {})
    rows: list[dict[str, Any]] = []
    for key, label in (("lgbm_stage1", "Stage 1"), ("lgbm_stage2", "Stage 2")):
        months = monthly.get(key, {}).get("months", {})
        for month in sorted(months):
            m = months[month]
            base_rate = float(m["base_rate"])
            pr_auc = float(m["pr_auc"])
            lift = float(m["lift"]) if "lift" in m else compute_lift(pr_auc, base_rate)
            rows.append(
                {
                    "month": str(month),
                    "stage": label,
                    "lift": lift,
                    "pr_auc": pr_auc,
                    "base_rate": base_rate,
                }
            )
    return rows


def _read_mlflow_uri(mlflow_dir: Path) -> str:
    db_path = mlflow_dir / "mlflow.db"
    if not db_path.is_file():
        raise FileNotFoundError(
            f"Missing required file: {db_path}. {_MISSING_HINTS['mlflow']}"
        )
    return f"sqlite:///{db_path.resolve().as_posix()}"


_IN_SAMPLE_METRICS = ("brier_before", "brier_after", "ece_before", "ece_after")
_HOLDOUT_METRICS = {
    "brier_before": "brier_before_holdout",
    "brier_after": "brier_after_holdout",
    "ece_before": "ece_before_holdout",
    "ece_after": "ece_after_holdout",
}
_SLICE_LABEL = "later holdout slice of the validation part"


def _required_metrics(run, names, run_name):
    """Return ``{name: float}`` for ``names``, or raise naming the missing ones."""
    missing = [n for n in names if n not in run.data.metrics]
    if missing:
        raise ValueError(
            f"MLflow run {run_name!r} is missing required metric(s): "
            f"{', '.join(missing)}"
        )
    return {n: float(run.data.metrics[n]) for n in names}


def extract_calibration(
    tracking_uri: str,
    experiment_name: str = EXPERIMENT_NAME,
) -> dict[str, dict[str, Any]]:
    """Extract the latest ``calibration_stage1``/``calibration_stage2`` runs.

    The plain ``brier_*``/``ece_*`` metrics are returned raw under
    ``mlflow_metrics`` for traceability only: in the original runs they mix a
    holdout-slice score with an all-validation score, so they are never shown
    as-is. If a run also logged ``*_holdout`` metrics plus the
    ``holdout_base_rate``/``holdout_rows`` params they are returned under
    ``holdout``; otherwise ``holdout`` is ``None`` and the caller must
    recompute the holdout values from the validation data.
    """
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise FileNotFoundError(
            f"MLflow experiment {experiment_name!r} not found at {tracking_uri}. "
            f"{_MISSING_HINTS['mlflow']}"
        )

    runs = client.search_runs(
        [exp.experiment_id],
        order_by=["attributes.start_time DESC"],
    )
    out: dict[str, dict[str, Any]] = {}
    for stage, run_name in (("1", "calibration_stage1"), ("2", "calibration_stage2")):
        match = next((r for r in runs if r.info.run_name == run_name), None)
        if match is None:
            raise FileNotFoundError(
                f"MLflow run {run_name!r} not found in {experiment_name!r}. "
                f"{_MISSING_HINTS['mlflow']}"
            )
        mlflow_metrics = _required_metrics(match, _IN_SAMPLE_METRICS, run_name)

        holdout_names = [_HOLDOUT_METRICS[k] for k in _IN_SAMPLE_METRICS]
        present = [n for n in holdout_names if n in match.data.metrics]
        holdout = None
        if present:
            holdout_metrics = _required_metrics(match, holdout_names, run_name)
            missing_params = [
                p for p in ("holdout_base_rate", "holdout_rows") if p not in match.data.params
            ]
            if missing_params:
                raise ValueError(
                    f"MLflow run {run_name!r} has holdout metrics but is missing "
                    f"param(s): {', '.join(missing_params)}"
                )
            holdout = {
                key: holdout_metrics[_HOLDOUT_METRICS[key]]
                for key in _IN_SAMPLE_METRICS
            }
            holdout["base_rate"] = float(match.data.params["holdout_base_rate"])
            holdout["n_rows"] = int(float(match.data.params["holdout_rows"]))
            holdout["slice_label"] = _SLICE_LABEL

        p = match.data.params
        out[stage] = {
            "stage": int(stage),
            "method": str(p.get("method", "unknown")),
            "n_valid": int(float(p["n_valid"])) if "n_valid" in p else None,
            "mlflow_metrics": mlflow_metrics,
            "holdout": holdout,
        }
    return out


def holdout_metrics(y_true, raw_prob, method):
    """Holdout-slice Brier/ECE for ``method`` plus the uncalibrated baseline.

    Uses exactly the ``select_calibration`` procedure: the calibrator is fit
    on the earliest 70% of the (time-sorted) rows and every score is measured
    on the latest 30%. ``method`` must be one of the reported methods.
    """
    from src.scoring import select_calibration

    y = np.asarray(y_true)
    p = np.asarray(raw_prob, dtype=float)
    _chosen, report = select_calibration(y, p)
    if method not in report:
        raise ValueError(
            f"calibration method {method!r} has no holdout score; "
            f"available: {sorted(k for k in report if k != 'chosen')}"
        )
    cut = int(len(y) * 0.7)
    y_late = y[cut:]
    return {
        "brier_before": report["uncalibrated"]["brier"],
        "ece_before": report["uncalibrated"]["ece"],
        "brier_after": report[method]["brier"],
        "ece_after": report[method]["ece"],
        "base_rate": float(np.mean(y_late)),
        "n_rows": int(len(y_late)),
        "slice_label": _SLICE_LABEL,
    }


def _load_validation(features_path: Path) -> pd.DataFrame:
    """Return the validation part of the features table, sorted by purchase time."""
    from src.config import STAGE2_FEATURES
    from src.split import time_split

    wanted = set(STAGE2_FEATURES) | {"order_id", "order_purchase_timestamp", "late"}
    df = pd.read_csv(Path(features_path), usecols=lambda c: c in wanted)
    missing = sorted(wanted - set(df.columns))
    if missing:
        raise ValueError(
            f"features table {features_path} is missing column(s) needed for "
            f"holdout calibration: {', '.join(missing)}"
        )
    _train, valid, _test = time_split(df)
    return valid.sort_values("order_purchase_timestamp")


def _stage_probabilities(valid, stage, models_dir):
    """Return ``(raw, calibrated)`` probabilities for the validation rows."""
    import joblib

    from src.train import features_for_stage

    calibrated = joblib.load(Path(models_dir) / f"stage{stage}_calibrated.joblib")
    features = features_for_stage(stage)
    X = valid[features]
    raw = calibrated.pipeline.predict_proba(X)[:, 1]
    cal = calibrated.predict_proba(X)[:, 1]
    return raw, cal


def in_sample_metrics(y_true, raw_prob, cal_prob):
    """Brier/ECE on all of ``y_true`` for raw and deployed-calibrated probs.

    This is in-sample: the deployed calibrator was fit on the same validation
    rows, so these numbers are optimistic by construction.
    """
    from src.scoring import brier, expected_calibration_error

    y = np.asarray(y_true)
    raw = np.asarray(raw_prob, dtype=float)
    cal = np.asarray(cal_prob, dtype=float)
    return {
        "brier_before": brier(y, raw),
        "ece_before": expected_calibration_error(y, raw),
        "brier_after": brier(y, cal),
        "ece_after": expected_calibration_error(y, cal),
        "base_rate": float(np.mean(y)),
        "label": "in-sample on all validation",
    }


def resolve_calibration(
    calibration: dict[str, dict[str, Any]],
    features_path: Path,
    models_dir=None,
) -> dict[str, dict[str, Any]]:
    """Attach holdout headline values and in-sample reference values.

    The headline is the later holdout slice of the validation part: MLflow
    ``*_holdout`` metrics are used when present, otherwise the values are
    recomputed with the ``select_calibration`` procedure (earliest 70% of
    validation to fit, latest 30% to measure). The in-sample block is always
    recomputed on all of validation with the saved models; the test part is
    never touched. Because the models are needed either way, a missing or
    incomplete features table raises a clear error.
    """
    from src.train import MODELS_DIR

    models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    valid = _load_validation(features_path)
    y = valid["late"].to_numpy()
    resolved: dict[str, dict[str, Any]] = {}
    for stage, meta in calibration.items():
        raw, cal_prob = _stage_probabilities(valid, int(stage), models_dir)
        holdout = meta.get("holdout")
        source = "mlflow"
        if holdout is None:
            holdout = holdout_metrics(y, raw, meta["method"])
            source = "recomputed on validation data"
        resolved[stage] = {
            "stage": meta["stage"],
            "method": meta["method"],
            "brier_before": float(holdout["brier_before"]),
            "ece_before": float(holdout["ece_before"]),
            "brier_after": float(holdout["brier_after"]),
            "ece_after": float(holdout["ece_after"]),
            "base_rate": float(holdout["base_rate"]),
            "n_rows": int(holdout["n_rows"]),
            "slice_label": str(holdout["slice_label"]),
            "source": source,
            "in_sample": in_sample_metrics(y, raw, cal_prob),
        }
    return resolved


def _period_entry(df: pd.DataFrame) -> dict[str, Any]:
    ts = pd.to_datetime(df["order_purchase_timestamp"])
    return {
        "rows": int(len(df)),
        "first_purchase": ts.min().strftime("%Y-%m-%d"),
        "last_purchase": ts.max().strftime("%Y-%m-%d"),
        "late_rate": float(df["late"].mean()),
    }


def compute_period_stats(features_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Return row count, date range, and late rate per time_split part."""
    train, valid, test = time_split(features_df)
    return {
        "train": _period_entry(train),
        "valid": _period_entry(valid),
        "test": _period_entry(test),
    }


def compute_state_aggregates(
    features_df: pd.DataFrame,
    min_orders: int = _MIN_STATE_ORDERS,
) -> list[dict[str, Any]]:
    """Return descriptive late rate and order counts by customer state."""
    grouped = (
        features_df.groupby("customer_state", observed=True)["late"]
        .agg(orders="size", late_rate="mean")
        .reset_index()
    )
    filtered = grouped[grouped["orders"] >= min_orders].sort_values(
        "late_rate", ascending=False
    )
    return [
        {
            "state": str(row["customer_state"]),
            "orders": int(row["orders"]),
            "late_rate": float(row["late_rate"]),
        }
        for _, row in filtered.iterrows()
    ]


def compute_month_aggregates(features_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Return descriptive late rate and order counts by purchase month (1..12)."""
    grouped = (
        features_df.groupby("purchase_month", observed=True)["late"]
        .agg(orders="size", late_rate="mean")
        .reset_index()
        .sort_values("purchase_month")
    )
    return [
        {
            "month": int(row["purchase_month"]),
            "orders": int(row["orders"]),
            "late_rate": float(row["late_rate"]),
        }
        for _, row in grouped.iterrows()
    ]


def build_limits_statements(
    model_rows: list[dict[str, Any]],
    periods: dict[str, dict[str, Any]],
    costs: dict[str, Any],
) -> list[str]:
    """Generate plain-language limit statements solely from computed values."""
    by_key = {r["key"]: r for r in model_rows}
    statements: list[str] = []

    if "lgbm_stage1" in by_key and "logreg_stage1" in by_key:
        lgbm_pr = by_key["lgbm_stage1"]["test"]["pr_auc"]
        lr_pr = by_key["logreg_stage1"]["test"]["pr_auc"]
        diff = lgbm_pr - lr_pr
        statements.append(
            f"Stage 1 LightGBM adds {diff:.3f} PR-AUC over logistic regression on the "
            f"held-out test period ({lgbm_pr:.3f} vs {lr_pr:.3f})."
        )

    tr, va, te = periods["train"], periods["valid"], periods["test"]
    statements.append(
        f"The observed late rate shifted over time: {format_pct(tr['late_rate'])} in "
        f"train, {format_pct(va['late_rate'])} in validation, and "
        f"{format_pct(te['late_rate'])} in test."
    )

    fa = float(costs["cost_false_alarm"])
    ml = float(costs["cost_missed_late"])
    statements.append(
        f"Risk-band cutoffs come from assumed costs ({fa:.0f}:{ml:.0f} false alarm to "
        f"missed late) and were set in-sample on validation data ({va['rows']:,} orders)."
    )

    statements.append(
        f"Data covers historical Brazilian e-commerce orders from "
        f"{tr['first_purchase']} to {te['last_purchase']}; scores are predicted risk "
        "and not live carrier tracking."
    )

    statements.append(
        "Route distance is computed from city-level centroids with a state-average "
        "fallback, not street-level addresses."
    )
    return statements


def build_summary(
    *,
    results_path: Path = RESULTS_PATH,
    thresholds_path: Path = THRESHOLDS_PATH,
    features_path: Path = FEATURES_PATH,
    mlflow_dir: Path = MLFLOW_DIR,
    experiment_name: str = EXPERIMENT_NAME,
    models_dir=None,
) -> dict[str, Any]:
    """Assemble the complete model summary dictionary without scoring test."""
    results_file = _require_file(Path(results_path), "results")
    thresholds_file = _require_file(Path(thresholds_path), "thresholds")
    features_file = _require_file(Path(features_path), "features")
    tracking_uri = _read_mlflow_uri(Path(mlflow_dir))

    results = json.loads(results_file.read_text(encoding="utf-8"))
    thresholds = json.loads(thresholds_file.read_text(encoding="utf-8"))
    calibration = resolve_calibration(
        extract_calibration(tracking_uri, experiment_name=experiment_name),
        features_file,
        models_dir=models_dir,
    )

    features_df = pd.read_csv(
        features_file,
        usecols=["order_id", "order_purchase_timestamp", "late", "customer_state", "purchase_month"],
    )

    model_rows = build_model_table(results)
    monthly_lift = build_monthly_lift(results)
    periods = compute_period_stats(features_df)
    by_state = compute_state_aggregates(features_df)
    by_month = compute_month_aggregates(features_df)

    costs = {
        "cost_false_alarm": float(thresholds["cost_false_alarm"]),
        "cost_missed_late": float(thresholds["cost_missed_late"]),
        "note": str(
            thresholds.get(
                "note",
                "costs are assumptions in arbitrary units; only their ratio matters",
            )
        ),
    }

    bands = {}
    for stage, vals in thresholds.get("stages", {}).items():
        med = float(vals["medium_cutoff"])
        high = float(vals["high_cutoff"])
        bands[str(stage)] = {
            "medium_cutoff": med,
            "high_cutoff": high,
            **format_cutoff_pair(med, high),
        }

    return {
        "models": model_rows,
        "monthly_lift": monthly_lift,
        "calibration": calibration,
        "bands": bands,
        "costs": costs,
        "periods": periods,
        "descriptive": {
            "min_state_orders": _MIN_STATE_ORDERS,
            "by_state": by_state,
            "by_month": by_month,
        },
        "limits": build_limits_statements(model_rows, periods, costs),
    }


def write_summary(
    summary: dict[str, Any],
    path: Path = SUMMARY_PATH,
    *,
    force: bool = False,
) -> Path:
    """Write ``summary`` JSON, refusing to overwrite unless ``force=True``."""
    out = Path(path)
    if out.exists() and not force:
        raise FileExistsError(
            f"{out} already exists. Re-run with --force to overwrite."
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build reports/model_summary.json for the Model tab."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing summary file.",
    )
    args = parser.parse_args(argv)
    if SUMMARY_PATH.exists() and not args.force:
        raise FileExistsError(
            f"{SUMMARY_PATH} already exists. Re-run with --force to overwrite."
        )
    summary = build_summary()
    out = write_summary(summary, SUMMARY_PATH, force=args.force)
    print(f"saved {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
