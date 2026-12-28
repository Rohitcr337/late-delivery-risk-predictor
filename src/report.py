"""Build reports/drift_report.md from existing artifacts only.

Reads the PSI drift table, the one-time test evaluation, the feature table
(descriptive late rates only) and the saved calibrated models for validation
months. Never scores the test part and never fits a model.
"""

import argparse
from pathlib import Path

import pandas as pd

from src.config import (
    FEATURES_PATH,
    PROJECT_ROOT,
    REPORT_PATH,
    RESULTS_PATH,
    STAGE2_FEATURES,
    THRESHOLDS_PATH,
)
from src.split import time_split

_MISSING_HINTS = {
    "drift": "Run python -m src.monitor to create it.",
    "results": "Run python -m src.evaluate to create it.",
    "features": "Run python -m src.build_table to create it.",
    "thresholds": "Run the calibration and threshold step to create it.",
}

_TOP_FEATURES = 3


def _require_file(path: Path, kind: str) -> Path:
    if not path.is_file():
        hint = _MISSING_HINTS.get(kind, "Create the missing input file first.")
        raise FileNotFoundError(f"Missing required file: {path}. {hint}")
    return path


def format_pct(value: float, decimals: int = 1) -> str:
    """Format a 0..1 fraction as a percentage string (e.g. ``9.0%``)."""
    return f"{float(value) * 100.0:.{decimals}f}%"


def drift_status_counts(drift: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Return ``{month: {"stable": n, "watch": n, "shifted": n}}``."""
    out: dict[str, dict[str, int]] = {}
    for month, part in drift.groupby("month", sort=True):
        counts = part["status"].value_counts()
        out[str(month)] = {
            "stable": int(counts.get("stable", 0)),
            "watch": int(counts.get("watch", 0)),
            "shifted": int(counts.get("shifted", 0)),
        }
    return out


def top_drift_features(drift: pd.DataFrame, n: int = _TOP_FEATURES) -> dict[str, list[str]]:
    """Return ``{month: ["feature (psi)", ...]}`` for the highest-PSI features."""
    out: dict[str, list[str]] = {}
    for month, part in drift.groupby("month", sort=True):
        top = part.nlargest(n, "psi")
        out[str(month)] = [
            f"{r['feature']} ({float(r['psi']):.2f})" for _, r in top.iterrows()
        ]
    return out


def month_rows(
    drift: pd.DataFrame,
    actuals: pd.DataFrame,
    predictions: dict[str, float],
) -> list[dict]:
    """One report row per monitored month.

    ``actuals`` has columns ``month, orders, late_rate``; ``predictions`` maps
    month -> mean calibrated probability and only contains validation months.
    """
    counts = drift_status_counts(drift)
    tops = top_drift_features(drift)
    act = {str(r["month"]): r for _, r in actuals.iterrows()}
    rows: list[dict] = []
    for month in sorted(counts):
        a = act.get(month, {})
        c = counts[month]
        pred = predictions.get(month)
        rows.append(
            {
                "month": month,
                "orders": int(a.get("orders", 0)),
                "late_rate": a.get("late_rate"),
                "pred": pred,
                "stable": c["stable"],
                "watch": c["watch"],
                "shifted": c["shifted"],
                "top": "; ".join(tops[month]),
            }
        )
    return rows


def monthly_actuals(features_df: pd.DataFrame) -> pd.DataFrame:
    """Order count and actual late rate per calendar month (descriptive)."""
    df = features_df.copy()
    month = pd.to_datetime(df["order_purchase_timestamp"]).dt.to_period("M").astype(str)
    grouped = (
        df.assign(_month=month)
        .groupby("_month", sort=True)["late"]
        .agg(orders="size", late_rate="mean")
        .reset_index()
        .rename(columns={"_month": "month"})
    )
    return grouped


def monthly_predictions(valid: pd.DataFrame, calibrated) -> dict[str, float]:
    """Mean calibrated Stage 2 probability per month on validation rows only."""
    probs = calibrated.predict_proba(valid[STAGE2_FEATURES])[:, 1]
    month = pd.to_datetime(valid["order_purchase_timestamp"]).dt.to_period("M").astype(str)
    out = pd.Series(probs, index=month).groupby(level=0).mean()
    return {str(k): float(v) for k, v in out.items()}


def _load_validation(features_path: Path) -> pd.DataFrame:
    """Return the validation part with the columns needed for scoring."""
    wanted = set(STAGE2_FEATURES) | {"order_id", "order_purchase_timestamp", "late"}
    df = pd.read_csv(Path(features_path), usecols=lambda c: c in wanted)
    missing = sorted(wanted - set(df.columns))
    if missing:
        raise ValueError(
            f"features table {features_path} is missing column(s): {', '.join(missing)}"
        )
    _train, valid, _test = time_split(df)
    return valid.sort_values("order_purchase_timestamp")


def month_lift_rows(results: dict) -> list[dict]:
    """Monthly lift rows for the two LightGBM stages from the results file."""
    monthly = results.get("monthly", {})
    rows: list[dict] = []
    for key, label in (("lgbm_stage1", "Stage 1"), ("lgbm_stage2", "Stage 2")):
        months = monthly.get(key, {}).get("months", {})
        for month in sorted(months):
            m = months[month]
            rows.append(
                {
                    "stage": label,
                    "month": str(month),
                    "lift": float(m.get("lift", 0.0)),
                    "pr_auc": float(m["pr_auc"]),
                    "base_rate": float(m["base_rate"]),
                }
            )
    return rows


def render_report(
    rows: list[dict],
    lift_rows: list[dict],
    cutoffs: dict,
) -> str:
    """Render the deterministic Markdown report."""
    lines: list[str] = []
    lines.append("# Feature drift report")
    lines.append("")
    lines.append("## How to read this report")
    lines.append("")
    lines.append(
        "Each row is one purchase month after the training period. PSI (Population "
        "Stability Index) compares the month's feature distribution with the "
        "training part: below 0.10 is stable, 0.10 to 0.25 is watch, above 0.25 "
        "is shifted. The top features are the three with the highest PSI that "
        "month."
    )
    lines.append("")
    lines.append(
        "The predicted-probability column is the mean calibrated Stage 2 "
        "probability over the validation orders of that month only; test months "
        "are never scored here. Because the calibrator was fit on all of "
        "validation, this column is in-sample for the calibrator."
    )
    lines.append("")
    med2 = cutoffs.get("2", {}).get("medium_cutoff")
    high2 = cutoffs.get("2", {}).get("high_cutoff")
    if med2 is not None and high2 is not None:
        lines.append(
            f"Risk bands use the Stage 2 cutoffs from validation "
            f"(Medium {format_pct(med2)}, High {format_pct(high2)}); the costs "
            "behind them are assumptions."
        )
        lines.append("")

    lines.append("## Month table")
    lines.append("")
    lines.append(
        "| Month | Orders | Actual late rate | Mean predicted p | "
        "Stable | Watch | Shifted | Top PSI features |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        late = "n/a" if r["late_rate"] is None else format_pct(r["late_rate"])
        pred = (
            "not scored here"
            if r["pred"] is None
            else format_pct(r["pred"])
        )
        lines.append(
            f"| {r['month']} | {r['orders']:,} | {late} | {pred} | "
            f"{r['stable']} | {r['watch']} | {r['shifted']} | {r['top']} |"
        )
    lines.append("")

    lines.append("## Test-month lift (one-time test evaluation)")
    lines.append("")
    if lift_rows:
        lines.append("| Stage | Month | PR-AUC | Base rate | Lift |")
        lines.append("|---|---|---:|---:|---:|")
        for r in lift_rows:
            lines.append(
                f"| {r['stage']} | {r['month']} | {r['pr_auc']:.3f} | "
                f"{format_pct(r['base_rate'])} | {r['lift']:.2f}x |"
            )
    else:
        lines.append("No monthly lift rows in the results file.")
    lines.append("")
    lines.append(
        "These lift values come from the one-time test evaluation and are "
        "copied here unchanged; they are not recomputed by this report."
    )
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- `purchase_month` is shifted in every monitored month by construction "
        "(one calendar month versus all twelve in training) and should be "
        "ignored when reading the drift columns."
    )
    lines.append(
        "- Feature drift is not proof of worse model performance; it shows the "
        "input distribution moved, not that scores became wrong."
    )
    lines.append(
        "- Probabilities calibrated on validation are expected to run high "
        "later in time while the underlying late rate falls; the gap between "
        "the predicted and actual columns is expected, not a bug."
    )
    lines.append(
        "- The predicted-probability column is in-sample for the calibrator "
        "(it was fit on the same validation rows it is scored on)."
    )
    lines.append("")

    lines.append("## What to do")
    lines.append("")
    lines.append(
        "- Re-run `python -m src.monitor` after new data arrives and compare "
        "the shifted-feature counts month over month."
    )
    lines.append(
        "- If operational features (shipping, approval or carrier delays) keep "
        "drifting, plan a recalibration or retrain before trusting the bands."
    )
    lines.append(
        "- Treat the actual late rate column as descriptive context only; it "
        "uses the label and is never an input to the drift math."
    )
    lines.append(
        "- When a month shows many shifted features, check whether the late "
        "rate moved with it before changing anything."
    )
    lines.append("")
    return "\n".join(lines)


def build_report(
    *,
    drift_path: Path,
    results_path: Path = RESULTS_PATH,
    features_path: Path = FEATURES_PATH,
    thresholds_path: Path = THRESHOLDS_PATH,
    models_dir=None,
) -> str:
    """Assemble the Markdown report; ``models_dir`` locates calibrated models."""
    drift_file = _require_file(Path(drift_path), "drift")
    results_file = _require_file(Path(results_path), "results")
    features_file = _require_file(Path(features_path), "features")
    thresholds_file = _require_file(Path(thresholds_path), "thresholds")

    drift = pd.read_csv(drift_file)
    results = _json_load(results_file)
    thresholds = _json_load(thresholds_file)
    features_df = pd.read_csv(
        features_file,
        usecols=["order_purchase_timestamp", "late"],
    )

    import joblib

    from src.train import MODELS_DIR

    models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    calibrated = joblib.load(models_dir / "stage2_calibrated.joblib")
    valid = _load_validation(features_file)

    act = monthly_actuals(features_df)
    preds = monthly_predictions(valid, calibrated)
    rows = month_rows(drift, act, preds)
    lift = month_lift_rows(results)
    cutoffs = {
        str(s): {
            "medium_cutoff": float(v["medium_cutoff"]),
            "high_cutoff": float(v["high_cutoff"]),
        }
        for s, v in thresholds.get("stages", {}).items()
    }
    return render_report(rows, lift, cutoffs)


def _json_load(path: Path):
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build reports/drift_report.md from existing artifacts."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPORT_PATH,
        help="output Markdown path (default: reports/drift_report.md)",
    )
    args = parser.parse_args(argv)

    text = build_report(drift_path=PROJECT_ROOT / "reports" / "feature_drift.csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"saved {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
