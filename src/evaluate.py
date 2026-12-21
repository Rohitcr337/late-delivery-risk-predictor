"""Final evaluation on the held-out test part.

This module is the only place the test rows are scored. It refuses to run
twice (unless forced) so the test set is not examined repeatedly.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.build_table import load_table
from src.config import (
    FEATURES_PATH,
    GEOLOGY_FEATURES,
    MIN_MONTH_ROWS,
    RESULTS_PATH,
    STAGE1_FEATURES,
    STAGE2_FEATURES,
)
from src.metrics import evaluate
from src.split import time_split
from src.train import _build_pipeline, features_for_stage

MODEL_SPECS = [
    ("logreg", 1),
    ("lgbm", 1),
    ("logreg", 2),
    ("lgbm", 2),
]

ABLATION_FEATURES = {
    "est_days_only": ["est_days"],
    "geography_only": GEOLOGY_FEATURES,
}


def lift(metrics):
    """PR-AUC divided by the base rate (1.0 = no better than guessing)."""
    return metrics["pr_auc"] / metrics["base_rate"]


def _with_lift(metrics):
    return {**metrics, "lift": lift(metrics)}


def monthly_metrics(test, y_score, min_rows=MIN_MONTH_ROWS):
    """evaluate() per purchase month of the test part.

    Only months with at least ``min_rows`` rows and both classes are scored;
    every other month is listed in ``skipped`` with the reason.
    Returns ``(months, skipped)``.
    """
    df = test.assign(
        _month=test["order_purchase_timestamp"].dt.to_period("M").astype(str),
        _score=y_score,
    )
    months = {}
    skipped = []
    for month, group in df.groupby("_month", sort=True):
        y = group["late"]
        if len(group) < min_rows:
            skipped.append(
                {"month": month, "reason": f"only {len(group)} rows (< {min_rows})"}
            )
            continue
        if y.nunique() < 2:
            skipped.append({"month": month, "reason": "single class (all same label)"})
            continue
        months[month] = _with_lift(evaluate(y, group["_score"]))
    return months, skipped


def _part_summary(part):
    ts = part["order_purchase_timestamp"]
    return {
        "rows": int(len(part)),
        "first_purchase": str(ts.min().date()),
        "last_purchase": str(ts.max().date()),
        "late_rate": float(part["late"].mean()),
    }


def _fit_predict(model_name, features, train, valid, test):
    """Fit on train only; return scores on valid and test."""
    model = _build_pipeline(model_name, features)
    model.fit(train[features], train["late"])
    return (
        model.predict_proba(valid[features])[:, 1],
        model.predict_proba(test[features])[:, 1],
    )


def run_evaluation(table, results_path=RESULTS_PATH, force=False):
    """Score all four models plus ablations and write the JSON report.

    Raises FileExistsError if ``results_path`` exists and ``force`` is False.
    Returns the results dict.
    """
    results_path = Path(results_path)
    if results_path.exists() and not force:
        raise FileExistsError(
            f"{results_path} already exists; the test set is scored only once. "
            "Pass --force to overwrite deliberately."
        )

    train, valid, test = time_split(table)
    results = {
        "parts": {
            "train": _part_summary(train),
            "valid": _part_summary(valid),
            "test": _part_summary(test),
        },
        "models": {},
        "monthly": {},
        "ablations": {},
    }

    lgbm_test_scores = {}
    for model_name, stage in MODEL_SPECS:
        features = features_for_stage(stage)
        valid_scores, test_scores = _fit_predict(
            model_name, features, train, valid, test
        )
        key = f"{model_name}_stage{stage}"
        results["models"][key] = {
            "valid": _with_lift(evaluate(valid["late"], valid_scores)),
            "test": _with_lift(evaluate(test["late"], test_scores)),
        }
        if model_name == "lgbm":
            lgbm_test_scores[key] = test_scores
            months, skipped = monthly_metrics(test, test_scores)
            results["monthly"][key] = {"months": months, "skipped": skipped}

    for ablation_name, features in ABLATION_FEATURES.items():
        _, test_scores = _fit_predict("lgbm", features, train, valid, test)
        results["ablations"][ablation_name] = _with_lift(
            evaluate(test["late"], test_scores)
        )

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Score the held-out test part once and write the report."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing results file",
    )
    args = parser.parse_args(argv)

    try:
        results = run_evaluation(load_table(FEATURES_PATH), force=args.force)
    except FileExistsError as exc:
        print(exc)
        return 1

    print(f"parts: {results['parts']}")
    for key, model in results["models"].items():
        print(f"{key}: valid pr_auc={model['valid']['pr_auc']:.4f} "
              f"test pr_auc={model['test']['pr_auc']:.4f}")
    print(f"results written to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
