"""Feature drift monitoring with the Population Stability Index (PSI).

Compares the training part of the feature table with each later purchase
month, feature by feature. Uses feature columns only: the ``late`` label,
models and scoring are never touched.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURES_PATH,
    MIN_DRIFT_ROWS,
    PSI_BINS,
    PSI_EPSILON,
    PSI_SHIFT,
    PSI_WATCH,
    PROJECT_ROOT,
    STAGE2_FEATURES,
)
from src.split import time_split

DRIFT_PATH = PROJECT_ROOT / "reports" / "feature_drift.csv"

_OTHER = "__other__"
_MISSING = "__missing__"


def _psi_from_counts(reference_counts, current_counts, epsilon=PSI_EPSILON):
    """PSI = sum((cur - ref) * ln(cur / ref)) on floored proportions."""
    ref_total = float(np.sum(reference_counts))
    cur_total = float(np.sum(current_counts))
    if ref_total <= 0:
        raise ValueError("reference sample is empty; cannot compute PSI")
    if cur_total <= 0:
        raise ValueError("current sample is empty; cannot compute PSI")
    ref_p = np.maximum(np.asarray(reference_counts, dtype=float) / ref_total, epsilon)
    cur_p = np.maximum(np.asarray(current_counts, dtype=float) / cur_total, epsilon)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def _require_samples(reference, current, kind):
    ref = pd.Series(reference)
    cur = pd.Series(current)
    if len(ref) == 0:
        raise ValueError(f"{kind}: reference sample is empty")
    if len(cur) == 0:
        raise ValueError(f"{kind}: current sample is empty")
    return ref, cur


def psi_numeric(reference, current, bins=PSI_BINS, epsilon=PSI_EPSILON):
    """PSI between two numeric samples using reference quantile bins.

    Bin edges are the unique quantiles of the reference; values outside the
    reference range fall into the outer bins and missing values form their
    own bucket. Proportions are floored at ``epsilon`` before the sum.
    """
    ref, cur = _require_samples(reference, current, "psi_numeric")
    ref_vals = pd.to_numeric(ref, errors="coerce").dropna().to_numpy()
    if len(ref_vals) == 0:
        raise ValueError("psi_numeric: reference has no non-missing values")
    cur_num = pd.to_numeric(cur, errors="coerce")

    edges = np.unique(np.quantile(ref_vals, np.linspace(0.0, 1.0, int(bins) + 1)))
    n_bins = max(len(edges) - 1, 1)

    def _bin_idx(values):
        if len(edges) == 1:
            return np.zeros(len(values), dtype=int)
        idx = np.searchsorted(edges, values, side="right") - 1
        return np.clip(idx, 0, len(edges) - 2)

    ref_idx = _bin_idx(ref_vals)
    cur_filled = cur_num.dropna().to_numpy()
    cur_idx = _bin_idx(cur_filled)

    ref_counts = np.bincount(ref_idx, minlength=n_bins).astype(float)
    cur_counts = np.bincount(cur_idx, minlength=n_bins).astype(float)
    ref_counts = np.append(ref_counts, float(ref.isna().sum()))
    cur_counts = np.append(cur_counts, float(cur_num.isna().sum()))
    return _psi_from_counts(ref_counts, cur_counts, epsilon)


def psi_categorical(reference, current, epsilon=PSI_EPSILON):
    """PSI between two categorical samples.

    Categories are the distinct non-missing values of the reference plus an
    ``other`` bucket for unseen current values and a missing bucket.
    Proportions are floored at ``epsilon`` before the sum.
    """
    ref, cur = _require_samples(reference, current, "psi_categorical")
    ref_valid = ref.dropna()
    categories = list(pd.unique(ref_valid))
    n_cat = len(categories)
    position = {c: i for i, c in enumerate(categories)}

    ref_pos = ref_valid.map(position).astype(int).to_numpy()
    ref_counts = np.bincount(ref_pos, minlength=n_cat).astype(float)
    ref_counts = np.append(ref_counts, [0.0, float(ref.isna().sum())])

    cur_pos = cur.map(position)
    cur_seen = cur_pos.notna().to_numpy()
    cur_is_na = cur.isna().to_numpy()
    cur_counts = np.bincount(
        cur_pos[cur_seen].astype(int).to_numpy(), minlength=n_cat
    ).astype(float)
    cur_counts = np.append(
        cur_counts,
        [float((~cur_seen & ~cur_is_na).sum()), float(cur_is_na.sum())],
    )
    return _psi_from_counts(ref_counts, cur_counts, epsilon)


def feature_psi(reference, current, feature, epsilon=PSI_EPSILON):
    """Dispatch to the numeric or categorical PSI for one feature."""
    if feature in CATEGORICAL_FEATURES:
        return psi_categorical(reference, current, epsilon=epsilon)
    return psi_numeric(reference, current, epsilon=epsilon)


def drift_status(value, watch=PSI_WATCH, shift=PSI_SHIFT):
    """Map a PSI value to stable / watch / shifted at the thresholds."""
    if value < watch:
        return "stable"
    if value <= shift:
        return "watch"
    return "shifted"


def _month_key(ts):
    return ts.dt.to_period("M").astype(str)


def _later_mask(table, reference):
    """Boolean mask for the rows later than the reference part."""
    ts = pd.to_datetime(table["order_purchase_timestamp"])
    if isinstance(reference, pd.DataFrame):
        ref_ts = pd.to_datetime(reference["order_purchase_timestamp"])
        if len(ref_ts) == 0:
            raise ValueError("reference part is empty")
        return (ts > ref_ts.max()).to_numpy()
    arr = np.asarray(reference)
    if arr.dtype != bool:
        raise TypeError(
            "reference must be a DataFrame (reference part) or a boolean mask"
        )
    if len(arr) != len(table):
        raise ValueError("reference mask length does not match the table")
    return ~arr.astype(bool)


def monthly_drift(
    table,
    reference,
    features,
    min_rows=MIN_DRIFT_ROWS,
    epsilon=PSI_EPSILON,
):
    """PSI of every feature between the reference part and each later month.

    ``reference`` is either the reference-part DataFrame (e.g. the train part
    from ``time_split``) or a boolean mask over ``table``. Rows later than the
    reference are grouped by purchase month; months with fewer than
    ``min_rows`` rows are skipped and listed in ``result.attrs["skipped_months"]``.
    Returns one row per (month, feature) with columns
    ``month, feature, psi, status, rows``. Never reads the ``late`` label.
    """
    features = [str(f) for f in features]
    if "late" in features:
        raise ValueError("drift monitoring uses features only; 'late' is not allowed")

    needed = {"order_purchase_timestamp", "order_id", *features}
    missing_cols = sorted(needed - set(table.columns))
    if missing_cols:
        raise ValueError(
            f"table is missing column(s) needed for drift: {', '.join(missing_cols)}"
        )

    later = _later_mask(table, reference)
    later_df = table.loc[later].copy()
    if len(later_df) == 0:
        raise ValueError("no rows later than the reference part to compare")

    if isinstance(reference, pd.DataFrame):
        ref_df = reference
    else:
        ref_df = table.loc[np.asarray(reference).astype(bool)]
    if len(ref_df) == 0:
        raise ValueError("reference part is empty")

    ts = pd.to_datetime(later_df["order_purchase_timestamp"])
    later_df = later_df.assign(_month=_month_key(ts))

    rows: list[dict] = []
    skipped: list[str] = []
    for month in sorted(later_df["_month"].unique()):
        month_df = later_df[later_df["_month"] == month]
        if len(month_df) < min_rows:
            skipped.append(str(month))
            continue
        for feature in features:
            value = feature_psi(
                ref_df[feature], month_df[feature], feature, epsilon=epsilon
            )
            rows.append(
                {
                    "month": str(month),
                    "feature": feature,
                    "psi": float(value),
                    "status": drift_status(value),
                    "rows": int(len(month_df)),
                }
            )

    result = pd.DataFrame(rows, columns=["month", "feature", "psi", "status", "rows"])
    result.attrs["skipped_months"] = skipped
    return result


def _print_report(drift: pd.DataFrame) -> None:
    for month in sorted(drift["month"].unique()):
        part = drift[drift["month"] == month]
        counts = part["status"].value_counts()
        top = part.nlargest(5, "psi")[["feature", "psi", "status"]]
        print(
            f"{month}: rows={int(part['rows'].iloc[0])} "
            f"stable={int(counts.get('stable', 0))} "
            f"watch={int(counts.get('watch', 0))} "
            f"shifted={int(counts.get('shifted', 0))}"
        )
        for _, r in top.iterrows():
            print(f"    {r['feature']}: PSI {r['psi']:.4f} ({r['status']})")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compute monthly feature drift (PSI) vs the train part."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DRIFT_PATH,
        help="output CSV path (default: reports/feature_drift.csv)",
    )
    args = parser.parse_args(argv)

    usecols = ["order_id", "order_purchase_timestamp", *STAGE2_FEATURES]
    table = pd.read_csv(FEATURES_PATH, usecols=usecols)
    train, _valid, _test = time_split(table)
    drift = monthly_drift(table, train, STAGE2_FEATURES)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    drift.to_csv(args.out, index=False)
    print(f"saved {args.out} ({len(drift)} rows)")
    skipped = drift.attrs.get("skipped_months", [])
    if skipped:
        print(f"skipped months with fewer than {MIN_DRIFT_ROWS} rows: {', '.join(skipped)}")
    _print_report(drift)


if __name__ == "__main__":
    main()
