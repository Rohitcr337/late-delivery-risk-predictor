"""Input limits learned from the train part, saved as JSON.

Ranges for the raw numeric inputs (widened by LIMIT_MARGIN), the allowed
values seen in train for the categorical inputs, and a state -> cities map
built from the city centroid keys. Used by the API to reject out-of-range
orders before scoring.
"""

import json
from pathlib import Path

import pandas as pd

from src.config import LIMITS_PATH, LIMIT_MARGIN

# Raw numeric inputs that get a min/max range (derived features like
# dist_km and the calendar fields are excluded on purpose).
LIMITED_NUMERIC = [
    "est_days",
    "n_items",
    "n_sellers",
    "total_price",
    "total_freight",
    "total_weight_g",
    "total_volume_cm3",
    "mean_photos",
    "installments",
    "ship_limit_days",
    # Stage 2-only inputs: checked only when present (Stage 2 orders).
    "carrier_days",
    "approve_hours",
]

LIMITED_CATEGORICAL = ["category", "seller_state", "customer_state", "payment_type"]

_STATE_CITY_SEPARATOR = "|"


def _widened_range(series):
    """(min, max) widened by LIMIT_MARGIN of the range, floor at 0."""
    lo = float(series.min())
    hi = float(series.max())
    span = hi - lo
    return max(0.0, lo - LIMIT_MARGIN * span), hi + LIMIT_MARGIN * span


def build_limits(train, city_centroids):
    """Build the limits dict from the train part and city centroids."""
    ranges = {}
    for col in LIMITED_NUMERIC:
        if col not in train.columns:
            continue
        values = train[col].dropna()
        if len(values):
            lo, hi = _widened_range(values)
            ranges[col] = {"min": lo, "max": hi}

    allowed = {}
    for col in LIMITED_CATEGORICAL:
        if col not in train.columns:
            continue
        values = sorted(train[col].dropna().unique().tolist())
        allowed[col] = [str(v) for v in values]

    state_codes = set(allowed.get("seller_state", [])) | set(
        allowed.get("customer_state", [])
    )
    for key in city_centroids:
        _city, state = key.rsplit(_STATE_CITY_SEPARATOR, 1)
        state_codes.add(state.upper())

    state_cities = {}
    for key in city_centroids:
        city, state = key.rsplit(_STATE_CITY_SEPARATOR, 1)
        cleaned = city.strip()
        if not cleaned or cleaned.upper() in state_codes or cleaned.isdigit():
            continue
        state_cities.setdefault(state, set()).add(city)
    state_cities = {s: sorted(c) for s, c in state_cities.items()}

    return {"ranges": ranges, "allowed": allowed, "state_cities": state_cities}


def save_limits(limits, path=LIMITS_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(limits, indent=2), encoding="utf-8")


def load_limits(path=LIMITS_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    """Build limits from train+valid and the saved lookups; write LIMITS_PATH."""
    from src.geo import load_lookups
    from src.train import load_train_valid

    train, valid = load_train_valid()
    pool = pd.concat([train, valid], ignore_index=True)
    city_centroids, _state = load_lookups()
    limits = build_limits(pool, city_centroids)
    save_limits(limits)

    print(f"saved {LIMITS_PATH}")
    print(f"numeric ranges: {len(limits['ranges'])}")
    for col in LIMITED_CATEGORICAL:
        print(f"allowed {col}: {len(limits['allowed'][col])}")
    print(f"states: {len(limits['state_cities'])}")
    print(
        f"cities across states: {sum(len(v) for v in limits['state_cities'].values())}"
    )


if __name__ == "__main__":
    main()
