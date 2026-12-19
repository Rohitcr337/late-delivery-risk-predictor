"""Assemble, save and load the order-level feature table (Phase 2)."""

from pathlib import Path

import pandas as pd

from src.config import FEATURES_PATH, STAGE2_FEATURES
from src.features import (
    build_label,
    item_features,
    party_features,
    product_features,
    stage2_features,
    time_features,
)
from src.geo import build_centroids, distance_features, save_lookups

# The modelling table: the label, the purchase time and every Stage 2 input.
TABLE_COLUMNS = ["order_id", "order_purchase_timestamp", "late"] + STAGE2_FEATURES


def build_feature_table(tables, city_centroids, state_centroids):
    """Assemble the modelling table from the raw tables and the lookups.

    Returns ``(table, n_dropped)``. ``table`` has exactly order_id,
    order_purchase_timestamp, late and every STAGE2_FEATURES column, one row
    per order_id. ``n_dropped`` is the number of labelled orders dropped for
    having no items (they cannot be scored).
    """
    orders = tables["orders"]
    order_items = tables["order_items"]

    labelled = build_label(orders)
    items = item_features(order_items)
    has_items = labelled["order_id"].isin(items["order_id"])
    n_dropped = int((~has_items).sum())
    table = labelled.loc[has_items].copy()

    table = table.merge(items, on="order_id", how="left")
    table = table.merge(
        product_features(
            order_items, tables["products"], tables["category_translation"]
        ),
        on="order_id",
        how="left",
    )
    table = table.merge(
        party_features(
            orders,
            order_items,
            tables["customers"],
            tables["sellers"],
            tables["order_payments"],
        ),
        on="order_id",
        how="left",
    )
    table = table.merge(
        distance_features(
            orders,
            order_items,
            tables["customers"],
            tables["sellers"],
            city_centroids,
            state_centroids,
        ),
        on="order_id",
        how="left",
    )
    table = table.merge(time_features(orders, order_items), on="order_id", how="left")
    table = table.merge(stage2_features(orders), on="order_id", how="left")

    return table[TABLE_COLUMNS], n_dropped


def save_table(table, path=FEATURES_PATH):
    """Write the feature table to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def load_table(path=FEATURES_PATH):
    """Read the feature table, parsing the purchase timestamp as a datetime."""
    return pd.read_csv(path, parse_dates=["order_purchase_timestamp"])


def main():
    """Build the lookups and the feature table from the raw tables and save them."""
    from src.data import load_all

    tables = load_all()
    city_centroids, state_centroids = build_centroids(
        tables["geolocation"], tables["customers"], tables["sellers"]
    )
    save_lookups(city_centroids, state_centroids)

    table, n_dropped = build_feature_table(tables, city_centroids, state_centroids)
    save_table(table)

    print(f"rows: {len(table)}")
    print(f"labelled orders dropped (no items): {n_dropped}")
    print(f"late rate: {table['late'].mean():.4f}")
    print("empty values per column:")
    print(table[STAGE2_FEATURES].isna().sum().to_string())
    print(f"carrier_days negative: {int((table['carrier_days'] < 0).sum())}")
    print(f"approve_hours negative: {int((table['approve_hours'] < 0).sum())}")
    print(f"median carrier_days: {table['carrier_days'].median():.4f}")
    print(f"median approve_hours: {table['approve_hours'].median():.4f}")


if __name__ == "__main__":
    main()
