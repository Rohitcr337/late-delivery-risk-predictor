"""City and state geography: centroid lookups and order-level distance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    BRAZIL_LAT_MAX,
    BRAZIL_LAT_MIN,
    BRAZIL_LON_MAX,
    BRAZIL_LON_MIN,
    CITY_CENTROIDS_PATH,
    KEEP_TOP_CUSTOMER_CITIES,
    STATE_CENTROIDS_PATH,
)

EARTH_RADIUS_KM = 6371.0

# Output columns of distance_features, in order.
DISTANCE_FEATURE_COLUMNS = ["order_id", "dist_km", "same_city", "same_state"]

_ZIP_IN_GEO = "geolocation_zip_code_prefix"


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between points, vectorised.

    Accepts scalars or arrays/Series and uses an Earth radius of 6371 km.
    """
    lat1, lon1, lat2, lon2 = (
        np.radians(lat1),
        np.radians(lon1),
        np.radians(lat2),
        np.radians(lon2),
    )
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _zip_centroids(geolocation):
    """Mean latitude/longitude per zip prefix, keeping only points in Brazil."""
    geo = geolocation.dropna(subset=[_ZIP_IN_GEO, "geolocation_lat", "geolocation_lng"])
    inside = geo["geolocation_lat"].between(
        BRAZIL_LAT_MIN, BRAZIL_LAT_MAX
    ) & geo["geolocation_lng"].between(BRAZIL_LON_MIN, BRAZIL_LON_MAX)
    geo = geo.loc[inside]
    return (
        geo.groupby(_ZIP_IN_GEO)
        .agg(lat=("geolocation_lat", "mean"), lon=("geolocation_lng", "mean"))
        .reset_index()
    )


def build_centroids(geolocation, customers, sellers, n_top=KEEP_TOP_CUSTOMER_CITIES):
    """Build the city and state centroid lookups.

    Returns ``(city_centroids, state_centroids)`` as dicts mapping
    ``"city|state"`` (or the state code) to ``[lat, lon]``. A city centroid is
    the unweighted mean of the zip-prefix centroids of that (city, state); a
    state centroid is the unweighted mean of the zip-prefix centroids of all
    triples in that state. Only the ``n_top`` customer cities with the most
    customer rows, plus every seller city, are kept in the city lookup.
    """
    zips = _zip_centroids(geolocation)

    cust = customers[
        ["customer_city", "customer_state", "customer_zip_code_prefix"]
    ].rename(
        columns={
            "customer_city": "city",
            "customer_state": "state",
            "customer_zip_code_prefix": "zip",
        }
    )
    sell = sellers[
        ["seller_city", "seller_state", "seller_zip_code_prefix"]
    ].rename(
        columns={
            "seller_city": "city",
            "seller_state": "state",
            "seller_zip_code_prefix": "zip",
        }
    )
    triples = (
        pd.concat([cust, sell], ignore_index=True)
        .drop_duplicates(["city", "state", "zip"])
        .merge(zips, left_on="zip", right_on=_ZIP_IN_GEO, how="inner")
    )

    city_centroids_df = (
        triples.groupby(["city", "state"])
        .agg(lat=("lat", "mean"), lon=("lon", "mean"))
        .reset_index()
    )
    state_centroids_df = (
        triples.groupby("state")
        .agg(lat=("lat", "mean"), lon=("lon", "mean"))
        .reset_index()
    )

    top_customer = (
        customers.groupby(["customer_city", "customer_state"])
        .size()
        .sort_values(ascending=False)
        .head(n_top)
        .reset_index()
    )
    keep = {
        f"{row.customer_city}|{row.customer_state}" for row in top_customer.itertuples()
    }
    keep |= {f"{c}|{s}" for c, s in zip(sellers["seller_city"], sellers["seller_state"])}

    city_key = city_centroids_df["city"] + "|" + city_centroids_df["state"]
    city_centroids_df = city_centroids_df.loc[city_key.isin(keep)]

    city_centroids = {
        f"{row.city}|{row.state}": [float(row.lat), float(row.lon)]
        for row in city_centroids_df.itertuples()
    }
    state_centroids = {
        row.state: [float(row.lat), float(row.lon)]
        for row in state_centroids_df.itertuples()
    }
    return city_centroids, state_centroids


def _write_json(mapping, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping), encoding="utf-8")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_lookups(
    city_centroids,
    state_centroids,
    city_path=CITY_CENTROIDS_PATH,
    state_path=STATE_CENTROIDS_PATH,
):
    """Write the two centroid lookups as JSON."""
    _write_json(city_centroids, city_path)
    _write_json(state_centroids, state_path)


def load_lookups(city_path=CITY_CENTROIDS_PATH, state_path=STATE_CENTROIDS_PATH):
    """Read the two centroid lookups from JSON."""
    return _read_json(city_path), _read_json(state_path)


def _resolve_coords(city, state, city_centroids, state_centroids):
    """Return ``(lat, lon)`` Series for one side: city centroid, else state."""
    city_key = city.fillna("") + "|" + state.fillna("")
    lat = city_key.map({k: v[0] for k, v in city_centroids.items()})
    lon = city_key.map({k: v[1] for k, v in city_centroids.items()})
    state_lat = state.map({k: v[0] for k, v in state_centroids.items()})
    state_lon = state.map({k: v[1] for k, v in state_centroids.items()})
    return lat.fillna(state_lat), lon.fillna(state_lon)


def distance_features(
    orders, order_items, customers, sellers, city_centroids, state_centroids
):
    """Order-level distance and same-city/state flags, one row per order_id.

    Returns order_id, dist_km, same_city, same_state. The seller is the seller
    of the first item (lowest order_item_id); the customer comes from
    customers through orders.customer_id. Each side uses its city centroid,
    falling back to its state centroid when the city is not in the lookup.
    dist_km is empty when either side has no coordinates. same_city is 1 only
    when city and state both match; same_state is 1 when the states match;
    both are 0 when either side is unknown.
    """
    base = orders[["order_id", "customer_id"]].merge(
        customers[["customer_id", "customer_city", "customer_state"]].drop_duplicates(
            "customer_id"
        ),
        on="customer_id",
        how="left",
    )

    first_items = (
        order_items.sort_values(["order_id", "order_item_id"])
        .merge(
            sellers[["seller_id", "seller_city", "seller_state"]].drop_duplicates(
                "seller_id"
            ),
            on="seller_id",
            how="left",
        )
        .drop_duplicates("order_id")[["order_id", "seller_city", "seller_state"]]
    )
    base = base.merge(first_items, on="order_id", how="left")

    cust_lat, cust_lon = _resolve_coords(
        base["customer_city"], base["customer_state"], city_centroids, state_centroids
    )
    sell_lat, sell_lon = _resolve_coords(
        base["seller_city"], base["seller_state"], city_centroids, state_centroids
    )

    base["dist_km"] = haversine_km(cust_lat, cust_lon, sell_lat, sell_lon)
    base["same_city"] = (
        (base["customer_city"] == base["seller_city"])
        & (base["customer_state"] == base["seller_state"])
    ).fillna(False).astype(int)
    base["same_state"] = (base["customer_state"] == base["seller_state"]).fillna(
        False
    ).astype(int)

    return base[DISTANCE_FEATURE_COLUMNS]


def distance_for_pair(
    seller_city, seller_state, customer_city, customer_state,
    city_centroids, state_centroids,
):
    """Scalar version of ``distance_features`` for one seller/customer pair.

    Returns ``(dist_km, same_city, same_state)`` with the same rules: each
    side uses its city centroid and falls back to its state centroid; the
    distance is NaN and the flags are 0 when either side has no coordinates.
    """

    def _coords(city, state):
        key = f"{city or ''}|{state or ''}"
        if key in city_centroids:
            return city_centroids[key]
        return state_centroids.get(state or "")

    seller_xy = _coords(seller_city, seller_state)
    customer_xy = _coords(customer_city, customer_state)
    if seller_xy is None or customer_xy is None:
        dist = np.nan
    else:
        dist = float(
            haversine_km(customer_xy[0], customer_xy[1], seller_xy[0], seller_xy[1])
        )

    # pandas semantics: NaN == NaN is False, so require real values on both
    # sides before comparing (missing input arrives as None).
    same_city = int(
        seller_city is not None
        and customer_city is not None
        and seller_city == customer_city
        and seller_state is not None
        and customer_state is not None
        and seller_state == customer_state
    )
    same_state = int(
        seller_state is not None
        and customer_state is not None
        and seller_state == customer_state
    )
    return dist, same_city, same_state


def main():
    """Build the lookups from the raw tables and save them to data/processed/."""
    from src.data import load_all

    tables = load_all()
    geo = tables["geolocation"]
    city_centroids, state_centroids = build_centroids(
        geo, tables["customers"], tables["sellers"]
    )
    save_lookups(city_centroids, state_centroids)

    inside = geo["geolocation_lat"].between(
        BRAZIL_LAT_MIN, BRAZIL_LAT_MAX
    ) & geo["geolocation_lng"].between(BRAZIL_LON_MIN, BRAZIL_LON_MAX)
    print(f"geolocation rows: {len(geo)}")
    print(f"rows dropped by bounding box: {int((~inside).sum())}")
    print(f"zip prefixes with coordinates: {len(_zip_centroids(geo))}")

    cust_counts = tables["customers"].groupby(["customer_city", "customer_state"]).size()
    kept_customer_cities = min(KEEP_TOP_CUSTOMER_CITIES, len(cust_counts))
    seller_cities = tables["sellers"].drop_duplicates(["seller_city", "seller_state"])
    print(f"kept customer cities: {kept_customer_cities}")
    print(f"seller cities: {len(seller_cities)}")
    print(f"city keys in lookup: {len(city_centroids)}")
    print(f"states with a centroid: {len(state_centroids)}")

    orders = tables["orders"]
    cust = orders[["order_id", "customer_id"]].merge(
        tables["customers"][
            ["customer_id", "customer_city", "customer_state"]
        ].drop_duplicates("customer_id"),
        on="customer_id",
        how="left",
    )
    cust_key = cust["customer_city"].fillna("") + "|" + cust["customer_state"].fillna("")
    print(f"share of orders with customer city in lookup: {cust_key.isin(city_centroids).mean():.4f}")

    first_items = (
        tables["order_items"]
        .sort_values(["order_id", "order_item_id"])
        .merge(
            tables["sellers"][["seller_id", "seller_city", "seller_state"]].drop_duplicates(
                "seller_id"
            ),
            on="seller_id",
            how="left",
        )
        .drop_duplicates("order_id")[["order_id", "seller_city", "seller_state"]]
    )
    sell_key = first_items["seller_city"].fillna("") + "|" + first_items["seller_state"].fillna("")
    print(f"share of orders with seller city in lookup: {sell_key.isin(city_centroids).mean():.4f}")

    dist = distance_features(
        orders,
        tables["order_items"],
        tables["customers"],
        tables["sellers"],
        city_centroids,
        state_centroids,
    )
    print(
        "dist_km min/median/max: "
        f"{dist['dist_km'].min():.2f} / {dist['dist_km'].median():.2f} / {dist['dist_km'].max():.2f}"
    )
    print(f"dist_km empty: {int(dist['dist_km'].isna().sum())}")
    print(f"same_city share: {dist['same_city'].mean():.4f}")
    print(f"same_state share: {dist['same_state'].mean():.4f}")


if __name__ == "__main__":
    main()
