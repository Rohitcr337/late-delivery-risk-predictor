import pandas as pd
import pytest

from src.geo import (
    build_centroids,
    distance_features,
    haversine_km,
    load_lookups,
    save_lookups,
)

GEO_COLS = [
    "geolocation_zip_code_prefix",
    "geolocation_lat",
    "geolocation_lng",
]
CUSTOMER_COLS = [
    "customer_id",
    "customer_city",
    "customer_state",
    "customer_zip_code_prefix",
]
SELLER_COLS = ["seller_id", "seller_city", "seller_state", "seller_zip_code_prefix"]

SAO_PAULO = (-23.5505, -46.6333)
RIO = (-22.9068, -43.1729)


def test_haversine_sao_paulo_to_rio():
    dist = haversine_km(*SAO_PAULO, *RIO)
    assert 350.0 <= dist <= 370.0


def test_haversine_identical_points_is_zero():
    assert haversine_km(-23.5505, -46.6333, -23.5505, -46.6333) == pytest.approx(0.0)


def test_haversine_is_vectorised():
    lats = [SAO_PAULO[0], RIO[0]]
    lons = [SAO_PAULO[1], RIO[1]]
    result = haversine_km(lats, lons, RIO[0], RIO[1])
    assert result[1] == pytest.approx(0.0)
    assert 350.0 <= result[0] <= 370.0


def _geo_frame(rows):
    return pd.DataFrame(rows, columns=GEO_COLS)


def test_build_centroids_drops_points_outside_the_box():
    geolocation = _geo_frame(
        [
            [100, -10.0, -50.0],  # inside
            [200, 10.0, -50.0],  # latitude above the box
            [300, -10.0, -80.0],  # longitude left of the box
        ]
    )
    customers = pd.DataFrame(
        [
            ["c1", "citya", "SP", 100],
            ["c2", "cityb", "SP", 200],
            ["c3", "cityc", "RJ", 300],
        ],
        columns=CUSTOMER_COLS,
    )
    sellers = pd.DataFrame([["s1", "citya", "SP", 100]], columns=SELLER_COLS)

    city_centroids, state_centroids = build_centroids(
        geolocation, customers, sellers, n_top=500
    )

    # only the zip prefix inside the box has coordinates
    assert "citya|SP" in city_centroids
    assert "cityb|SP" not in city_centroids
    assert "cityc|RJ" not in city_centroids
    assert "SP" in state_centroids
    assert "RJ" not in state_centroids


def test_build_centroids_averages_zip_prefixes():
    geolocation = _geo_frame(
        [
            [100, -10.0, -50.0],
            [100, -12.0, -52.0],
        ]
    )
    customers = pd.DataFrame(
        [["c1", "citya", "SP", 100]], columns=CUSTOMER_COLS
    )
    sellers = pd.DataFrame([["s1", "citya", "SP", 100]], columns=SELLER_COLS)

    city_centroids, state_centroids = build_centroids(
        geolocation, customers, sellers, n_top=1
    )

    # mean of (-10, -50) and (-12, -52)
    assert city_centroids["citya|SP"] == pytest.approx([-11.0, -51.0])
    assert state_centroids["SP"] == pytest.approx([-11.0, -51.0])


def test_build_centroids_keeps_top_customer_cities_and_all_sellers():
    geolocation = _geo_frame(
        [
            [10, -1.0, -50.0],
            [20, -2.0, -51.0],
            [30, -3.0, -52.0],
            [40, -4.0, -53.0],
        ]
    )
    customers = pd.DataFrame(
        [
            ["c1", "citya", "SP", 10],
            ["c2", "citya", "SP", 10],
            ["c3", "citya", "SP", 10],
            ["c4", "cityb", "SP", 20],
            ["c5", "cityb", "SP", 20],
            ["c6", "cityc", "RJ", 30],
        ],
        columns=CUSTOMER_COLS,
    )
    sellers = pd.DataFrame([["s1", "cityd", "SP", 40]], columns=SELLER_COLS)

    city_centroids, _ = build_centroids(geolocation, customers, sellers, n_top=2)

    # top 2 customer cities (citya 3 rows, cityb 2 rows) plus the seller city
    assert set(city_centroids) == {"citya|SP", "cityb|SP", "cityd|SP"}
    assert "cityc|RJ" not in city_centroids


def test_distance_features_falls_back_to_state_centroid():
    orders = pd.DataFrame(
        [["o1", "c1"]], columns=["order_id", "customer_id"]
    )
    customers = pd.DataFrame(
        [["c1", "unknowncity", "RJ"]], columns=["customer_id", "customer_city", "customer_state"]
    )
    sellers = pd.DataFrame(
        [["s1", "cityd", "SP"]], columns=["seller_id", "seller_city", "seller_state"]
    )
    order_items = pd.DataFrame(
        [["o1", 1, "s1"]], columns=["order_id", "order_item_id", "seller_id"]
    )
    city_centroids = {"cityd|SP": [-11.0, -51.0]}
    state_centroids = {"RJ": [-22.0, -43.0], "SP": [-11.0, -51.0]}

    result = distance_features(
        orders, order_items, customers, sellers, city_centroids, state_centroids
    ).set_index("order_id")

    expected = haversine_km(-22.0, -43.0, -11.0, -51.0)
    assert result.loc["o1", "dist_km"] == pytest.approx(expected)
    assert result.loc["o1", "same_city"] == 0
    assert result.loc["o1", "same_state"] == 0


def _distance_frames():
    orders = pd.DataFrame(
        [
            ["o1", "c1"],
            ["o2", "c2"],
            ["o3", "c1"],
            ["o4", "c2"],
        ],
        columns=["order_id", "customer_id"],
    )
    customers = pd.DataFrame(
        [
            ["c1", "citya", "SP"],
            ["c2", "citya", "SP"],
        ],
        columns=["customer_id", "customer_city", "customer_state"],
    )
    sellers = pd.DataFrame(
        [
            ["s1", "citya", "SP"],
            ["s2", "cityd", "SP"],
        ],
        columns=["seller_id", "seller_city", "seller_state"],
    )
    # first item decides the seller: o1 -> s1 (same city), o2 -> s2 (same state)
    order_items = pd.DataFrame(
        [
            ["o1", 1, "s1"],
            ["o2", 2, "s1"],
            ["o2", 1, "s2"],
        ],
        columns=["order_id", "order_item_id", "seller_id"],
    )
    return orders, order_items, customers, sellers


def test_distance_features_flags():
    orders, order_items, customers, sellers = _distance_frames()
    city_centroids = {"citya|SP": [-10.0, -50.0], "cityd|SP": [-11.0, -51.0]}
    state_centroids = {"SP": [-10.5, -50.5]}

    result = distance_features(
        orders, order_items, customers, sellers, city_centroids, state_centroids
    ).set_index("order_id")

    assert list(result.columns) == ["dist_km", "same_city", "same_state"]
    assert result.loc["o1", "dist_km"] == pytest.approx(0.0)
    assert result.loc["o1", "same_city"] == 1
    assert result.loc["o1", "same_state"] == 1
    # o2 seller is the first item (lowest order_item_id -> s2, cityd)
    assert result.loc["o2", "same_city"] == 0
    assert result.loc["o2", "same_state"] == 1
    assert result.loc["o2", "dist_km"] == pytest.approx(
        haversine_km(-10.0, -50.0, -11.0, -51.0)
    )


def test_distance_features_order_without_items():
    orders, _, customers, sellers = _distance_frames()
    order_items = pd.DataFrame(
        [["o1", 1, "s1"]], columns=["order_id", "order_item_id", "seller_id"]
    )
    city_centroids = {"citya|SP": [-10.0, -50.0]}
    state_centroids = {"SP": [-10.5, -50.5]}

    result = distance_features(
        orders, order_items, customers, sellers, city_centroids, state_centroids
    ).set_index("order_id")

    assert pd.isna(result.loc["o3", "dist_km"])
    assert result.loc["o3", "same_city"] == 0
    assert result.loc["o3", "same_state"] == 0


def test_save_and_load_lookups_round_trip(tmp_path):
    city_centroids = {"sao paulo|SP": [-23.5, -46.6]}
    state_centroids = {"SP": [-23.0, -46.0]}
    city_path = tmp_path / "city.json"
    state_path = tmp_path / "state.json"

    save_lookups(city_centroids, state_centroids, city_path, state_path)
    loaded_city, loaded_state = load_lookups(city_path, state_path)

    assert loaded_city == city_centroids
    assert loaded_state == state_centroids


def test_distance_for_pair_matches_distance_features():
    from src.geo import distance_for_pair

    orders, order_items, customers, sellers = _distance_frames()
    city_centroids = {"citya|SP": [-10.0, -50.0], "cityd|SP": [-11.0, -51.0]}
    state_centroids = {"SP": [-10.5, -50.5]}

    result = distance_features(
        orders, order_items, customers, sellers, city_centroids, state_centroids
    ).set_index("order_id")

    # (seller_city, seller_state, customer_city, customer_state) per order
    pairs = {
        "o1": ("citya", "SP", "citya", "SP"),   # same city -> s1
        "o2": ("cityd", "SP", "citya", "SP"),   # first item -> s2 cityd
        "o3": (None, None, "citya", "SP"),      # no items -> unknown seller
        "o4": (None, None, "citya", "SP"),   # no items -> unknown seller
    }
    for order_id, (sc, ss, cc, cs) in pairs.items():
        dist, same_city, same_state = distance_for_pair(
            sc, ss, cc, cs, city_centroids, state_centroids
        )
        row = result.loc[order_id]
        if pd.isna(row["dist_km"]):
            assert pd.isna(dist)
        else:
            assert dist == pytest.approx(row["dist_km"])
        assert same_city == row["same_city"]
        assert same_state == row["same_state"]


def test_distance_for_pair_state_fallback():
    from src.geo import distance_for_pair

    # cityb is not in the city lookup -> both sides fall back to state centroid
    city_centroids = {"citya|SP": [-10.0, -50.0]}
    state_centroids = {"SP": [-10.5, -50.5], "RJ": [-22.9, -43.2]}
    dist, same_city, same_state = distance_for_pair(
        "cityb", "SP", "citya", "RJ", city_centroids, state_centroids
    )
    assert dist == pytest.approx(haversine_km(-10.5, -50.5, -22.9, -43.2))
    assert same_city == 0
    assert same_state == 0
