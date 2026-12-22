import pandas as pd
import pytest

from src.limits import build_limits, load_limits, save_limits


def _train_frame():
    return pd.DataFrame(
        {
            "est_days": [10.0, 20.0, 30.0],
            "n_items": [1, 2, 3],
            "n_sellers": [1, 1, 2],
            "total_price": [50.0, 100.0, 150.0],
            "category": ["a", "b", "a"],
            "seller_state": ["SP", "SP", "RJ"],
            "customer_state": ["SP", "RJ", "SP"],
            "payment_type": ["credit_card", "boleto", "credit_card"],
        }
    )


def _centroids():
    return {"sao paulo|SP": [-23.5, -46.6], "rio de janeiro|RJ": [-22.9, -43.2]}


def test_build_limits_ranges_widened_and_floored():
    limits = build_limits(_train_frame(), _centroids())
    # est_days range 10..30, span 20, margin 10% -> 8..32
    assert limits["ranges"]["est_days"]["min"] == pytest.approx(8.0)
    assert limits["ranges"]["est_days"]["max"] == pytest.approx(32.0)
    # n_items range 1..3, span 2, margin 10% -> 0.8..3.2
    assert limits["ranges"]["n_items"]["min"] == pytest.approx(0.8)
    assert limits["ranges"]["n_items"]["max"] == pytest.approx(3.2)


def test_build_limits_lower_bound_never_below_zero():
    df = _train_frame()
    df["mean_photos"] = [0.0, 1.0, 2.0]  # span 2 -> widened low = -0.2
    limits = build_limits(df, _centroids())
    assert limits["ranges"]["mean_photos"]["min"] == pytest.approx(0.0)


def test_build_limits_allowed_values_sorted():
    limits = build_limits(_train_frame(), _centroids())
    assert limits["allowed"]["category"] == ["a", "b"]
    assert limits["allowed"]["seller_state"] == ["RJ", "SP"]
    assert limits["allowed"]["payment_type"] == ["boleto", "credit_card"]


def test_build_limits_state_cities_from_centroid_keys():
    limits = build_limits(_train_frame(), _centroids())
    assert limits["state_cities"] == {
        "SP": ["sao paulo"],
        "RJ": ["rio de janeiro"],
    }


def test_build_limits_skips_all_nan_column():
    df = _train_frame()
    df["total_weight_g"] = float("nan")
    limits = build_limits(df, _centroids())
    assert "total_weight_g" not in limits["ranges"]


def test_save_load_round_trip(tmp_path):
    limits = build_limits(_train_frame(), _centroids())
    path = tmp_path / "limits.json"
    save_limits(limits, path)
    assert load_limits(path) == limits
