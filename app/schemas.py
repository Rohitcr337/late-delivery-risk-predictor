"""Pydantic request schema and feature assembly for Stage 1 orders."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import STAGE1_FEATURES, STAGE2_FEATURES
from src.geo import distance_for_pair

_DISTANCE_FIELDS = {"dist_km", "same_city", "same_state"}


class OrderStage1(BaseModel):
    """One order's Stage 1 inputs. Extra fields are forbidden so Stage 2
    fields like carrier_days cannot leak into a Stage 1 request."""

    model_config = ConfigDict(extra="forbid")

    est_days: float = Field(ge=0)
    n_items: int = Field(ge=1)
    n_sellers: int = Field(ge=1)
    total_price: float = Field(ge=0)
    total_freight: float = Field(ge=0)
    seller_state: str
    customer_state: str
    purchase_month: int = Field(ge=1, le=12)
    purchase_weekday: int = Field(ge=0, le=6)
    purchase_hour: int = Field(ge=0, le=23)

    total_weight_g: Optional[float] = Field(default=None, ge=0)
    total_volume_cm3: Optional[float] = Field(default=None, ge=0)
    category: Optional[str] = None
    mean_photos: Optional[float] = Field(default=None, ge=0)
    seller_city: Optional[str] = None
    customer_city: Optional[str] = None
    payment_type: Optional[str] = None
    installments: Optional[int] = Field(default=None, ge=0)
    ship_limit_days: Optional[float] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _sellers_within_items(self):
        if self.n_sellers > self.n_items:
            raise ValueError("n_sellers cannot exceed n_items")
        return self


class OrderStage2(OrderStage1):
    """Stage 1 fields plus the two post-handoff delays."""

    carrier_days: float = Field(ge=0)
    approve_hours: float = Field(ge=0)


def check_against_limits(order, limits):
    """Return plain-language problems for values outside the train limits."""
    problems = []

    for col, bounds in limits.get("ranges", {}).items():
        value = getattr(order, col, None)
        if value is None:
            continue
        if value < bounds["min"] or value > bounds["max"]:
            problems.append(
                f"{col}={value} is outside the expected range "
                f"{bounds['min']:.2f} to {bounds['max']:.2f}"
            )

    for col in ("category", "seller_state", "customer_state", "payment_type"):
        value = getattr(order, col, None)
        allowed = limits.get("allowed", {}).get(col, [])
        if value is not None and allowed and value not in allowed:
            problems.append(f"unknown {col}: {value!r}")

    state_cities = limits.get("state_cities", {})
    for prefix, city_field, state_field in (
        ("seller", "seller_city", "seller_state"),
        ("customer", "customer_city", "customer_state"),
    ):
        city = getattr(order, city_field)
        state = getattr(order, state_field)
        if not city or not state:
            continue
        cities = state_cities.get(state)
        if cities is not None and city not in cities:
            problems.append(
                f"{prefix} city {city!r} is not in state {state!r}; "
                "leave the city empty to use the state average"
            )
    return problems


def order_to_features(order, city_centroids, state_centroids):
    """Assemble the exact feature dict for the scorer.

    Stage 2 orders (``OrderStage2``) get the STAGE2_FEATURES keys, everything
    else gets STAGE1_FEATURES. City fields are used only for the distance
    triple and are never model inputs.
    """
    stage_features = (
        STAGE2_FEATURES if isinstance(order, OrderStage2) else STAGE1_FEATURES
    )
    features = {
        name: getattr(order, name)
        for name in stage_features
        if name not in _DISTANCE_FIELDS
    }
    dist, same_city, same_state = distance_for_pair(
        order.seller_city,
        order.seller_state,
        order.customer_city,
        order.customer_state,
        city_centroids,
        state_centroids,
    )
    features["dist_km"] = dist
    features["same_city"] = same_city
    features["same_state"] = same_state
    return features
