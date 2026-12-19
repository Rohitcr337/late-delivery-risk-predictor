import pandas as pd

# Output columns of each feature function, in order.
ITEM_FEATURE_COLUMNS = [
    "order_id",
    "n_items",
    "n_sellers",
    "total_price",
    "total_freight",
]
PRODUCT_FEATURE_COLUMNS = [
    "order_id",
    "total_weight_g",
    "total_volume_cm3",
    "category",
    "mean_photos",
]
PARTY_FEATURE_COLUMNS = [
    "order_id",
    "customer_state",
    "seller_state",
    "payment_type",
    "installments",
]
TIME_FEATURE_COLUMNS = [
    "order_id",
    "est_days",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "ship_limit_days",
]
STAGE2_FEATURE_COLUMNS = ["order_id", "carrier_days", "approve_hours"]

_SECONDS_PER_DAY = 86400.0
_SECONDS_PER_HOUR = 3600.0


def build_label(orders):
    """Return a new frame with delivered orders labelled as late or not.

    Keeps rows where order_status == 'delivered' and
    order_delivered_customer_date is not null. Adds an integer column
    'late': 1 when the calendar date of the delivered timestamp is strictly
    after the calendar date of the estimated delivery timestamp, else 0
    (times of day are ignored). The input frame is not modified.
    """
    mask = (orders["order_status"] == "delivered") & orders[
        "order_delivered_customer_date"
    ].notna()
    out = orders.loc[mask].copy()
    out["late"] = (
        out["order_delivered_customer_date"].dt.normalize()
        > out["order_estimated_delivery_date"].dt.normalize()
    ).astype(int)
    return out


def item_features(order_items):
    """Aggregate order_items to one row per order_id.

    Returns order_id, n_items, n_sellers, total_price, total_freight.
    """
    return (
        order_items.groupby("order_id")
        .agg(
            n_items=("order_id", "size"),
            n_sellers=("seller_id", "nunique"),
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
        )
        .reset_index()
    )


def _total_or_nan(series):
    """Sum a group, or NaN if any value in the group is missing."""
    return series.sum() if series.notna().all() else float("nan")


def product_features(order_items, products, translation):
    """Aggregate product/item attributes to one row per order_id.

    Returns order_id, total_weight_g, total_volume_cm3, category, mean_photos.
    total_weight_g and total_volume_cm3 are NaN when any item lacks the
    needed value. category is the English name of the first item
    (lowest order_item_id); missing categories become "unknown" and
    categories without a translation keep their original name.
    """
    items = (
        order_items.merge(products, on="product_id", how="left")
        .merge(translation, on="product_category_name", how="left")
        .assign(
            item_volume=lambda d: d["product_length_cm"]
            * d["product_height_cm"]
            * d["product_width_cm"]
        )
        .sort_values(["order_id", "order_item_id"])
    )

    first = items.drop_duplicates("order_id")[
        ["order_id", "product_category_name", "product_category_name_english"]
    ].copy()
    first["category"] = (
        first["product_category_name_english"]
        .fillna(first["product_category_name"])
        .fillna("unknown")
    )

    totals = items.groupby("order_id").agg(
        total_weight_g=("product_weight_g", _total_or_nan),
        total_volume_cm3=("item_volume", _total_or_nan),
        mean_photos=("product_photos_qty", "mean"),
    )

    return (
        totals.reset_index()
        .merge(first[["order_id", "category"]], on="order_id", how="left")
        .loc[:, ["order_id", "total_weight_g", "total_volume_cm3", "category", "mean_photos"]]
    )


def party_features(orders, order_items, customers, sellers, payments):
    """Order-level customer/seller/payment attributes, one row per order_id.

    Returns order_id, customer_state, seller_state, payment_type, installments.
    seller_state comes from the first item (lowest order_item_id),
    payment_type from the first payment (lowest payment_sequential),
    installments is the maximum. Orders without payments get empty
    payment_type and installments.
    """
    out = orders[["order_id", "customer_id"]].merge(
        customers[["customer_id", "customer_state"]].drop_duplicates("customer_id"),
        on="customer_id",
        how="left",
    )

    first_items = (
        order_items.sort_values(["order_id", "order_item_id"])
        .merge(
            sellers[["seller_id", "seller_state"]].drop_duplicates("seller_id"),
            on="seller_id",
            how="left",
        )
        .drop_duplicates("order_id")[["order_id", "seller_state"]]
    )
    out = out.merge(first_items, on="order_id", how="left")

    payments_sorted = payments.sort_values(["order_id", "payment_sequential"])
    first_payments = payments_sorted.drop_duplicates("order_id")[
        ["order_id", "payment_type"]
    ]
    installments = (
        payments_sorted.groupby("order_id")["payment_installments"]
        .max()
        .rename("installments")
        .reset_index()
    )
    out = out.merge(first_payments, on="order_id", how="left").merge(
        installments, on="order_id", how="left"
    )

    return out[
        ["order_id", "customer_state", "seller_state", "payment_type", "installments"]
    ]


def time_features(orders, order_items):
    """Order-level Stage 1 time features, one row per order_id.

    Returns order_id, est_days, purchase_month, purchase_weekday,
    purchase_hour and ship_limit_days. est_days is the estimated delivery
    date minus the purchase timestamp, in days. ship_limit_days is the
    latest shipping_limit_date among the order's items minus the purchase
    time, in days; it is empty for orders with no items.
    """
    out = orders[
        ["order_id", "order_purchase_timestamp", "order_estimated_delivery_date"]
    ].copy()
    out["est_days"] = (
        out["order_estimated_delivery_date"] - out["order_purchase_timestamp"]
    ).dt.total_seconds() / _SECONDS_PER_DAY
    out["purchase_month"] = out["order_purchase_timestamp"].dt.month
    out["purchase_weekday"] = out["order_purchase_timestamp"].dt.day_of_week
    out["purchase_hour"] = out["order_purchase_timestamp"].dt.hour

    latest_limit = order_items.groupby("order_id")["shipping_limit_date"].max()
    out = out.merge(latest_limit, on="order_id", how="left")
    out["ship_limit_days"] = (
        out["shipping_limit_date"] - out["order_purchase_timestamp"]
    ).dt.total_seconds() / _SECONDS_PER_DAY

    return out[TIME_FEATURE_COLUMNS]


def stage2_features(orders):
    """Order-level Stage 2 features, one row per order_id.

    Returns order_id, carrier_days (the carrier handoff time minus the
    purchase timestamp, in days) and approve_hours (the approval time minus
    the purchase timestamp, in hours). Each value is empty when its source
    date is missing, and also when it is negative (a handoff or approval
    before the purchase is impossible); an exact zero is kept.
    """
    out = orders[
        [
            "order_id",
            "order_purchase_timestamp",
            "order_delivered_carrier_date",
            "order_approved_at",
        ]
    ].copy()
    carrier = (
        out["order_delivered_carrier_date"] - out["order_purchase_timestamp"]
    ).dt.total_seconds() / _SECONDS_PER_DAY
    approve = (
        out["order_approved_at"] - out["order_purchase_timestamp"]
    ).dt.total_seconds() / _SECONDS_PER_HOUR
    out["carrier_days"] = carrier.where(carrier >= 0)
    out["approve_hours"] = approve.where(approve >= 0)

    return out[STAGE2_FEATURE_COLUMNS]
