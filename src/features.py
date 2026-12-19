import pandas as pd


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
