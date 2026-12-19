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
