import pandas as pd


def build_label(orders):
    """Return a new frame with delivered orders labelled as late or not.

    Keeps rows where order_status == 'delivered' and
    order_delivered_customer_date is not null. Adds an integer column
    'late': 1 when the delivered timestamp is strictly after the estimated
    delivery timestamp, else 0. The input frame is not modified.
    """
    mask = (orders["order_status"] == "delivered") & orders[
        "order_delivered_customer_date"
    ].notna()
    out = orders.loc[mask].copy()
    out["late"] = (
        out["order_delivered_customer_date"] > out["order_estimated_delivery_date"]
    ).astype(int)
    return out
