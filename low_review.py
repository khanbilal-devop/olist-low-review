"""
Build the features for the Olist bad-review models.

The features come from the snapshot database (data/olist_snapshot.db). The
checkout stage uses only what is known when the customer clicks Buy; the
after-delivery stage also uses how the delivery went.
"""
from __future__ import annotations

import os
import sqlite3

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(HERE, "artifacts")
DEFAULT_DB = os.path.join(HERE, "data", "olist_snapshot.db")

# 12 features known when the customer clicks Buy
NUMBER_COLS = ["est_days", "n_items", "total_price", "total_freight",
               "total_weight_g", "total_volume_cm3", "size_missing",
               "category_missing", "purchase_weekday"]
TEXT_COLS = ["customer_state", "seller_state", "product_category_name"]
# 3 more, known only after the parcel has arrived
DELIVERY_COLS = ["days_late", "delivery_days", "arrived_late"]

# The number columns each stage uses (both stages also use TEXT_COLS)
STAGES = {"purchase": NUMBER_COLS,
          "post_delivery": NUMBER_COLS + DELIVERY_COLS}


def build_features(db_path: str) -> pd.DataFrame:
    """Build one raw row per order from the snapshot database.

    Parameters
    ----------
    db_path : str
        Path to the database written by build_snapshot.py.

    Returns
    -------
    pandas.DataFrame
        Indexed by order_id. Orders with no items are included (n_items is
        empty). It also holds the status and the delivered date. The status
        is used only to choose training orders; the delivered date is used
        only by the post_delivery stage.
    """
    con = sqlite3.connect(db_path)
    try:
        orders = pd.read_sql("SELECT * FROM orders", con)
        items = pd.read_sql("SELECT * FROM order_items", con)
        customers = pd.read_sql("SELECT customer_id, customer_state FROM customers", con)
        products = pd.read_sql("SELECT * FROM products", con)
        sellers = pd.read_sql("SELECT seller_id, seller_state FROM sellers", con)
    finally:
        con.close()

    # Order dates, and the number of days promised to the customer
    f = orders[["order_id", "customer_id", "order_status", "order_purchase_timestamp",
                "order_estimated_delivery_date", "order_delivered_customer_date"]].copy()
    for col in ["order_purchase_timestamp", "order_estimated_delivery_date",
                "order_delivered_customer_date"]:
        f[col] = pd.to_datetime(f[col])
    promised = f["order_estimated_delivery_date"] - f["order_purchase_timestamp"]
    f["est_days"] = promised.dt.total_seconds() / 86400
    f = f.merge(customers, on="customer_id", how="left")

    # Add up the items of each order: count, price, freight, weight and volume
    items = items.merge(products, on="product_id", how="left")
    items["volume_cm3"] = (items["product_length_cm"] * items["product_height_cm"]
                           * items["product_width_cm"])
    totals = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        total_weight_g=("product_weight_g", "sum"),
        total_volume_cm3=("volume_cm3", "sum")).reset_index()
    f = f.merge(totals, on="order_id", how="left")

    # Category and seller come from the first item of the order
    first = items[items["order_item_id"] == 1].merge(sellers, on="seller_id", how="left")
    first = first[["order_id", "product_category_name", "seller_state"]]
    f = f.merge(first, on="order_id", how="left")
    return f.set_index("order_id")


def prepare_features(raw: pd.DataFrame, median_weight: float, median_volume: float) -> pd.DataFrame:
    """Fix missing values and add the flag and weekday features.

    Parameters
    ----------
    raw : pandas.DataFrame
        Output of build_features.
    median_weight, median_volume : float
        Used where a product size was not recorded (from the training orders).

    Returns
    -------
    pandas.DataFrame
        A cleaned copy of raw, with the delivery features days_late,
        delivery_days and arrived_late (empty if not delivered yet).
    """
    d = raw.copy()
    d["category_missing"] = d["product_category_name"].isna().astype(int)
    d["product_category_name"] = d["product_category_name"].fillna("no_category")
    # A total of 0 means the size was not recorded
    d["size_missing"] = ((d["total_weight_g"] == 0) | (d["total_volume_cm3"] == 0)).astype(int)
    d.loc[d["size_missing"] == 1, ["total_weight_g", "total_volume_cm3"]] = float("nan")
    d["total_weight_g"] = d["total_weight_g"].fillna(median_weight)
    d["total_volume_cm3"] = d["total_volume_cm3"].fillna(median_volume)
    d["purchase_weekday"] = d["order_purchase_timestamp"].dt.day_of_week

    # How the delivery went (empty for orders that have not arrived)
    delivered = d["order_delivered_customer_date"]
    d["days_late"] = (delivered - d["order_estimated_delivery_date"]).dt.total_seconds() / 86400
    d["delivery_days"] = (delivered - d["order_purchase_timestamp"]).dt.total_seconds() / 86400
    d["arrived_late"] = (d["days_late"] > 0).astype(int)
    return d
