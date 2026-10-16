"""
Predict whether an Olist customer will leave a bad review (1 or 2 stars).

    from low_review import predict_low_review
    predict_low_review(["<order_id>"], stage="purchase")        # known at checkout
    predict_low_review(["<order_id>"], stage="post_delivery")   # after the parcel arrived

Features come from the snapshot database (data/olist_snapshot.db, or the path
in the environment variable OLIST_DB). The trained models are loaded from
artifacts/. The same feature code is used for training (train.py) and here.
"""
from __future__ import annotations

import json
import os
import sqlite3

import joblib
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

_cache: dict = {}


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


def _load() -> dict:
    """Load the two models and the features once, and keep them for later calls."""
    db = os.path.abspath(os.environ.get("OLIST_DB", DEFAULT_DB))
    if not os.path.exists(db):
        raise ValueError(f"database not found: {db}. Run: python build_snapshot.py")
    meta_path = os.path.join(ARTIFACTS, "meta.json")
    if not os.path.exists(meta_path):
        raise ValueError("no trained models in artifacts/. Run: python train.py")
    key = (db, os.path.getmtime(db), os.path.getmtime(meta_path))
    if _cache.get("key") != key:
        with open(meta_path) as fh:
            meta = json.load(fh)
        _cache["features"] = prepare_features(build_features(db), meta["median_weight_g"],
                                              meta["median_volume_cm3"])
        _cache["models"] = {}
        for stage in STAGES:
            _cache["models"][stage] = joblib.load(os.path.join(ARTIFACTS, f"review_{stage}.joblib"))
        _cache["key"] = key
    return _cache


def _check_ids(order_ids, features: pd.DataFrame) -> list[str]:
    """Return order_ids as a list, or raise ValueError if any cannot be scored."""
    if isinstance(order_ids, (str, bytes)) or not hasattr(order_ids, "__iter__"):
        raise ValueError("order_ids must be a list of order ids.")
    ids = list(order_ids)
    for oid in ids:
        if not isinstance(oid, str) or oid not in features.index:
            raise ValueError(f"unknown order id: {oid!r}.")
        if pd.isna(features.at[oid, "n_items"]):
            raise ValueError(f"order {oid!r} has no items, so it cannot be scored.")
    return ids


def predict_low_review(order_ids: list[str], stage: str) -> list[float]:
    """Chance that each order's lowest review score is 1 or 2.

    Parameters
    ----------
    order_ids : list[str]
        Orders to score.
    stage : {"purchase", "post_delivery"}
        "purchase" uses only what is known at checkout. "post_delivery" also
        uses how the delivery went, so it works only for delivered orders and
        only for questions asked after delivery.

    Returns
    -------
    list[float]
        One probability per order, in the same order as order_ids.

    Raises
    ------
    ValueError
        For an unknown stage, an unknown order, an order with no items, or
        stage="post_delivery" on an order that has not been delivered.
    """
    if stage not in STAGES:
        raise ValueError(f"stage must be 'purchase' or 'post_delivery', got {stage!r}.")
    state = _load()
    features = state["features"]
    ids = _check_ids(order_ids, features)
    if not ids:
        return []
    if stage == "post_delivery":
        not_delivered = []
        for oid in ids:
            if pd.isna(features.at[oid, "order_delivered_customer_date"]):
                not_delivered.append(oid)
        if not_delivered:
            raise ValueError(f"stage='post_delivery' needs delivered orders; not delivered yet: "
                             f"{not_delivered[:5]!r}. Use stage='purchase' for these.")
    x = features.loc[ids, STAGES[stage] + TEXT_COLS]
    return [float(p) for p in state["models"][stage].predict_proba(x)[:, 1]]
