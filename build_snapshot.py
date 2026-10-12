"""
Build a snapshot of the Olist orders and reviews as they looked on one date.

    python build_snapshot.py                       # as of 2018-05-01
    python build_snapshot.py --as-of 2018-03-01    # another date

The Kaggle files hold the whole history. On any real day, the shop would not
yet know which parcels will arrive late. This script removes what was not
known on the morning of the snapshot date:

  1. Orders placed on or after the date are removed.
  2. Approvals, carrier hand-overs and deliveries on or after the date are
     blanked. The estimated delivery date stays: the customer saw it at checkout.
  3. The status of each order is rewound to match the dates that are left.
     Canceled and unavailable orders keep their status, because the data has
     no cancellation date.
  4. Reviews created on or after the date are removed: nobody had written
     them yet.
"""
from __future__ import annotations

import argparse
import os
import sqlite3

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# Table name in the database -> file name in the Kaggle download
FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
}

EVENT_COLS = ["order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date"]


def read_raw(raw_dir: str) -> dict[str, pd.DataFrame]:
    """Read the CSV files in raw_dir; return them as tables, keyed by table name."""
    tables = {}
    for name, file_name in FILES.items():
        path = os.path.join(raw_dir, file_name)
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}\nDownload the dataset first: see data/README.md")
        tables[name] = pd.read_csv(path)
    return tables


def rewind_orders(orders: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Return the orders table as it looked at midnight at the start of as_of.

    Parameters
    ----------
    orders : pandas.DataFrame
        The raw orders table.
    as_of : pandas.Timestamp
        The snapshot date.
    """
    purchased = pd.to_datetime(orders["order_purchase_timestamp"])
    orders = orders[purchased < as_of].copy()

    # Blank the events that had not happened yet
    for col in EVENT_COLS:
        not_yet = pd.to_datetime(orders[col]) >= as_of
        orders.loc[not_yet, col] = None

    # Rewind the status. Each step overrides the one before, so the furthest
    # step that a remaining date proves is the one that is kept.
    final_status = orders["order_status"]
    approved = orders["order_approved_at"].notna()
    status = pd.Series("created", index=orders.index, dtype=object)
    status[approved] = "approved"
    in_preparation = approved & final_status.isin(["invoiced", "processing"])
    status[in_preparation] = final_status[in_preparation]
    status[orders["order_delivered_carrier_date"].notna()] = "shipped"
    status[orders["order_delivered_customer_date"].notna()] = "delivered"
    closed = final_status.isin(["canceled", "unavailable"])
    status[closed] = final_status[closed]
    orders["order_status"] = status
    return orders


def write_db(tables: dict[str, pd.DataFrame], as_of: pd.Timestamp, out_path: str) -> None:
    """Write the tables and the snapshot date to a new SQLite file (replaces an old one)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)
    con = sqlite3.connect(out_path)
    try:
        for name, table in tables.items():
            table.to_sql(name, con, index=False)
        con.execute("CREATE TABLE snapshot_info (as_of TEXT)")
        con.execute("INSERT INTO snapshot_info VALUES (?)", (str(as_of.date()),))
        con.commit()
    finally:
        con.close()


def main() -> None:
    """Read the raw files, rewind them to the date, and write the database."""
    ap = argparse.ArgumentParser(description="Build a snapshot of the Olist orders and reviews as of one date.")
    ap.add_argument("--raw", default=os.path.join(HERE, "data", "raw"), help="folder with the Kaggle CSV files")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "olist_snapshot.db"), help="database to write")
    ap.add_argument("--as-of", default="2018-05-01", help="snapshot date, YYYY-MM-DD")
    args = ap.parse_args()

    as_of = pd.Timestamp(args.as_of).normalize()
    tables = read_raw(args.raw)
    orders = rewind_orders(tables["orders"], as_of)
    items = tables["order_items"]
    customers = tables["customers"]
    reviews = tables["reviews"]
    created = pd.to_datetime(reviews["review_creation_date"])
    tables["orders"] = orders
    tables["order_items"] = items[items["order_id"].isin(orders["order_id"])]
    tables["customers"] = customers[customers["customer_id"].isin(orders["customer_id"])]
    tables["reviews"] = reviews[reviews["order_id"].isin(orders["order_id"]) & (created < as_of)]
    write_db(tables, as_of, args.out)

    print(f"snapshot as of {as_of.date()}: {len(orders):,} orders, {len(tables['reviews']):,} reviews")
    print(orders["order_status"].value_counts().to_string())
    print("wrote", args.out)


if __name__ == "__main__":
    main()
