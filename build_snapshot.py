"""
Load the Olist files into a SQLite database.

    python build_snapshot.py

The Kaggle files go in data/raw/. The database is written to data/olist_snapshot.db.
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


def read_raw(raw_dir: str) -> dict[str, pd.DataFrame]:
    """Read the CSV files in raw_dir; return them as tables, keyed by table name."""
    tables = {}
    for name, file_name in FILES.items():
        path = os.path.join(raw_dir, file_name)
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}\nDownload the dataset first: see data/README.md")
        tables[name] = pd.read_csv(path)
    return tables


def write_db(tables: dict[str, pd.DataFrame], out_path: str) -> None:
    """Write the tables to a new SQLite file (replaces an old one)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)
    con = sqlite3.connect(out_path)
    try:
        for name, table in tables.items():
            table.to_sql(name, con, index=False)
        con.commit()
    finally:
        con.close()


def main() -> None:
    """Read the raw files and write the database."""
    ap = argparse.ArgumentParser(description="Load the Olist files into a SQLite database.")
    ap.add_argument("--raw", default=os.path.join(HERE, "data", "raw"), help="folder with the Kaggle CSV files")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "olist_snapshot.db"), help="database to write")
    args = ap.parse_args()

    tables = read_raw(args.raw)
    write_db(tables, args.out)
    for name, table in tables.items():
        print(f"{name}: {len(table):,} rows")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
