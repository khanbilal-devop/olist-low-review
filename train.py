"""
Train the two bad-review models and score the orders waiting for a review.

    python train.py

Writes artifacts/review_purchase.joblib, artifacts/review_post_delivery.joblib,
artifacts/meta.json and artifacts/waiting_for_review_predictions.csv. The
reasons for the training rules are in low_review.ipynb.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import low_review as lr


def make_pipeline(number_cols: list[str]) -> Pipeline:
    """Return an untrained Pipeline: clean the columns, then gradient boosting.

    Parameters
    ----------
    number_cols : list[str]
        The number columns of the stage (the text columns are always the same).
    """
    numbers = Pipeline([("fill", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    texts = Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="missing")),
                      ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=50, sparse_output=False))])
    cleaning = ColumnTransformer([("numbers", numbers, number_cols),
                                  ("texts", texts, lr.TEXT_COLS)])
    return Pipeline([("cleaning", cleaning),
                     ("model", HistGradientBoostingClassifier(random_state=0))])


def training_orders(raw: pd.DataFrame, reviews: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Choose the training orders and label them.

    Parameters
    ----------
    raw : pandas.DataFrame
        Output of low_review.build_features.
    reviews : pandas.DataFrame
        The reviews table (order_id, review_score).

    Returns
    -------
    (DataFrame, Series)
        Delivered orders that have items and a review, and their label:
        1 if the lowest review score of the order is 1 or 2.
    """
    lowest = reviews.groupby("order_id")["review_score"].min()
    train = raw[raw["n_items"].notna() & (raw["order_status"] == "delivered")]
    train = train[train.index.isin(lowest.index)]
    label = (lowest.loc[train.index] <= 2).astype(int)
    return train, label


def main() -> None:
    """Train both stages on the snapshot, save them, and write the predictions."""
    ap = argparse.ArgumentParser(description="Train the bad-review models.")
    ap.add_argument("--db", default=lr.DEFAULT_DB, help="snapshot database")
    args = ap.parse_args()
    if not os.path.exists(args.db):
        raise SystemExit(f"database not found: {args.db}. Run: python build_snapshot.py")

    con = sqlite3.connect(args.db)
    today = con.execute("SELECT as_of FROM snapshot_info").fetchone()[0]
    reviews = pd.read_sql("SELECT order_id, review_score FROM reviews", con)
    con.close()

    raw = lr.build_features(args.db)
    train, label = training_orders(raw, reviews)
    print(f"training orders: {len(train):,}, bad reviews: {label.sum():,} ({label.mean():.2%})")

    # Typical size, from training orders whose size was recorded
    has_size = (train["total_weight_g"] != 0) & (train["total_volume_cm3"] != 0)
    median_weight = float(train.loc[has_size, "total_weight_g"].median())
    median_volume = float(train.loc[has_size, "total_volume_cm3"].median())
    features = lr.prepare_features(raw, median_weight, median_volume)

    os.makedirs(lr.ARTIFACTS, exist_ok=True)
    models = {}
    for stage, number_cols in lr.STAGES.items():
        x = features.loc[train.index, number_cols + lr.TEXT_COLS]
        models[stage] = make_pipeline(number_cols).fit(x, label)
        joblib.dump(models[stage], os.path.join(lr.ARTIFACTS, f"review_{stage}.joblib"))
    meta = {"snapshot_date": today, "training_orders": len(train),
            "bad_reviews": int(label.sum()), "median_weight_g": median_weight,
            "median_volume_cm3": median_volume, "scikit_learn": sklearn.__version__,
            "python": sys.version.split()[0]}
    with open(os.path.join(lr.ARTIFACTS, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")

    # Delivered orders with no review yet: whom might customer service call today?
    delivered = features["n_items"].notna() & features["order_delivered_customer_date"].notna()
    waiting = sorted(features.index[delivered & ~features.index.isin(reviews["order_id"])])
    x = features.loc[waiting, lr.STAGES["post_delivery"] + lr.TEXT_COLS]
    p_low = models["post_delivery"].predict_proba(x)[:, 1]
    out = os.path.join(lr.ARTIFACTS, "waiting_for_review_predictions.csv")
    pd.DataFrame({"order_id": waiting, "p_low_review": p_low}).to_csv(out, index=False)
    print(f"delivered orders waiting for a review: {len(waiting):,}, expected bad reviews: {p_low.sum():.0f}")
    print("saved the models and predictions in", lr.ARTIFACTS)


if __name__ == "__main__":
    main()
