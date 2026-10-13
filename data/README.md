# Data

The data is not stored in this repository. It is the **Brazilian E-Commerce Public Dataset by Olist**, published on Kaggle under its own license:
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

1. Download the dataset (you need a free Kaggle account) and unzip it.
2. Put these six files in `data/raw/`. The other files in the download are not used.

   ```
   olist_orders_dataset.csv
   olist_order_items_dataset.csv
   olist_customers_dataset.csv
   olist_products_dataset.csv
   olist_sellers_dataset.csv
   olist_order_reviews_dataset.csv
   ```

3. From the repository folder, run:

   ```bash
   python build_snapshot.py
   ```

This writes `data/olist_snapshot.db`, a SQLite database with the tables `orders`, `order_items`, `customers`, `products`, `sellers`, `reviews` and a one-row table `snapshot_info` that holds the snapshot date.
