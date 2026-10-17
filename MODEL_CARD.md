# Model card: low review

Two models predict the probability that an order's lowest review score is **1 or 2**. Both are gradient boosting (scikit-learn `HistGradientBoostingClassifier`) trained on the same orders.

**Training data:** 67,453 delivered Olist orders that had items and a review on 2018-05-01, of which 9,190 (13.62%) got a bad review. Orders with no review are unknown, so they were not used.

## 1. At checkout: `predict_low_review(ids, stage="purchase")`

- **Features:** 12 known when the customer clicks Buy: promised days, number of items, price, freight, weight, volume, two missing-data flags, weekday, customer state, seller state, product category.
- **Use it for:** questions asked at checkout or before delivery, such as which orders to watch or how many bad reviews to expect from a group of orders. Works for delivered and open orders.
- **Results:** AUC 0.647 random 5-fold, **0.636** on later orders. Weak for single orders.
- **Probabilities:** on 2018 orders they added up to 75% of the real bad reviews.

## 2. After delivery: `predict_low_review(ids, stage="post_delivery")`

- **Features:** the same 12, plus days late, days to deliver, and an arrived-late flag.
- **Use it for:** questions asked after the parcel has arrived, such as which customers to contact before they write a review.
- **Only for delivered orders.** It raises a `ValueError` for an order that has not arrived.
- **Results:** AUC 0.769 random 5-fold, **0.801** on later orders.
- **Probabilities:** on 2018 orders they added up to 92% of the real bad reviews.

## Do not use

- The after-delivery model for any question asked **before delivery**. That is leakage: it uses the future.
- Either model for orders that **already have a review**. Read the score instead.
- Either model for orders with no items (this raises an error), or long after May 2018 without retraining and testing again.

## Known limits

- **Reviews written before delivery:** 4,009 reviews (5.9% of training orders) came before the parcel arrived, and 72.7% of them were bad. For these, the delivery features describe something the reviewer did not know yet.
- **Customers who never review:** the models learned only from customers who wrote a review, so predictions for orders with no review assume those customers behave the same way.
- **Sums are too low when conditions get worse:** bad reviews rose from 12.2% before 2018 to 16.2% after.
