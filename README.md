# Olist low review

**Will this customer leave a bad review (1 or 2 stars)?**

![Python 3.14](https://img.shields.io/badge/python-3.14-blue) ![scikit-learn 1.10](https://img.shields.io/badge/scikit--learn-1.10-orange)

Two models that predict bad reviews for the public [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (about 100,000 orders from a Brazilian online marketplace). One works **at checkout**, the other **after delivery**. The main point of the project is the difference between them: the same feature can be fair or leakage, depending on when the question is asked.

**Contents:** [Results](#results) · [What I learned](#what-i-learned) · [How it works](#how-it-works) · [Run it](#run-it) · [Use the models](#use-the-models) · [Files](#files) · [Limits](#limits)

## Results

| Stage | What it knows | Random 5-fold AUC | AUC on later orders |
|---|---|---|---|
| **At checkout** (`purchase`) | What the customer bought, where, the promised date | 0.647 | **0.636** |
| **After delivery** (`post_delivery`) | The same, plus how late the parcel was | 0.769 | **0.801** |

*AUC is 0.5 for a coin flip and 1.0 for a perfect ranking.* "Later orders" means the model was trained on orders before 2018 and tested on orders from January to April 2018. Both stages use gradient boosting, which beat logistic regression at both stages.

Trained on 67,453 delivered orders with a review (13.62% bad). The after-delivery model also scored the **865 delivered orders still waiting for a review** on 1 May 2018: it expects about 162 bad reviews among them, and 106 orders score 0.5 or more.

## What I learned

**1. The delivery decides most bad reviews.**
Orders that arrived late got a bad review **58.3%** of the time, against **9.6%** for orders on time. Adding three delivery features (days late, days to deliver, arrived late) lifts the AUC on later orders from 0.636 to **0.801**.

**2. The same feature can be fair or leakage.**
"Days late" is a fact once the parcel has arrived, so it is fair for a question like *"whom should customer service call today?"*. At checkout it is the future, so using it for *"which orders should we compensate at checkout?"* would be leakage, and its 0.80 would be fake. The honest checkout score is 0.636. The code refuses the after-delivery model on an order that has not arrived.

**3. Some customers review before the parcel arrives.**
Olist sends the review form when the order is due, so 4,009 reviews were written before the delivery day. **72.7%** of those orders got a bad review, against 9.9% for the rest: they are mostly complaints about a parcel that has not arrived. For these orders, even the after-delivery model uses facts the reviewer did not have yet. That is a second, quieter leak.

**4. The probabilities fall short when things get worse.**
On 2018 orders, the probabilities add up to **75%** of the real bad reviews at checkout and **92%** after delivery. Bad reviews rose from 12.2% before 2018 to 16.2% after, and the checkout model cannot see why.

The full reasoning is in [low_review.ipynb](low_review.ipynb).

## How it works

1. **Rewind the data** to 1 May 2018 (`build_snapshot.py`). Orders placed later and reviews written later are removed, and deliveries after that date are blanked.
2. **Label** each order with its lowest review score: 1 or 2 is a bad review. 501 orders have more than one review, so an order counts as bad if any of its reviews is bad.
3. **Pick the training orders:** delivered orders that have items and a review. An order with no review is unknown, not "not bad".
4. **Build the features:**

   | Stage | Features |
   |---|---|
   | Both | promised days (`est_days`), purchase weekday, number of items, total price, freight, weight, volume, customer state, seller state, product category, flags for a missing size and a missing category |
   | After delivery only | `days_late`, `delivery_days`, `arrived_late` |

5. **Compare two models** at each stage with random 5-fold cross-validation and a split by date, then keep gradient boosting.
6. **Score the delivered orders waiting for a review** and save both models.

## Run it

Tested with Python 3.14.3.

```bash
pip install -r requirements.txt
```

Put six Kaggle files in `data/raw/` ([which ones](data/README.md)), then:

```bash
python build_snapshot.py
python train.py
```

You should see:

```
snapshot as of 2018-05-01: 73,577 orders, 70,430 reviews
training orders: 67,453, bad reviews: 9,190 (13.62%)
delivered orders waiting for a review: 865, expected bad reviews: 162
```

`train.py` takes under a minute. To follow the analysis, open `low_review.ipynb` in Jupyter or VS Code.

## Use the models

```python
from low_review import predict_low_review

# A delivered order with no review yet; it arrived 29 days after the promised date
ids = ["1237d70df58d4f9a8bd929b9943f9b8a"]

predict_low_review(ids, stage="purchase")        # [0.19]  what we could have said at checkout
predict_low_review(ids, stage="post_delivery")   # [0.90]  now that we know it was late
```

A bad input raises a `ValueError` that says what to fix:

| Input | Message |
|---|---|
| `stage="post_delivery"` on an order still on its way | `stage='post_delivery' needs delivered orders; not delivered yet: [...]. Use stage='purchase' for these.` |
| A stage that does not exist | `stage must be 'purchase' or 'post_delivery', got 'later'.` |
| An order id that does not exist | `unknown order id: 'nope'.` |
| An order with no items | `order '...' has no items, so it cannot be scored.` |

## Files

| File | What it does |
|---|---|
| `build_snapshot.py` | Turns the Kaggle files into a database of what was known on one date |
| `low_review.ipynb` | The analysis, step by step |
| `low_review.py` | Builds the features and makes predictions |
| `train.py` | Trains both models and scores the orders waiting for a review |
| `artifacts/` | The two trained models and the predictions for 865 orders |
| `MODEL_CARD.md` | What each model is for, and when not to use it |
| `data/README.md` | How to get the data |

## Limits

- **Weak at checkout.** An AUC of 0.636 beats chance but says little about one order. Use it to compare groups.
- **Orders with no review are predicted from reviewers.** The models learned only from customers who wrote a review. Customers who never review may behave differently.
- **Some reviews came before delivery.** See finding 3.
- **One date.** The analysis is for 1 May 2018. Other dates work with `--as-of`, but I did not study them.

More detail is in the [model card](MODEL_CARD.md).

## Data

The data is not included. It is the Brazilian E-Commerce Public Dataset by Olist, published on Kaggle under its own license (see the dataset page).

## Background

This started as coursework and was reorganized into its own project. The code was written with the help of an AI coding agent (Claude Code).
