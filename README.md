
# Project: Predicting Product Returns

**Author:** Niloufar Samiee  
**Company:** Parts Avatar — **synthetic** dataset  
**Goal:** Flag orders that are likely to be **returned** so Operations can proactively review them.


---

## Summary

- We treat this as a **triage ranking** problem (review only the top K% highest-risk orders).
- Final model: **Elastic-Net Logistic Regression** with class balancing.  
- **Performance (test set):**  
  - **PR-AUC:** `0.1284` (baseline ≈ `0.089`)  
  - **ROC-AUC:** `0.5998`  
  - **Precision@10%:** `0.1620` → ~**1.8×** better than baseline (8.9%)  
  - **F1-tuned threshold:** `~0.533`  
- **Top drivers:** first-time customer, **price relative to category** (z/ratio), Electronics category, weekend.

---
## 1. Problem Framing & Success Criteria

Returns are costly; teams can only review a **small slice** of orders each day.  
We therefore optimize **ranking quality**, not raw accuracy:

- **Primary metric:** **PR-AUC** (Average Precision) — best for **imbalanced** data.
- **Operational metric:** **Precision@K** (e.g., K = 10%) — precision in the review queue.
- **Secondary:** ROC-AUC.  
- **Per-threshold view:** F1-optimized threshold with confusion matrix.

> Baseline positive rate is ~**8.9%** (random PR-AUC ≈ `0.089`). Anything above that shows lift.

---
## 2. Data & EDA (Key Findings)

**Data file:** `data/sales_data.csv`  
**Columns:** `order_id, product_id, product_category, price, is_first_time_customer, order_day_of_week, returned`

**Highlights from EDA (screenshots included in repo/notebook):**
- **Imbalance:** ~**8.9%** returned vs **91.1%** not returned.
- **Price:** highly right-skewed; **raw price alone** only weakly separates classes.
- **Category:** **Electronics** has the highest return rate (~15–16%); others ~7–9%.
- **Day of week:** **weekend (Sat/Sun)** orders show higher return rates (~10–10.5%).
- **Customer type:** **first-time customers** return more (~11%) than returning (~8%).

**Takeaway:** Category, weekend, and first-time status carry signal. Price helps **when measured relative to category**.

---
## 3. Feature Engineering (Leakage-Safe)

All aggregates computed **on the train split only**, then mapped to test.

**Feature list**
['cat_Brakes','cat_Electronics','cat_Engine','cat_Exhaust','cat_Filters','cat_HVAC','cat_Suspension',
'cat_log_mean','cat_log_std','cat_price_mean','cat_price_median','cat_price_std',
'dow_0','dow_1','dow_2','dow_3','dow_4','dow_5','dow_6',
'is_first_time_customer','is_weekend',
'log_price','price',
'price_dev_cat_mean', # price - category mean
'price_ratio_cat_mean', # price / category mean
'price_x_first', # price × first-time
'price_z_in_cat'] # z-score in log-price within category

**Why these features?**
- **Relative price** (`price_dev_cat_mean`, `price_ratio_cat_mean`, `price_z_in_cat`) captures “unusually high for this category”.
- **Category one-hots** reflect different intrinsic return propensities (Electronics > others).
- **Customer/time context:** `is_first_time_customer`, `is_weekend`, `dow_*`.
- **Robustness:** `log_price` reduces skew/outlier effects.

---

## 4. Pre-Model Feature Relevance

**Mutual Information (top 15)**  
`cat_price_median 0.0071, cat_Electronics 0.0061, cat_log_std 0.0055, cat_price_std 0.0053, cat_log_mean 0.0052, cat_price_mean 0.0050, is_weekend 0.0029, ...`

**Univariate PR-AUC (top 15)**  
`cat_log_std 0.1138, cat_price_mean 0.1136, cat_log_mean 0.1131, cat_Electronics 0.1063, price_x_first 0.0982, price/log_price 0.0951, price_dev_cat_mean 0.0949, price_ratio_cat_mean 0.0948, price_z_in_cat 0.0948, ...`

➡️ Category price statistics and **relative price** features repeatedly rank high; Electronics and first-time/weekend effects are meaningful.

---

## 5. Models Tried & Selection

All models trained on the same split; imbalance handled with class weights / sample weights.

| Model                          | PR-AUC | ROC-AUC | Precision@10% |
|-------------------------------:|:------:|:------:|:-------------:|
| **Logistic (balanced)**        | **0.1285** | **0.6002** | **0.1587** |
| Random Forest (balanced)       | 0.1026 | 0.5373 | 0.1053 |
| HistGradientBoosting (weights) | 0.1251 | 0.5847 | 0.1573 |

**Choice:** **Elastic-Net Logistic Regression** — best PR-AUC, competitive Precision@10%, interpretable and stable with correlated features.

---

## 6. Final Model Results (Elastic-Net Logistic, Balanced)

- **PR-AUC:** `0.1284` (baseline ≈ `0.089`)  
- **ROC-AUC:** `0.5998`  
- **Precision@10%:** `0.1620` → reviewing the top 10% highest-risk orders yields **~1.8×** better precision than baseline.  
- **F1-tuned threshold:** `~0.533`  

**Confusion matrix @ F1-tuned threshold**

[[10631 3030]
[ 844 495]]

**Top standardized coefficients (|weight|)**

log_price (−), is_first_time_customer (+),
price_z_in_cat (+), price_ratio_cat_mean (+),
cat_Electronics (+), cat_log_mean (+),
is_weekend (+), ...

**Permutation importance (PR-AUC drop, top)**

price, price_dev_cat_mean, cat_Electronics, is_first_time_customer, is_weekend, ...


> Interpretation: **first-time** customers and being **expensive relative to category** increase return risk; **Electronics** and **weekend** also add risk. `log_price` turns negative while relative-price features are positive — expected with multicollinearity; the model leans on **relative** signals.

---

## 7. Actionable Recommendations

1. **Operational review queue:**  
   Flag the **top 10–20%** highest-risk orders daily. Expect **~15–16% precision** at 10% (vs 8.9% baseline) → **~1.8×** cleaner list.

2. **Category policy — Electronics:**  
   - Add compatibility checks / clearer specs and post-purchase instructions.  
   - Consider stricter confirmation for high-priced electronics.

3. **Pricing alignment:**  
   - Investigate items **unusually expensive for their category** (large positive `price_z_in_cat` / `price_ratio_cat_mean`) for potential listing or expectation issues.

4. **Customer experience:**  
   - For **first-time customers** with **high relative price**, surface extra fitment/sizing confirmations and clearer return policies at checkout.

5. **Weekend purchases:**  
   - Slightly higher risk on Sat/Sun — consider nudges or confirmations.

6. **Data to add next (expected lift):**  
   Prior customer history (#orders, prior returns), discount %, shipping speed/delay, brand/material attributes, and seasonality.

---

## 8. How to Run

### Setup
```bash
python -m venv .venv
source .venv/bin/activate   
pip install -r requirements.txt
