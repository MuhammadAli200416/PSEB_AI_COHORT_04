# Model Card: DeliveryIQ Late-Risk Classifier v1

## Intended use
Warn QuickBite operations and customers at checkout when an order is likely to take more than 30 minutes. It supports a decision (warn, or assign a rider sooner). It should not be used to penalise riders or restaurants.

## Problem framing and leakage check
- **Target `y`:** `is_late` (1 = delivery took more than 30 minutes).
- **Inputs `X`:** `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`, plus `estimated_total_mins = estimated_prep_mins + 2 * distance_km`. All are known at checkout.
- **Rejected columns:**
  - `delivery_mins`: target leakage. `is_late` is exactly `delivery_mins > 30`.
  - `actual_prep_mins`: future leakage. It is only known after cooking.
  - `order_id`: an identifier with no meaning for lateness.
- The dataset has no phone, name or CNIC columns.

## Data
`data/delivery_orders.csv`: 300 fictional orders, 37 of them late (12.3%). Stratified split with `random_state=42`, done before any preprocessing is fitted:

| Split | Orders | Late |
|---|---|---|
| Train | 180 | 23 |
| Validation | 60 | 7 |
| Sealed test | 60 | 7 |

## Model comparison
Each model was tuned with 5-fold `GridSearchCV` on training rows only, then compared on the same validation rows at cutoff 0.35.

| Model | Best setting | TN | FP | FN | TP | Precision | Recall | F1 | Avg. precision |
|---|---|---|---|---|---|---|---|---|---|
| Dummy baseline | - | 53 | 0 | 7 | 0 | 0.00 | 0.00 | 0.00 | 0.12 |
| **Logistic Regression** | C=10 | 51 | 2 | 1 | 6 | **0.75** | **0.86** | **0.80** | **0.76** |
| Decision Tree | depth 3 | 48 | 5 | 2 | 5 | 0.50 | 0.71 | 0.59 | 0.41 |
| Random Forest | depth 3 | 50 | 3 | 2 | 5 | 0.62 | 0.71 | 0.67 | 0.74 |

The baseline is 88% accurate while catching no late orders, so accuracy is not used here. **Logistic Regression** wins on F1 and average precision, and it is the simplest of the real models.

`estimated_total_mins` is a combination of two existing inputs. It can help the tree models split, but it gives Logistic Regression no new information.

## Cutoff: 0.35

| Cutoff | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.20 | 5 | 1 | 0.55 | 0.86 | 0.67 |
| 0.25 | 4 | 1 | 0.60 | 0.86 | 0.71 |
| 0.30 | 2 | 1 | 0.75 | 0.86 | 0.80 |
| **0.35** | 2 | 1 | 0.75 | 0.86 | 0.80 |
| 0.40 | 2 | 1 | 0.75 | 0.86 | 0.80 |
| 0.50 | 2 | 4 | 0.60 | 0.43 | 0.50 |

A false alarm (FP) may cost an unnecessary voucher. A missed late order (FN) means cold food and an unhappy customer with no warning. The usual 0.50 cutoff misses 4 of 7 late orders, while 0.35 misses 1 with the same number of false alarms. Cutoffs 0.30 to 0.40 tie, so the middle value was kept.

## Sealed test result
Not used to choose the model or the cutoff: TN 51, FP 2, FN 2, TP 5. Precision 0.71, recall 0.71, F1 0.71. This is lower than validation and is the fairer estimate of real performance.

## Error analysis (validation)
- **False alarm (FP):** 6.8 km, 5 items, 13 min estimated prep, dry, peak hour. The model gave 70% late risk, but the order arrived on time in 28 minutes. Long distance plus peak hour usually means late, and this order was an exception.
- **Missed late order (FN):** 3.4 km, 5 items, 13 min estimated prep, dry, off-peak. The model gave under 1% risk, but it took 31 minutes. The kitchen took 15 minutes against an estimate of 13. Nothing at checkout pointed to a delay, so no cutoff would sensibly catch it.

## Subgroup check (validation, cutoff 0.35)

| Group | Orders | Late | FP | FN | Recall |
|---|---|---|---|---|---|
| Dry | 48 | 6 | 2 | 1 | 0.83 |
| Rainy | 12 | 1 | 0 | 0 | 1.00 |
| Off-peak | 38 | 2 | 0 | 1 | 0.50 |
| Peak hour | 22 | 5 | 2 | 0 | 1.00 |

These groups contain 1 to 6 late orders each, so the differences are not evidence of fairness or unfairness. The data also has no area column. Before real use, false alarms and missed orders should be compared across neighbourhoods, because distance can stand in for area and some areas could be warned far more often.

## Limitations and drift
- The data is small and fictional. With 7 late orders in validation, one order changes recall by 14 points.
- Training orders only cover up to 8 km and 15 minutes of estimated prep. Predictions beyond that are extrapolation.
- Monsoon rain, Ramadan timings, new restaurants or road closures can change the patterns. Track the weekly late rate, warning rate, precision and recall, and retrain if they move clearly.

## When NOT to use ML
Do not use a model for the delivery charge. If the rule is `distance_km * PKR 50`, a formula is exact, free and easy to explain. This model also should not be used to deduct rider pay, because it predicts risk, not fault.
