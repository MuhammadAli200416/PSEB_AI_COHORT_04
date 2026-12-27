# DeliveryIQ: Late-Delivery Warning App (Module 3, Assignment 3, Track A)

Predicts at checkout whether a QuickBite order will take more than 30 minutes, using a leakage-safe scikit-learn Pipeline and a Streamlit app.

## Setup

```bash
cd module3-class5-deliveryiq
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python train.py          # train, compare models, save the winner (run this first)
python predict.py        # score data/new_orders.csv with the saved model
pytest -q tests          # 5 tests
streamlit run app.py     # open the app
```

The saved model in `artifacts/` is not committed, so run `train.py` once after cloning.

## Result

Logistic Regression at a 0.35 cutoff was the best of three tuned models:

| Data | Precision | Recall | F1 |
|---|---|---|---|
| Validation | 0.75 | 0.86 | 0.80 |
| Sealed test | 0.71 | 0.71 | 0.71 |

The dummy baseline scores 0.00 on all three. Error analysis, cutoff choice, limitations and responsible use are in [MODEL_CARD.md](MODEL_CARD.md).

## Files

| File | Purpose |
|---|---|
| `pipeline.py` | Safe features, `estimated_total_mins`, and the preprocessing Pipeline |
| `train.py` | 60/20/20 split, `GridSearchCV`, model and cutoff comparison, saves the model |
| `predict.py` | Reloads the model, validates orders with Pydantic, scores a CSV |
| `app.py` | Single-order prediction, batch CSV upload, results and model card |
| `reports/metrics.json` | All metrics written by `train.py` |
| `tests/` | Training, validation, leakage and batch tests |
| `data/` | Starter dataset from the course repo |
