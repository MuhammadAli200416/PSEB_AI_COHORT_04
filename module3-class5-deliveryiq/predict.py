"""
DeliveryIQ - File 3 of 4: predict.py
====================================
Run from this folder (after train.py):  python predict.py

Loads the saved Pipeline, checks every order with Pydantic before it reaches the model,
and scores data/new_orders.csv. Invalid rows are rejected and logged, never scored.
"""

import logging
from pathlib import Path

import joblib
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from pipeline import MODEL_FEATURES, SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
NEW_ORDERS_PATH = ROOT / "data" / "new_orders.csv"
DEFAULT_CUTOFF = 0.35  # chosen on validation rows, see MODEL_CARD.md

logger = logging.getLogger("deliveryiq")


class OrderInput(BaseModel):
    """Schema enforced before any order reaches the ML pipeline."""
    distance_km: float = Field(..., gt=0, le=50)
    item_count: int = Field(..., ge=1, le=50)
    estimated_prep_mins: float = Field(..., ge=1, le=120)
    is_rainy: int = Field(..., ge=0, le=1)
    is_peak_hour: int = Field(..., ge=0, le=1)


def score_order(raw_order: dict, threshold: float = DEFAULT_CUTOFF, model=None) -> dict:
    """Validate one order, then return its late probability and warning flag."""
    valid = OrderInput(**raw_order)  # raises ValidationError before the model is touched
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    prob_late = float(pipe.predict_proba(row_df[MODEL_FEATURES])[0, 1])
    return {"prob_late": round(prob_late, 3), "warn_late": prob_late >= threshold}


def score_dataframe(df: pd.DataFrame, threshold: float = DEFAULT_CUTOFF, model=None) -> pd.DataFrame:
    """Score every row. Invalid rows get a REJECTED status and no prediction."""
    missing = [col for col in SAFE_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)

    results = []
    for row_number, row in enumerate(df.to_dict("records"), start=1):
        try:
            scored = score_order({c: row[c] for c in SAFE_FEATURES}, threshold, pipe)
            results.append({**row, **scored, "status": "OK"})
        except ValidationError as err:
            first = err.errors()[0]
            reason = f"{first['loc'][0]}: {first['msg']}"
            logger.warning("Row %d rejected - %s", row_number, reason)
            results.append({**row, "prob_late": None, "warn_late": None, "status": f"REJECTED - {reason}"})
    return pd.DataFrame(results)


def score_csv(csv_path: Path, threshold: float = DEFAULT_CUTOFF) -> pd.DataFrame:
    """Batch-score a CSV file."""
    return score_dataframe(pd.read_csv(csv_path), threshold)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if not ARTIFACT_PATH.exists():
        raise SystemExit("No saved model found. Run `python train.py` first.")
    print("=== Batch results (data/new_orders.csv) ===")
    print(score_csv(NEW_ORDERS_PATH).to_string(index=False))
