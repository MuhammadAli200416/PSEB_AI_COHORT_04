"""
DeliveryIQ - File 1 of 4: pipeline.py
=====================================
Builds the leak-free preprocessing + classifier Pipeline.

Problem framing
- Target y: `is_late` (1 = order arrived more than 30 minutes after checkout).
- Safe inputs X: only clues known at checkout (distance, items, estimated prep time, rain, peak hour).
- Rejected columns:
    * `order_id`         - an identifier, carries no real signal (and could leak row order).
    * `actual_prep_mins` - only known after the kitchen finishes cooking (future leakage).
    * `delivery_mins`    - the outcome itself; `is_late` is exactly `delivery_mins > 30` (target leakage).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Raw columns a customer/checkout screen can provide.
SAFE_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]
TARGET_COL = "is_late"
REJECTED_COLUMNS = {
    "order_id": "Identifier only - no predictive meaning.",
    "actual_prep_mins": "Future leakage - only known after cooking finishes.",
    "delivery_mins": "Target leakage - is_late is defined as delivery_mins > 30.",
}

# TODO 1: checkout-safe domain feature.
DERIVED_FEATURES = ["estimated_total_mins"]

NUMERIC_FEATURES = ["distance_km", "item_count", "estimated_prep_mins", "estimated_total_mins"]
CATEGORICAL_FEATURES = ["is_rainy", "is_peak_hour"]

# Columns the Pipeline expects (raw safe inputs + derived feature).
MODEL_FEATURES = SAFE_FEATURES + DERIVED_FEATURES


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with checkout-safe derived features."""
    out = df.copy()
    # Rough "promised time" a rider needs: kitchen estimate + ~2 minutes per km of riding.
    # Uses only checkout-time columns, so it is safe to compute for live orders.
    out["estimated_total_mins"] = out["estimated_prep_mins"] + 2 * out["distance_km"]
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Wrap imputation, one-hot encoding, scaling and a classifier in one leak-free Pipeline.

    Every transformer is fitted inside the Pipeline, so `.fit()` only ever sees training rows.
    """
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("model", classifier),
    ])
