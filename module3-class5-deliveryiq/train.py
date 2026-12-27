"""
DeliveryIQ - File 2 of 4: train.py
==================================
Run from this folder:  python train.py

1. Split 60/20/20 (train / validation / sealed test), stratified, random_state=42.
2. Tune each candidate with GridSearchCV on TRAINING rows only.
3. Compare the baseline and candidates on the same validation rows.
4. Pick the warning cutoff on validation, then score the sealed test set, which plays no part in any choice.
5. Save the winning Pipeline to artifacts/ and all metrics to reports/metrics.json.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from pipeline import MODEL_FEATURES, SAFE_FEATURES, TARGET_COL, add_domain_features, build_pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

SEED = 42
DEFAULT_CUTOFF = 0.35  # cutoff every model is compared at
CUTOFF_GRID = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]


def split_data(df: pd.DataFrame):
    """Stratified 60/20/20 split. Happens before any imputer, encoder or scaler is fitted."""
    X, y = df[MODEL_FEATURES], df[TARGET_COL]
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=SEED, stratify=y_pool
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def evaluate(y_true, prob, cutoff: float) -> dict:
    """Confusion matrix counts plus precision, recall and F1 at one cutoff."""
    preds = (prob >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 2),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 2),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 2),
    }


def get_candidates() -> list:
    """(name, classifier, small hyperparameter grid) for the baseline and each real model."""
    return [
        ("DummyClassifier", DummyClassifier(strategy="most_frequent"), {}),
        ("LogisticRegression", LogisticRegression(max_iter=1000), {"model__C": [0.1, 1.0, 10.0]}),
        ("DecisionTree", DecisionTreeClassifier(random_state=SEED), {"model__max_depth": [2, 3, 5]}),
        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=SEED),
         {"model__max_depth": [3, 5, None]}),
    ]


def find_mistakes(X_val, y_val, prob, cutoff: float) -> dict:
    """The most confident false alarm (FP) and the most badly missed late order (FN)."""
    rows = X_val[SAFE_FEATURES].assign(actual=y_val, prob_late=prob.round(3))
    fp = rows[(rows.actual == 0) & (prob >= cutoff)].sort_values("prob_late", ascending=False)
    fn = rows[(rows.actual == 1) & (prob < cutoff)].sort_values("prob_late")
    return {
        "false_alarm_FP": fp.head(1).to_dict("records"),
        "missed_late_FN": fn.head(1).to_dict("records"),
    }


def subgroup_metrics(X_val, y_val, prob, cutoff: float) -> dict:
    """Validation results split by weather and peak hour."""
    out = {}
    for col in ["is_rainy", "is_peak_hour"]:
        for value in [0, 1]:
            mask = (X_val[col] == value).to_numpy()
            out[f"{col}={value}"] = {
                "orders": int(mask.sum()),
                "late": int(y_val[mask].sum()),
                **evaluate(y_val[mask], prob[mask], cutoff),
            }
    return out


def train_and_save() -> pd.DataFrame:
    """Tune, compare, choose a cutoff, save the winner and return the validation scoreboard."""
    orders = add_domain_features(pd.read_csv(DATA_PATH))
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(orders)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows, fitted = [], {}
    for name, clf, grid in get_candidates():
        # The whole Pipeline is tuned, so preprocessing is refitted inside every CV fold.
        search = GridSearchCV(build_pipeline(clf), grid, cv=cv, scoring="average_precision")
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        prob = search.predict_proba(X_val)[:, 1]
        params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        rows.append({
            "Model": name,
            "Best Params": ", ".join(f"{k}={v}" for k, v in params.items()) or "-",
            **evaluate(y_val, prob, DEFAULT_CUTOFF),
            "avg_precision": round(float(average_precision_score(y_val, prob)), 2),
        })

    scoreboard = pd.DataFrame(rows)
    real_models = scoreboard[scoreboard["Model"] != "DummyClassifier"]
    best_name = real_models.sort_values(["f1", "avg_precision"], ascending=False).iloc[0]["Model"]
    best_pipe = fitted[best_name]

    # Choose the cutoff on validation: best F1, and on a tie the one closest to the default.
    val_prob = best_pipe.predict_proba(X_val)[:, 1]
    cutoffs = [{"cutoff": c, **evaluate(y_val, val_prob, c)} for c in CUTOFF_GRID]
    chosen = max(cutoffs, key=lambda r: (r["f1"], -abs(r["cutoff"] - DEFAULT_CUTOFF)))["cutoff"]

    # All decisions are locked, so the sealed test set can be scored.
    test_metrics = evaluate(y_test, best_pipe.predict_proba(X_test)[:, 1], chosen)

    report = {
        "rows": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "scoreboard_cutoff": DEFAULT_CUTOFF,
        "scoreboard": rows,
        "winner": best_name,
        "chosen_cutoff": chosen,
        "cutoff_comparison": cutoffs,
        "mistakes": find_mistakes(X_val, y_val, val_prob, chosen),
        "subgroups": subgroup_metrics(X_val, y_val, val_prob, chosen),
        "sealed_test": test_metrics,
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"=== Validation scoreboard (cutoff {DEFAULT_CUTOFF}) ===")
    print(scoreboard.to_string(index=False))
    print(f"\n=== Cutoff comparison for {best_name} ===")
    print(pd.DataFrame(cutoffs).to_string(index=False))
    print(f"\nChosen cutoff: {chosen}")
    print(f"Sealed test:   {test_metrics}")
    print(f"Saved {best_name} -> {ARTIFACT_PATH}")
    return scoreboard


if __name__ == "__main__":
    train_and_save()
