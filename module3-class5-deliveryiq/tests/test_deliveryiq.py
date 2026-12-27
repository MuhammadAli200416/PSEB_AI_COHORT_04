"""Unit tests for the DeliveryIQ 4-file starter."""

import sys
from pathlib import Path
import pytest
from pydantic import ValidationError

STARTER_DIR = Path(__file__).resolve().parent.parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

import predict
import train


def test_train_and_fresh_predict():
    """Verify train.py saves deliveryiq_v1.joblib and predict.py scores valid rows."""
    scoreboard = train.train_and_save()
    assert train.ARTIFACT_PATH.exists()
    assert len(scoreboard) == 4

    res = predict.score_order(
        {"distance_km": 6.8, "item_count": 3, "estimated_prep_mins": 11, "is_rainy": 1, "is_peak_hour": 1},
        threshold=0.35,
    )
    assert 0.0 <= res["prob_late"] <= 1.0


def test_invalid_order_rejected():
    """Verify Pydantic rejects negative distance before reaching the model."""
    with pytest.raises(ValidationError):
        predict.score_order(
            {"distance_km": -5.0, "item_count": 2, "estimated_prep_mins": 10, "is_rainy": 0, "is_peak_hour": 0}
        )


def test_no_leaky_columns_reach_the_model():
    """Identifiers and after-the-fact columns must not be model inputs."""
    from pipeline import MODEL_FEATURES, REJECTED_COLUMNS

    assert not set(MODEL_FEATURES) & set(REJECTED_COLUMNS)


def test_batch_rejects_bad_rows_and_keeps_good_ones():
    """One bad row must not stop the rest of the batch."""
    import pandas as pd

    train.train_and_save()
    good = {"distance_km": 2.5, "item_count": 1, "estimated_prep_mins": 8, "is_rainy": 0, "is_peak_hour": 0}
    scored = predict.score_dataframe(pd.DataFrame([good, {**good, "distance_km": -1}, {**good, "distance_km": None}]))
    assert scored["status"].str.startswith("REJECTED").tolist() == [False, True, True]
    assert scored["prob_late"].notna().tolist() == [True, False, False]


def test_missing_column_is_reported():
    """A CSV without a required column gives a clear error."""
    import pandas as pd

    with pytest.raises(ValueError, match="distance_km"):
        predict.score_dataframe(pd.DataFrame([{"item_count": 1}]))
