"""Feature engineering and the shared sklearn pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MODEL_INPUTS, TARGET
from src.data.prepare import clean
from src.features.engineering import add_features, to_model_input
from src.features.pipeline import build_estimator, build_pipeline


def test_add_features_values(raw_df: pd.DataFrame) -> None:
    """Totals are correct sums and ``has_agent`` is binary."""
    out = add_features(clean(raw_df))
    row = out.iloc[0]
    assert row["total_nights"] == row["stays_in_weekend_nights"] + row["stays_in_week_nights"]
    assert row["total_guests"] == row["adults"] + row["children"] + row["babies"]
    assert set(out["has_agent"].unique()) <= {0, 1}


def test_add_features_without_id_columns(raw_df: pd.DataFrame) -> None:
    """Missing agent and company columns give flags at 0."""
    out = add_features(clean(raw_df).drop(columns=["agent", "company"]))
    assert (out["has_agent"] == 0).all() and (out["has_company"] == 0).all()


def test_to_model_input_order_and_missing_ids(raw_df: pd.DataFrame) -> None:
    """Columns come out in model order, with a missing id column added empty."""
    out = to_model_input(clean(raw_df).drop(columns=["company"]))
    assert list(out.columns) == MODEL_INPUTS
    assert out["company"].isna().all()


@pytest.mark.parametrize("name", ["logreg", "random_forest", "xgboost"])
def test_pipeline_fits_and_predicts_probabilities(raw_df: pd.DataFrame, name: str) -> None:
    """Every supported model trains and returns valid probabilities."""
    df = clean(raw_df)
    params = {"n_estimators": 10} if name != "logreg" else {"max_iter": 300}
    pipe = build_pipeline(name, params).fit(to_model_input(df), df[TARGET])
    proba = pipe.predict_proba(to_model_input(df.head(20)))[:, 1]
    assert proba.shape == (20,)
    assert np.all((proba >= 0) & (proba <= 1))


def test_pipeline_handles_unseen_categories(raw_df: pd.DataFrame) -> None:
    """Categories never seen in training do not break prediction."""
    df = clean(raw_df)
    pipe = build_pipeline("logreg", {"max_iter": 300}).fit(to_model_input(df), df[TARGET])
    new = to_model_input(df.head(3)).copy()
    new["country"] = "ATA"  # never seen in training
    new["reserved_room_type"] = "P"
    assert pipe.predict_proba(new).shape == (3, 2)


def test_unknown_model_raises() -> None:
    """An unsupported model name raises ValueError."""
    with pytest.raises(ValueError, match="Unknown model"):
        build_estimator("svm", {})
