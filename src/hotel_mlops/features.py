"""Feature engineering and the sklearn pipeline shared by training and serving.

The whole transformation lives inside the pipeline, so the API sends raw booking
fields and the exact same code runs at training and inference time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from hotel_mlops.config import MODEL_CATEGORICAL, MODEL_INPUTS, MODEL_NUMERIC

SUPPORTED_MODELS = ("logreg", "random_forest", "xgboost")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add stay length, party size and travel-agent / company flags."""
    out = df.copy()
    for col in ("agent", "company"):
        if col not in out.columns:
            out[col] = np.nan
    out["total_nights"] = out["stays_in_weekend_nights"] + out["stays_in_week_nights"]
    out["total_guests"] = out["adults"] + out["children"] + out["babies"]
    out["has_agent"] = out["agent"].notna().astype(int)
    out["has_company"] = out["company"].notna().astype(int)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categoricals.

    Rare categories (fewer than 50 bookings, e.g. most countries) are grouped
    into a single "infrequent" bucket, and unseen ones map to it at inference.
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50),
            ),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, MODEL_NUMERIC), ("cat", categorical, MODEL_CATEGORICAL)]
    )


def build_estimator(name: str, params: dict[str, Any], random_state: int = 42):
    """Instantiate one of the candidate classifiers."""
    params = dict(params or {})
    if name == "logreg":
        return LogisticRegression(**params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=random_state, **params)
    if name == "xgboost":
        return XGBClassifier(
            random_state=random_state, tree_method="hist", eval_metric="logloss", **params
        )
    raise ValueError(f"Unknown model '{name}'. Supported: {SUPPORTED_MODELS}")


def build_pipeline(name: str, params: dict[str, Any], random_state: int = 42) -> Pipeline:
    """Full pipeline: raw booking fields -> engineered features -> classifier."""
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features, validate=False)),
            ("preprocess", build_preprocessor()),
            ("model", build_estimator(name, params, random_state)),
        ]
    )


def to_model_input(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the columns the model expects, in a stable order."""
    out = df.copy()
    for col in ("agent", "company"):
        if col not in out.columns:
            out[col] = np.nan
    return out[MODEL_INPUTS]
