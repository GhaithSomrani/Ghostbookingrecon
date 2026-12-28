"""Lightweight schema validation for raw and prepared booking data."""

from __future__ import annotations

import pandas as pd

from hotel_mlops.config import CATEGORICAL_INPUTS, ID_INPUTS, NUMERIC_INPUTS, TARGET

RAW_REQUIRED: list[str] = (
    NUMERIC_INPUTS
    + CATEGORICAL_INPUTS
    + ID_INPUTS
    + [TARGET, "arrival_date_year", "arrival_date_day_of_month"]
)

NON_NEGATIVE: list[str] = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "days_in_waiting_list",
    "total_of_special_requests",
]


class SchemaError(ValueError):
    """Raised when a DataFrame does not match the expected schema."""


def validate_columns(df: pd.DataFrame, required: list[str]) -> None:
    """Fail fast if any required column is missing."""
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise SchemaError(f"Missing columns: {missing}")


def validate_raw(df: pd.DataFrame) -> None:
    """Validate the raw Kaggle/TidyTuesday export before cleaning."""
    validate_columns(df, RAW_REQUIRED)
    if df.empty:
        raise SchemaError("Dataset is empty")
    if not set(df[TARGET].dropna().unique()) <= {0, 1}:
        raise SchemaError(f"{TARGET} must be binary 0/1")
    for col in NUMERIC_INPUTS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise SchemaError(f"Column {col} must be numeric, got {df[col].dtype}")


def validate_prepared(df: pd.DataFrame, with_target: bool = True) -> None:
    """Validate a cleaned dataset (no missing values, no negative counts)."""
    required = NUMERIC_INPUTS + CATEGORICAL_INPUTS + ([TARGET] if with_target else [])
    validate_columns(df, required)
    nulls = df[NUMERIC_INPUTS + CATEGORICAL_INPUTS].isna().sum()
    if nulls.any():
        raise SchemaError(f"Unexpected missing values: {nulls[nulls > 0].to_dict()}")
    negative = [c for c in NON_NEGATIVE if (df[c] < 0).any()]
    if negative:
        raise SchemaError(f"Negative values in {negative}")
