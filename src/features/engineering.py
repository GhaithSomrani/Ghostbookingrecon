"""Raw booking fields -> model features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MODEL_INPUTS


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


def to_model_input(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the columns the model expects, in a stable order."""
    out = df.copy()
    for col in ("agent", "company"):
        if col not in out.columns:
            out[col] = np.nan
    return out[MODEL_INPUTS]
