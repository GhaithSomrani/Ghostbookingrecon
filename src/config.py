"""Project-wide configuration: paths, feature lists and parameter loading."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# Keep MLflow quiet and offline-friendly (no telemetry calls from CI or Docker).
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

ROOT: Path = Path(os.environ.get("HOTEL_MLOPS_ROOT", Path.cwd())).resolve()

TARGET = "is_canceled"

# Columns removed before modelling because they are only known after the
# booking is cancelled or the guest has arrived (target leakage).
LEAKY_COLUMNS: list[str] = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "booking_changes",
    "required_car_parking_spaces",
]

# Fields the API accepts: everything a hotel knows at booking time.
NUMERIC_INPUTS: list[str] = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "days_in_waiting_list",
    "adr",
    "total_of_special_requests",
]
CATEGORICAL_INPUTS: list[str] = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]
ID_INPUTS: list[str] = ["agent", "company"]
MODEL_INPUTS: list[str] = NUMERIC_INPUTS + CATEGORICAL_INPUTS + ID_INPUTS

# Features built inside the model pipeline (see features.add_features).
ENGINEERED_NUMERIC: list[str] = ["total_nights", "total_guests", "has_agent", "has_company"]
MODEL_NUMERIC: list[str] = NUMERIC_INPUTS + ENGINEERED_NUMERIC
MODEL_CATEGORICAL: list[str] = CATEGORICAL_INPUTS

# Features watched for drift. The arrival month is left out on purpose: a
# monthly batch always differs from a full-year reference on that column.
DRIFT_NUMERIC: list[str] = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "previous_cancellations",
    "days_in_waiting_list",
    "adr",
    "total_of_special_requests",
]
DRIFT_CATEGORICAL: list[str] = [
    "hotel",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]

MONTHS: list[str] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def path(*parts: str) -> Path:
    """Return an absolute path inside the project root."""
    return ROOT.joinpath(*parts)


def load_params(params_path: str | Path | None = None) -> dict[str, Any]:
    """Load ``configs/config.yaml`` (the single source of truth shared with DVC)."""
    p = Path(params_path) if params_path else path("configs", "config.yaml")
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def tracking_uri() -> str:
    """MLflow tracking URI: env var if set, otherwise a local SQLite store."""
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{path('mlflow.db')}")
