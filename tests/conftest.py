"""Shared fixtures: a synthetic booking dataset and an isolated project folder.

Tests never touch the real data, MLflow store or reports: everything is written
under pytest's tmp_path, so the suite runs anywhere (including CI) in seconds.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import config
from src.config import MONTHS

REPO = Path(__file__).resolve().parents[1]


def make_raw(n: int = 900, seed: int = 0) -> pd.DataFrame:
    """Raw-format bookings from July 2015 to August 2017 with a learnable target."""
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2015-07-01") + pd.to_timedelta(rng.integers(0, 790, n), unit="D")
    deposit = rng.choice(["No Deposit", "Non Refund", "Refundable"], n, p=[0.8, 0.17, 0.03])
    lead = rng.integers(0, 400, n)
    logit = -1.5 + lead / 150 + (deposit == "Non Refund") * 2.5 + rng.normal(0, 0.5, n)
    df = pd.DataFrame(
        {
            "hotel": rng.choice(["City Hotel", "Resort Hotel"], n),
            "is_canceled": (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int),
            "lead_time": lead,
            "arrival_date_year": dates.year,
            "arrival_date_month": [MONTHS[m - 1] for m in dates.month],
            "arrival_date_week_number": dates.isocalendar().week.to_numpy(),
            "arrival_date_day_of_month": dates.day,
            "stays_in_weekend_nights": rng.integers(0, 4, n),
            "stays_in_week_nights": rng.integers(0, 7, n),
            "adults": rng.integers(1, 4, n),
            "children": rng.choice([0.0, 1.0, 2.0, np.nan], n, p=[0.85, 0.1, 0.04, 0.01]),
            "babies": rng.choice([0, 1], n, p=[0.98, 0.02]),
            "meal": rng.choice(["BB", "HB", "SC", "Undefined", "FB"], n),
            "country": rng.choice(["PRT", "GBR", "FRA", "ESP", "DEU", None], n),
            "market_segment": rng.choice(["Online TA", "Offline TA/TO", "Groups", "Direct"], n),
            "distribution_channel": rng.choice(["TA/TO", "Direct", "Corporate"], n),
            "is_repeated_guest": rng.choice([0, 1], n, p=[0.95, 0.05]),
            "previous_cancellations": rng.choice([0, 1, 2], n, p=[0.9, 0.08, 0.02]),
            "previous_bookings_not_canceled": rng.choice([0, 1], n, p=[0.9, 0.1]),
            "reserved_room_type": rng.choice(list("ADE"), n),
            "assigned_room_type": rng.choice(list("ADE"), n),
            "booking_changes": rng.integers(0, 3, n),
            "deposit_type": deposit,
            "agent": rng.choice([9.0, 240.0, np.nan], n),
            "company": rng.choice([np.nan, 40.0], n, p=[0.95, 0.05]),
            "days_in_waiting_list": rng.choice([0, 0, 0, 0, 0, 0, 0, 0, 3, 40], n),
            "customer_type": rng.choice(["Transient", "Contract", "Transient-Party", "Group"], n),
            "adr": rng.gamma(4, 25, n).round(2),
            "required_car_parking_spaces": rng.choice([0, 1], n),
            "total_of_special_requests": rng.integers(0, 3, n),
            "reservation_status": "Check-Out",
            "reservation_status_date": "2016-01-01",
        }
    )
    # a few invalid rows that cleaning must drop
    df.loc[0, ["adults", "children", "babies"]] = [0, 0, 0]
    df.loc[1, "adr"] = 5400.0
    return df


TEST_PARAMS = {
    "data": {
        "url": "https://example.org/hotels.csv",
        "sha256": None,
        "raw_path": "data/raw/hotels.csv",
        "processed_dir": "data/processed",
        "reference_end": "2016-12-31",
        "test_size": 0.25,
        "random_state": 42,
    },
    "train": {
        "candidates": ["logreg", "random_forest", "xgboost"],
        "selection_metric": "f1",
        "decision_threshold": 0.5,
        "logreg": {"C": 1.0, "max_iter": 300},
        "random_forest": {"n_estimators": 15, "max_depth": 6, "n_jobs": 1},
        "xgboost": {"n_estimators": 25, "max_depth": 3, "learning_rate": 0.2, "n_jobs": 1},
    },
    "mlflow": {"experiment": "test-exp", "model_name": "test-model", "promotion_tolerance": 0.0},
    "drift": {
        "ks_alpha": 0.05,
        "chi2_alpha": 0.05,
        "psi_bins": 10,
        "psi_warning": 0.1,
        "psi_critical": 0.2,
        "share_critical": 0.3,
        "reference_mode": "seasonal",
        "reference_sample": 20000,
    },
}


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Synthetic raw bookings, before cleaning."""
    return make_raw()


def _build_project(root: Path, raw: pd.DataFrame, mp: pytest.MonkeyPatch) -> Path:
    """Create a project folder with its config, raw CSV and prepared parquet files."""
    from src.data import prepare

    (root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    raw.to_csv(root / "data" / "raw" / "hotels.csv", index=False)
    (root / "configs").mkdir()
    (root / "configs" / "config.yaml").write_text(yaml.safe_dump(TEST_PARAMS))
    _activate(root, mp)
    prepare.run(
        root / "data" / "raw" / "hotels.csv", root / "data" / "processed", TEST_PARAMS["data"]
    )
    return root


def _activate(root: Path, mp: pytest.MonkeyPatch) -> None:
    """Point the config, MLflow and the working directory at ``root``."""
    mp.setattr(config, "ROOT", root)
    mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{root / 'mlflow.db'}")
    mp.chdir(root)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_df: pd.DataFrame) -> Path:
    """An isolated project root with configs/config.yaml, raw CSV and prepared parquet files."""
    return _build_project(tmp_path, raw_df, monkeypatch)


@pytest.fixture(scope="session")
def trained_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the DVC train stage once per session (MLflow + registry + models/)."""
    from src.models import train

    root = tmp_path_factory.mktemp("trained")
    with pytest.MonkeyPatch.context() as mp:
        _build_project(root, make_raw(), mp)
        train.run(config.load_params())
    return root


@pytest.fixture
def trained_project(
    trained_template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """A private copy of the trained project: tests can change it freely."""
    root = tmp_path / "trained"
    shutil.copytree(trained_template, root)
    _activate(root, monkeypatch)
    return root


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Root folder of the real repository."""
    return REPO
