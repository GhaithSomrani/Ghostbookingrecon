"""DVC stage ``prepare``: clean raw bookings and split them by arrival date.

Outputs three parquet files:

* ``train.parquet`` / ``test.parquet``: stratified split of the reference period
* ``production.parquet``: bookings after ``reference_end`` (replayed as live traffic)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from hotel_mlops.config import LEAKY_COLUMNS, MONTHS, TARGET, load_params, path
from hotel_mlops.data.schema import validate_prepared, validate_raw

log = logging.getLogger(__name__)

MAX_ADR = 1000.0  # one booking in the raw data has an ADR of 5400, a data-entry error


def add_arrival_date(df: pd.DataFrame) -> pd.DataFrame:
    """Build a proper ``arrival_date`` column from year / month name / day."""
    month_num = df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    out = df.copy()
    out["arrival_date"] = pd.to_datetime(
        {
            "year": df["arrival_date_year"],
            "month": month_num,
            "day": df["arrival_date_day_of_month"],
        }
    )
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove leakage and invalid rows, and fill the few missing values.

    Rules:
        * drop columns only known after cancellation or arrival
        * drop bookings with zero guests, negative or absurd ADR
        * ``children`` NaN -> 0, ``country`` NaN -> ``"Unknown"``
        * ``meal == "Undefined"`` is the same as ``"SC"`` (no meal package)
    """
    out = df.drop(columns=[c for c in LEAKY_COLUMNS if c in df.columns]).copy()
    out["children"] = out["children"].fillna(0).astype(int)
    out["country"] = out["country"].fillna("Unknown")
    out["meal"] = out["meal"].replace({"Undefined": "SC"})
    guests = out["adults"] + out["children"] + out["babies"]
    valid = (guests > 0) & (out["adr"] >= 0) & (out["adr"] <= MAX_ADR)
    dropped = int((~valid).sum())
    if dropped:
        log.info("Dropping %d invalid rows", dropped)
    return out.loc[valid].reset_index(drop=True)


def temporal_split(
    df: pd.DataFrame, reference_end: str, test_size: float, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train / test (reference period) and production (after it)."""
    dated = df if "arrival_date" in df.columns else add_arrival_date(df)
    cutoff = pd.Timestamp(reference_end)
    reference = dated[dated["arrival_date"] <= cutoff]
    production = dated[dated["arrival_date"] > cutoff].sort_values("arrival_date")
    train, test = train_test_split(
        reference, test_size=test_size, random_state=random_state, stratify=reference[TARGET]
    )
    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True),
        production.reset_index(drop=True),
    )


def run(raw_path: Path, out_dir: Path, params: dict) -> dict[str, int]:
    """Execute the full prepare step and return row counts."""
    raw = pd.read_csv(raw_path)
    validate_raw(raw)
    cleaned = clean(raw)
    validate_prepared(cleaned)
    train, test, production = temporal_split(
        cleaned, params["reference_end"], params["test_size"], params["random_state"]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in {"train": train, "test": test, "production": production}.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    stats = {
        "raw_rows": len(raw),
        "clean_rows": len(cleaned),
        "train_rows": len(train),
        "test_rows": len(test),
        "production_rows": len(production),
        "train_cancel_rate": round(float(train[TARGET].mean()), 4),
        "production_cancel_rate": round(float(production[TARGET].mean()), 4),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    log.info("Prepared data: %s", stats)
    return stats


def main() -> None:
    """CLI entry point used by ``dvc.yaml``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default=None)
    args = parser.parse_args()
    params = load_params(args.params)["data"]
    run(path(params["raw_path"]), path(params["processed_dir"]), params)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
