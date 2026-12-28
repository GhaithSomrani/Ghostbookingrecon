"""Production traffic simulator.

Replays one month of 2017 bookings as a production batch, optionally with an
extra shift injected on top of the natural drift, and can send it to the API.

Examples::

    python -m hotel_mlops.monitoring.simulate --month 2017-03
    python -m hotel_mlops.monitoring.simulate --month 2017-07 --scenario crisis
    python -m hotel_mlops.monitoring.simulate --month 2017-05 --send-to-api http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from hotel_mlops.config import MODEL_INPUTS, load_params, path

log = logging.getLogger(__name__)


def _price_inflation(df: pd.DataFrame, rng: np.random.Generator, k: float) -> pd.DataFrame:
    """Room prices up about 30 percent (inflation, higher central-bank rates)."""
    df["adr"] = (df["adr"] * (1 + 0.30 * k) * rng.normal(1, 0.03, len(df))).clip(lower=0)
    return df


def _longer_lead(df: pd.DataFrame, rng: np.random.Generator, k: float) -> pd.DataFrame:
    """Guests book much earlier (e.g. a big event announced months ahead)."""
    df["lead_time"] = (df["lead_time"] * (1 + 0.8 * k) + rng.integers(0, 30, len(df))).round()
    return df.astype({"lead_time": int})


def _online_shift(df: pd.DataFrame, rng: np.random.Generator, k: float) -> pd.DataFrame:
    """A competitor campaign pushes traffic to online travel agents."""
    move = rng.random(len(df)) < 0.5 * k
    df.loc[move, "market_segment"] = "Online TA"
    df.loc[move, "distribution_channel"] = "TA/TO"
    df.loc[move, "customer_type"] = "Transient"
    return df


def _strict_deposits(df: pd.DataFrame, rng: np.random.Generator, k: float) -> pd.DataFrame:
    """The hotel switches part of its offer to non-refundable rates."""
    move = rng.random(len(df)) < 0.35 * k
    df.loc[move, "deposit_type"] = "Non Refund"
    return df


SCENARIOS: dict[str, list[Callable]] = {
    "none": [],
    "price_inflation": [_price_inflation],
    "longer_lead": [_longer_lead],
    "online_shift": [_online_shift],
    "strict_deposits": [_strict_deposits],
    "crisis": [_price_inflation, _longer_lead, _online_shift, _strict_deposits],
}


def available_months(production: pd.DataFrame) -> list[str]:
    """Arrival months present in the production period, e.g. ``2017-03``."""
    return sorted(production["arrival_date"].dt.strftime("%Y-%m").unique())


def make_batch(
    production: pd.DataFrame,
    month: str | None = None,
    scenario: str = "none",
    intensity: float = 1.0,
    seed: int = 7,
) -> pd.DataFrame:
    """Return one month of production bookings with the scenario applied."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from {sorted(SCENARIOS)}")
    batch = production
    if month is not None:
        batch = production[production["arrival_date"].dt.strftime("%Y-%m") == month]
        if batch.empty:
            raise ValueError(f"No bookings for {month}. Available: {available_months(production)}")
    batch = batch.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    for shift in SCENARIOS[scenario]:
        batch = shift(batch, rng, intensity)
    batch.attrs["label"] = f"{month or 'all'}{'' if scenario == 'none' else ' · ' + scenario}"
    return batch


def save_batch(batch: pd.DataFrame, out_dir: Path, month: str | None, scenario: str) -> Path:
    """Write the batch where the monitoring flow picks it up."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"batch_{month or 'all'}_{scenario}.parquet"
    batch.to_parquet(out, index=False)
    return out


def send_to_api(batch: pd.DataFrame, url: str, chunk: int = 200) -> dict[str, float]:
    """Post the batch to ``/predict/batch`` in chunks and measure throughput."""
    records = json.loads(batch[MODEL_INPUTS].to_json(orient="records"))
    latencies, sent = [], 0
    start = time.perf_counter()
    for i in range(0, len(records), chunk):
        t0 = time.perf_counter()
        resp = requests.post(
            f"{url.rstrip('/')}/predict/batch",
            json={"bookings": records[i : i + chunk]},
            timeout=30,
        )
        resp.raise_for_status()
        latencies.append((time.perf_counter() - t0) * 1000)
        sent += len(records[i : i + chunk])
    elapsed = time.perf_counter() - start
    return {
        "bookings": sent,
        "seconds": round(elapsed, 2),
        "bookings_per_second": round(sent / elapsed, 1) if elapsed else float(sent),
        "p95_request_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
    }


def main() -> None:
    """CLI: build a batch, save it, optionally replay it against the API."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default=None, help="e.g. 2017-07 (default: whole 2017)")
    parser.add_argument("--scenario", default="none", choices=sorted(SCENARIOS))
    parser.add_argument("--intensity", type=float, default=1.0)
    parser.add_argument("--out", default="data/incoming")
    parser.add_argument("--send-to-api", default=None, metavar="URL")
    args = parser.parse_args()

    processed = path(load_params()["data"]["processed_dir"])
    production = pd.read_parquet(processed / "production.parquet")
    batch = make_batch(production, args.month, args.scenario, args.intensity)
    out = save_batch(batch, path(args.out), args.month, args.scenario)
    print(f"Saved {len(batch):,} bookings to {out}")
    if args.send_to_api:
        print(json.dumps(send_to_api(batch, args.send_to_api), indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
