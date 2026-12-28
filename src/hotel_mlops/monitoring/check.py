"""Run one drift check: pick the reference, compare, write HTML / JSON / .prom.

Used by the DVC ``drift`` stage (2017 vs reference) and the Prefect monitoring flow.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from hotel_mlops.config import DRIFT_CATEGORICAL, DRIFT_NUMERIC, load_params, path
from hotel_mlops.monitoring.drift import DriftReport, detect_drift, select_reference
from hotel_mlops.monitoring.exporter import write_textfile
from hotel_mlops.monitoring.report import write_report

log = logging.getLogger(__name__)


def run_check(
    batch: pd.DataFrame,
    reference: pd.DataFrame,
    drift_params: dict[str, Any],
    out_dir: Path,
    label: str = "",
) -> tuple[DriftReport, dict[str, Path]]:
    """Compare ``batch`` with the reference and write every report format."""
    ref = select_reference(
        reference,
        batch,
        drift_params.get("reference_mode", "seasonal"),
        drift_params.get("reference_sample", 20000),
    )
    report = detect_drift(ref, batch, DRIFT_NUMERIC, DRIFT_CATEGORICAL, drift_params, label)
    paths = write_report(report, out_dir)
    paths["prom"] = write_textfile(report.to_dict(), out_dir / "drift.prom")
    log.info(
        "Drift %s: %d/%d features, share=%.2f, dataset_drift=%s",
        label,
        report.n_drifted,
        len(report.features),
        report.share_drifted,
        report.dataset_drift,
    )
    return report, paths


def main() -> None:
    """CLI: ``python -m hotel_mlops.monitoring.check --batch data/incoming/x.parquet``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", default=None, help="parquet file (default: production period)")
    parser.add_argument("--out", default="reports/drift")
    parser.add_argument("--label", default=None)
    args = parser.parse_args()

    params = load_params()
    processed = path(params["data"]["processed_dir"])
    reference = pd.read_parquet(processed / "train.parquet")
    batch_path = Path(args.batch) if args.batch else processed / "production.parquet"
    batch = pd.read_parquet(batch_path)
    label = args.label or batch_path.stem.replace("batch_", "")
    report, _ = run_check(batch, reference, params["drift"], path(args.out), label)
    print(
        f"{report.n_drifted}/{len(report.features)} drifted, dataset_drift={report.dataset_drift}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
