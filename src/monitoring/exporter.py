"""Expose drift results in the Prometheus / OpenMetrics text format.

Two ways out:

* ``write_textfile`` writes ``drift.prom`` (node-exporter textfile collector format)
* ``DriftCollector`` is registered by the API, so ``GET /metrics`` always serves
  the latest drift report next to the request metrics
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from prometheus_client import CollectorRegistry, Gauge, write_to_textfile
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector


def _metric_families(report: dict[str, Any]) -> list[GaugeMetricFamily]:
    """Convert a drift report into Prometheus gauges."""
    share = GaugeMetricFamily("hotel_drift_share", "Share of monitored features flagged as drifted")
    share.add_metric([], float(report["share_drifted"]))
    detected = GaugeMetricFamily(
        "hotel_drift_detected", "1 when the share of drifted features is above the threshold"
    )
    detected.add_metric([], 1.0 if report["dataset_drift"] else 0.0)
    threshold = GaugeMetricFamily(
        "hotel_drift_share_threshold", "Share of drifted features that triggers retraining"
    )
    threshold.add_metric([], float(report["thresholds"]["share_critical"]))
    psi = GaugeMetricFamily("hotel_drift_feature_psi", "PSI per feature", labels=["feature"])
    drifted = GaugeMetricFamily(
        "hotel_drift_feature_drifted", "1 if the feature drifted", labels=["feature"]
    )
    for f in report["features"]:
        psi.add_metric([f["feature"]], float(f["psi"]))
        drifted.add_metric([f["feature"]], 1.0 if f["drifted"] else 0.0)
    rows = GaugeMetricFamily("hotel_drift_batch_rows", "Rows in the last monitored batch")
    rows.add_metric([], float(report["current_rows"]))
    return [share, detected, threshold, psi, drifted, rows]


class DriftCollector(Collector):
    """Reads the latest drift JSON at scrape time (no restart needed)."""

    def __init__(self, latest_json: Path) -> None:
        """Remember where the latest drift JSON is written; it may not exist yet."""
        self.latest_json = Path(latest_json)

    def collect(self) -> Iterator[GaugeMetricFamily]:
        """Yield the drift gauges, or nothing if the report is missing or unreadable."""
        if not self.latest_json.exists():
            return
        try:
            report = json.loads(self.latest_json.read_text())
        except (OSError, json.JSONDecodeError):
            return
        yield from _metric_families(report)


def write_textfile(report: dict[str, Any], out: Path) -> Path:
    """Write the drift gauges to a ``.prom`` file."""
    registry = CollectorRegistry()
    share = Gauge("hotel_drift_share", "Share of drifted features", registry=registry)
    share.set(report["share_drifted"])
    detected = Gauge("hotel_drift_detected", "Dataset drift detected", registry=registry)
    detected.set(1 if report["dataset_drift"] else 0)
    psi = Gauge("hotel_drift_feature_psi", "PSI per feature", ["feature"], registry=registry)
    for f in report["features"]:
        psi.labels(feature=f["feature"]).set(f["psi"])
    out.parent.mkdir(parents=True, exist_ok=True)
    write_to_textfile(str(out), registry)
    return out
