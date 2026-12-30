"""Drift statistics, reference selection, HTML report and Prometheus export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from prometheus_client import CollectorRegistry, generate_latest

from src.config import DRIFT_CATEGORICAL, DRIFT_NUMERIC
from src.data.prepare import clean
from src.monitoring import drift
from src.monitoring.check import run_check
from src.monitoring.exporter import DriftCollector, write_textfile
from src.monitoring.report import render_html, write_report

CFG = {
    "ks_alpha": 0.05,
    "chi2_alpha": 0.05,
    "psi_bins": 10,
    "psi_warning": 0.1,
    "psi_critical": 0.2,
    "share_critical": 0.3,
}
RNG = np.random.default_rng(1)


def test_psi_is_zero_for_identical_shares() -> None:
    """Identical distributions have a PSI of 0."""
    s = np.array([0.2, 0.3, 0.5])
    assert drift.psi_from_shares(s, s) == pytest.approx(0.0)


def test_psi_matches_formula() -> None:
    """PSI matches a hand-written calculation."""
    e, a = np.array([0.5, 0.5]), np.array([0.7, 0.3])
    expected = (0.7 - 0.5) * np.log(0.7 / 0.5) + (0.3 - 0.5) * np.log(0.3 / 0.5)
    assert drift.psi_from_shares(e, a) == pytest.approx(expected)


def test_psi_handles_empty_bins() -> None:
    """An empty bin does not produce an infinite PSI."""
    assert np.isfinite(drift.psi_from_shares(np.array([1.0, 0.0]), np.array([0.5, 0.5])))


def test_continuous_shift_is_critical() -> None:
    """A large mean shift is flagged as critical drift."""
    ref = pd.Series(RNG.normal(100, 20, 5000))
    cur = pd.Series(RNG.normal(140, 20, 3000))
    res = drift.feature_drift("adr", ref, cur, "numeric", CFG)
    assert res.test == "KS" and res.p_value < 0.001
    assert res.psi >= 0.2 and res.severity == "critical" and res.drifted


def test_same_distribution_is_stable() -> None:
    """Two samples of the same distribution are stable."""
    ref = pd.Series(RNG.normal(100, 20, 5000))
    cur = pd.Series(RNG.normal(100, 20, 3000))
    res = drift.feature_drift("adr", ref, cur, "numeric", CFG)
    assert res.psi < 0.1 and not res.drifted and res.severity == "stable"


def test_count_column_gets_one_bin_per_value() -> None:
    """Count columns get one bin per value, ending with ``N+``."""
    ref = pd.Series(RNG.choice([1, 2, 3], 3000, p=[0.2, 0.7, 0.1]))
    cur = pd.Series(RNG.choice([1, 2, 3, 7], 2000, p=[0.2, 0.6, 0.1, 0.1]))
    dist = drift.numeric_distribution(ref, cur)
    assert dist.labels[:3] == ["1", "2", "3+"]
    assert sum(dist.current) == pytest.approx(1.0)


def test_zero_inflated_column_uses_two_bins() -> None:
    """Mostly-zero columns are reduced to ``0`` and ``> 0``."""
    ref = pd.Series(np.where(RNG.random(5000) < 0.96, 0, RNG.integers(1, 300, 5000)))
    cur = pd.Series(np.where(RNG.random(2000) < 0.80, 0, RNG.integers(1, 300, 2000)))
    dist = drift.numeric_distribution(ref, cur)
    assert dist.labels == ["0", "> 0"]
    assert dist.current[1] > dist.reference[1]


def test_chi2_detects_category_shift_and_groups_rare() -> None:
    """A category shift is significant and a frequent new category stays visible."""
    ref = pd.Series(RNG.choice(["A", "B", "C"], 4000, p=[0.6, 0.3, 0.1]))
    cur = pd.Series(RNG.choice(["A", "B", "C", "Z"], 3000, p=[0.3, 0.3, 0.1, 0.3]))
    stat, p = drift.chi2_test(ref, cur)
    assert stat > 0 and p < 0.001
    dist = drift.categorical_distribution(ref, cur)
    assert "Z" in dist.labels  # new frequent category kept visible


def test_chi2_single_category_is_neutral() -> None:
    """A single category gives statistic 0 and p-value 1."""
    s = pd.Series(["A"] * 50)
    assert drift.chi2_test(s, s) == (0.0, 1.0)


def test_select_reference_seasonal_and_fallback(raw_df: pd.DataFrame) -> None:
    """The reference uses the same months, or everything when too few rows match."""
    ref = clean(raw_df)
    batch = ref[ref["arrival_date_month"] == "July"]
    picked = drift.select_reference(ref, batch, "seasonal", min_rows=10)
    assert set(picked["arrival_date_month"]) == {"July"}
    fallback = drift.select_reference(ref, batch, "seasonal", min_rows=10_000)
    assert len(fallback) == len(ref)
    sampled = drift.select_reference(ref, batch, "full", max_rows=100)
    assert len(sampled) == 100


def _shifted(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return clean bookings and a copy with five features strongly shifted."""
    df = clean(raw_df)
    cur = df.copy()
    cur["adr"] = cur["adr"] * 1.8
    cur["lead_time"] = cur["lead_time"] * 2 + 50
    cur["deposit_type"] = "Non Refund"
    cur["market_segment"] = "Online TA"
    cur["customer_type"] = "Group"
    return df, cur


def test_detect_drift_flags_dataset(raw_df: pd.DataFrame) -> None:
    """Enough shifted features flag the whole dataset."""
    ref, cur = _shifted(raw_df)
    report = drift.detect_drift(ref, cur, DRIFT_NUMERIC, DRIFT_CATEGORICAL, CFG, "test")
    assert report.dataset_drift and report.share_drifted >= 0.3
    assert {"adr", "lead_time", "deposit_type"} <= set(report.drifted_features)
    assert report.features[0].psi == report.max_psi  # sorted by PSI
    assert json.dumps(report.to_dict())  # serialisable


def test_detect_drift_quiet_on_same_data(raw_df: pd.DataFrame) -> None:
    """Comparing a dataset with itself finds no drift."""
    df = clean(raw_df)
    report = drift.detect_drift(df, df, DRIFT_NUMERIC, DRIFT_CATEGORICAL, CFG)
    assert report.n_drifted == 0 and not report.dataset_drift


def test_report_html_and_history(raw_df: pd.DataFrame, tmp_path: Path) -> None:
    """Two reports build up the history and render the HTML page."""
    ref, cur = _shifted(raw_df)
    for label in ("2017-04", "2017-05 · crisis"):
        report = drift.detect_drift(ref, cur, DRIFT_NUMERIC, DRIFT_CATEGORICAL, CFG, label)
        paths = write_report(report, tmp_path)
    history = json.loads(paths["history"].read_text())
    assert [h["batch_label"] for h in history] == ["2017-04", "2017-05 · crisis"]
    page = paths["html"].read_text()
    assert "features drifted" in page and "retrain at 30%" in page and "<svg" in page
    assert json.loads(paths["json"].read_text())["dataset_drift"] is True


def test_render_html_calm_verdict(raw_df: pd.DataFrame) -> None:
    """A calm batch says so and hides the empty history."""
    df = clean(raw_df)
    report = drift.detect_drift(df, df, DRIFT_NUMERIC, DRIFT_CATEGORICAL, CFG, "calm")
    page = render_html(report, [])
    assert "Below the 30% threshold" in page and "Previous runs" not in page


def test_prometheus_textfile_and_collector(raw_df: pd.DataFrame, tmp_path: Path) -> None:
    """Both exports work; a missing or corrupt report is ignored."""
    ref, cur = _shifted(raw_df)
    report = drift.detect_drift(ref, cur, DRIFT_NUMERIC, DRIFT_CATEGORICAL, CFG)
    prom = write_textfile(report.to_dict(), tmp_path / "drift.prom").read_text()
    assert "hotel_drift_detected 1.0" in prom
    assert 'hotel_drift_feature_psi{feature="adr"}' in prom

    latest = tmp_path / "latest.json"
    registry = CollectorRegistry()
    collector = DriftCollector(latest)
    registry.register(collector)
    assert b"hotel_drift_share" not in generate_latest(registry)  # no report yet
    latest.write_text("{not json")
    assert b"hotel_drift_share" not in generate_latest(registry)
    latest.write_text(json.dumps(report.to_dict()))
    out = generate_latest(registry).decode()
    assert "hotel_drift_share_threshold 0.3" in out and "hotel_drift_feature_drifted" in out


def test_run_check_writes_every_format(project: Path) -> None:
    """A drift check writes HTML, JSON, history and Prometheus files."""
    train = pd.read_parquet(project / "data" / "processed" / "train.parquet")
    prod = pd.read_parquet(project / "data" / "processed" / "production.parquet")
    report, paths = run_check(
        prod, train, {**CFG, "reference_mode": "seasonal"}, project / "out", "x"
    )
    assert {"html", "json", "history", "prom"} <= set(paths)
    assert all(p.exists() for p in paths.values())
    assert report.current_rows == len(prod)
