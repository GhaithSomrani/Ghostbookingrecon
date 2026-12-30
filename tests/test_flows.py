"""Prefect flows run end to end against a throwaway Prefect API."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from prefect.testing.utilities import prefect_test_harness

from src import config
from src.monitoring import simulate


@pytest.fixture(scope="module", autouse=True)
def prefect_api() -> Iterator[None]:
    """Run this module's flows against a temporary Prefect server."""
    with prefect_test_harness(server_startup_timeout=120):
        yield


def _batch(project: Path, scenario: str) -> str:
    """Save a simulated 2017 batch to data/incoming and return its path."""
    prod = pd.read_parquet(project / "data" / "processed" / "production.parquet")
    batch = simulate.make_batch(prod, None, scenario)
    return str(simulate.save_batch(batch, project / "data" / "incoming", None, scenario))


def test_training_flow_without_incoming_data(trained_project: Path) -> None:
    """The training flow registers a new version from reference data alone."""
    from src.flows.training import training_flow

    decision = training_flow(reason="test", include_incoming=False, candidates=["logreg"])
    assert decision["candidate_version"] == "2"
    assert decision["metric"] == "f1"


def test_monitoring_calm_batch_does_not_retrain(trained_project: Path) -> None:
    """A batch without injected drift writes a report and does not retrain."""
    from src.flows.monitoring import monitoring_flow

    path = _batch(trained_project, "none")
    summary = monitoring_flow(batch_path=path, trigger_mode="subflow")
    assert summary["retraining"] is None
    assert (trained_project / "reports" / "drift" / "drift_report.html").exists()


def test_monitoring_drift_triggers_retraining(
    trained_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crisis batch triggers retraining, even if the API cannot be reloaded."""
    from src.flows import training
    from src.flows.monitoring import monitoring_flow

    # keep the retraining fast: one candidate only
    params = config.load_params()
    params["train"]["candidates"] = ["xgboost"]
    monkeypatch.setattr(training, "load_params", lambda: params)
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")  # unreachable: reload failure is tolerated

    _batch(trained_project, "crisis")
    summary = monitoring_flow(trigger_mode="subflow")  # newest file in data/incoming
    assert summary["dataset_drift"] is True
    decision = summary["retraining"]
    assert decision["candidate_version"] == "2"
    assert decision["alias"] in {"champion", "challenger"}


def test_monitoring_without_batches_fails(trained_project: Path) -> None:
    """Monitoring fails clearly when there is no batch to check."""
    from src.flows.monitoring import monitoring_flow

    with pytest.raises(FileNotFoundError):
        monitoring_flow(trigger_mode="subflow")
