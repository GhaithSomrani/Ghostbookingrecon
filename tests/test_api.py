"""Inference API: schema validation, predictions, reload, shadow, metrics."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main as api
from src.api.schemas import Booking

EXAMPLE = Booking.model_config["json_schema_extra"]["example"]


@pytest.fixture
def client(trained_project: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """API client serving the model trained on synthetic data, without a shadow."""
    models = trained_project / "models"
    monkeypatch.setenv("MODEL_SOURCE", "local")
    monkeypatch.setenv("MODEL_PATH", str(models / "model.joblib"))
    monkeypatch.delenv("SHADOW_MODEL_PATH", raising=False)
    monkeypatch.delenv("DECISION_THRESHOLD", raising=False)
    with TestClient(api.app) as c:
        yield c


def test_health(client: TestClient) -> None:
    """/health reports the loaded model, its version and its source."""
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"] == "1" and body["model_source"] == "local"


def test_predict_returns_decision(client: TestClient) -> None:
    """A valid booking gets a probability, a risk level and a consistent decision."""
    resp = client.post("/predict", json=EXAMPLE)
    assert resp.status_code == 200
    body = resp.json()
    assert 0 <= body["cancel_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert body["will_cancel"] == (body["cancel_probability"] >= 0.5)
    assert body["recommended_action"]


@pytest.mark.parametrize(
    "patch",
    [
        {"hotel": "Motel"},
        {"lead_time": -1},
        {"adr": 99999},
        {"country": "portugal"},
        {"reserved_room_type": "Z"},
        {"unexpected_field": 1},
    ],
)
def test_invalid_bookings_rejected(client: TestClient, patch: dict[str, Any]) -> None:
    """Out-of-range, malformed or unknown fields return 422."""
    assert client.post("/predict", json={**EXAMPLE, **patch}).status_code == 422


def test_missing_required_field_rejected(client: TestClient) -> None:
    """A booking without ``deposit_type`` returns 422."""
    body = {k: v for k, v in EXAMPLE.items() if k != "deposit_type"}
    assert client.post("/predict", json=body).status_code == 422


def test_batch_prediction(client: TestClient) -> None:
    """A batch returns one prediction per booking."""
    resp = client.post("/predict/batch", json={"bookings": [EXAMPLE, {**EXAMPLE, "lead_time": 5}]})
    body = resp.json()
    assert resp.status_code == 200 and body["count"] == 2 and len(body["predictions"]) == 2


def test_batch_limits(client: TestClient) -> None:
    """Empty batches and batches above 1,000 bookings return 422."""
    assert client.post("/predict/batch", json={"bookings": []}).status_code == 422
    assert client.post("/predict/batch", json={"bookings": [EXAMPLE] * 1001}).status_code == 422


def test_metrics_expose_traffic_and_drift(client: TestClient, trained_project: Path) -> None:
    """/metrics serves request metrics next to the latest drift report."""
    latest = trained_project / "latest.json"
    latest.write_text(
        json.dumps(
            {
                "share_drifted": 0.375,
                "dataset_drift": True,
                "thresholds": {"share_critical": 0.3},
                "current_rows": 100,
                "features": [{"feature": "adr", "psi": 1.4, "drifted": True}],
            }
        )
    )
    api.drift_collector.latest_json = latest
    client.post("/predict", json=EXAMPLE)
    text = client.get("/metrics").text
    assert "hotel_predictions_total" in text
    assert "hotel_request_latency_seconds_bucket" in text
    assert "hotel_model_info{model_type=" in text
    assert "hotel_drift_share 0.375" in text
    assert 'hotel_drift_feature_psi{feature="adr"} 1.4' in text


def test_reload_and_shadow(
    client: TestClient, trained_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/reload picks up a shadow model and a new threshold; the shadow scores traffic."""
    models = trained_project / "models"
    shutil.copy(models / "model.joblib", models / "shadow.joblib")
    monkeypatch.setenv("SHADOW_MODEL_PATH", str(models / "shadow.joblib"))
    monkeypatch.setenv("DECISION_THRESHOLD", "0.4")
    body = client.post("/reload").json()
    assert body["shadow_version"] == "local"  # shadow has no metadata file
    before = api.SHADOW_SCORED._value.get()
    client.post("/predict/batch", json={"bookings": [EXAMPLE] * 3})
    assert api.SHADOW_SCORED._value.get() == before + 3
    _, _ = api.store.snapshot()
    assert api.store.champion.threshold == 0.4


def test_broken_shadow_never_breaks_serving(client: TestClient) -> None:
    """A crashing shadow model does not affect the response."""

    class Broken:
        """Shadow model that always fails."""

        threshold = 0.5
        version = "x"

        def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
            """Raise, as a corrupt model would."""
            raise RuntimeError("boom")

    api.store.shadow = Broken()
    assert client.post("/predict", json=EXAMPLE).status_code == 200
    api.store.shadow = None


def test_no_model_gives_503(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without a model the API is degraded and /predict returns 503."""
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    assert client.post("/reload").json()["status"] == "degraded"
    assert client.post("/predict", json=EXAMPLE).status_code == 503


def test_registry_mode_serves_champion(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``MODEL_SOURCE=mlflow`` the API serves the registry champion."""
    monkeypatch.setenv("MODEL_SOURCE", "mlflow")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    body = client.post("/reload").json()
    assert body["model_source"] == "mlflow:champion" and body["model_version"] == "1"
    assert client.post("/predict", json=EXAMPLE).json()["model_version"] == "1"
