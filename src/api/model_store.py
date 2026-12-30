"""Holds the serving model (champion) and the optional shadow model (challenger).

Models are swapped under a lock, so ``POST /reload`` replaces the model while
requests keep being served: no restart, no downtime.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.engineering import to_model_input

log = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    """A model with the metadata shown in /health and Prometheus."""

    model: Any
    version: str
    model_type: str
    source: str
    threshold: float = 0.5

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probability of cancellation for each row."""
        return self.model.predict_proba(to_model_input(df))[:, 1]


def _local(model_path: Path, meta_path: Path, label: str = "local") -> LoadedModel:
    """Load a joblib model, with its JSON metadata if the file exists."""
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    return LoadedModel(
        model=joblib.load(model_path),
        version=str(meta.get("registry_version", "local")),
        model_type=str(meta.get("model_type", "unknown")),
        source=label,
        threshold=float(meta.get("decision_threshold", 0.5)),
    )


def _from_registry(name: str, alias: str) -> LoadedModel | None:
    """Load the model behind an MLflow registry alias (None if the alias is absent)."""
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    from src.config import tracking_uri

    mlflow.set_tracking_uri(tracking_uri())
    try:
        mv = MlflowClient().get_model_version_by_alias(name, alias)
    except MlflowException:
        return None
    model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    return LoadedModel(
        model=model,
        version=str(mv.version),
        model_type=str((mv.tags or {}).get("model_type", "unknown")),
        source=f"mlflow:{alias}",
    )


class ModelStore:
    """Thread-safe container for the champion and shadow models."""

    def __init__(self) -> None:
        """Start empty: ``load`` must be called before serving."""
        self._lock = threading.Lock()
        self.champion: LoadedModel | None = None
        self.shadow: LoadedModel | None = None

    def load(self) -> None:
        """(Re)load models according to environment variables.

        ``MODEL_SOURCE=local``  -> ``MODEL_PATH`` (+ optional ``SHADOW_MODEL_PATH``)
        ``MODEL_SOURCE=mlflow`` -> ``models:/MODEL_NAME@champion`` and ``@challenger``
        """
        source = os.environ.get("MODEL_SOURCE", "local")
        champion, shadow = None, None
        if source == "mlflow":
            name = os.environ.get("MODEL_NAME", "hotel-cancel")
            champion = _from_registry(name, "champion")
            shadow = _from_registry(name, "challenger")
        else:
            model_path = Path(os.environ.get("MODEL_PATH", "models/model.joblib"))
            meta_path = Path(
                os.environ.get("MODEL_META", str(model_path.parent / "model_meta.json"))
            )
            if model_path.exists():
                champion = _local(model_path, meta_path)
            shadow_path = os.environ.get("SHADOW_MODEL_PATH")
            if shadow_path and Path(shadow_path).exists():
                shadow = _local(Path(shadow_path), Path(shadow_path).with_suffix(".json"), "shadow")
        if champion is None:
            log.warning("No champion model found (source=%s)", source)
        threshold = os.environ.get("DECISION_THRESHOLD")
        if champion is not None and threshold:
            champion.threshold = float(threshold)
        with self._lock:
            self.champion, self.shadow = champion, shadow
        log.info(
            "Serving %s, shadow %s",
            champion and champion.version,
            shadow and shadow.version,
        )

    def snapshot(self) -> tuple[LoadedModel | None, LoadedModel | None]:
        """Consistent (champion, shadow) pair for one request."""
        with self._lock:
            return self.champion, self.shadow
