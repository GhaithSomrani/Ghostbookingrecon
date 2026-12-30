"""MLflow Model Registry helpers: register, load by alias, gated promotion.

Aliases replace the deprecated Staging / Production stages:

* ``champion``   -> serves production traffic   (= "Production")
* ``challenger`` -> runs in shadow mode          (= "Staging")
* ``previous``   -> last champion, for rollback
"""

from __future__ import annotations

import logging
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.pipeline import Pipeline

from src.config import TARGET
from src.features.engineering import to_model_input
from src.models.metrics import classification_metrics

log = logging.getLogger(__name__)

CHAMPION = "champion"
CHALLENGER = "challenger"
PREVIOUS = "previous"


def register(model_uri: str, name: str, tags: dict[str, Any] | None = None) -> str:
    """Register a logged model and return the new version number."""
    mv = mlflow.register_model(model_uri, name)
    client = MlflowClient()
    for key, value in (tags or {}).items():
        client.set_model_version_tag(name, mv.version, key, str(value))
    return str(mv.version)


def alias_version(name: str, alias: str) -> str | None:
    """Version currently holding ``alias``, or None."""
    try:
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def load_by_alias(name: str, alias: str) -> Pipeline | None:
    """Load the sklearn pipeline behind ``models:/name@alias`` (None if absent)."""
    if alias_version(name, alias) is None:
        return None
    return mlflow.sklearn.load_model(f"models:/{name}@{alias}")


def promote_if_better(
    name: str,
    candidate_version: str,
    candidate_model: Pipeline,
    holdout: pd.DataFrame,
    threshold: float = 0.5,
    metric: str = "f1",
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Compare candidate and champion on the same holdout and move aliases.

    The candidate becomes ``champion`` when it scores at least
    ``champion - tolerance``; otherwise it becomes ``challenger`` (shadow).
    """
    client = MlflowClient()
    X, y = to_model_input(holdout), holdout[TARGET]
    cand_score = classification_metrics(y, candidate_model.predict_proba(X)[:, 1], threshold)[
        metric
    ]

    champ_version = alias_version(name, CHAMPION)
    champ_score = None
    if champ_version is not None and champ_version != candidate_version:
        champion = load_by_alias(name, CHAMPION)
        champ_score = classification_metrics(y, champion.predict_proba(X)[:, 1], threshold)[metric]

    promoted = champ_score is None or cand_score >= champ_score - tolerance
    if promoted:
        if champ_version is not None and champ_version != candidate_version:
            client.set_registered_model_alias(name, PREVIOUS, champ_version)
        client.set_registered_model_alias(name, CHAMPION, candidate_version)
        try:
            client.delete_registered_model_alias(name, CHALLENGER)
        except MlflowException:
            pass
    else:
        client.set_registered_model_alias(name, CHALLENGER, candidate_version)

    client.set_model_version_tag(name, candidate_version, f"holdout_{metric}", f"{cand_score:.4f}")
    decision = {
        "candidate_version": candidate_version,
        "candidate_score": round(cand_score, 4),
        "champion_version": champ_version,
        "champion_score": None if champ_score is None else round(champ_score, 4),
        "metric": metric,
        "promoted": promoted,
        "alias": CHAMPION if promoted else CHALLENGER,
    }
    log.info("Promotion decision: %s", decision)
    return decision
