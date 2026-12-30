"""Prefect flow ``train-pipeline``: (re)train, register, promote, reload the API.

DAG::

    load_datasets -> validate -> train_candidate x N -> select_best
        -> register_and_promote -> save_local_model -> reload_api

On retraining, labelled production batches from ``data/incoming`` are added to
the training data (feedback loop). 30% of the most recent batch is held out so
the new model and the current champion are compared on the same recent data.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact
from prefect.cache_policies import NO_CACHE
from sklearn.model_selection import train_test_split

from src.config import TARGET, load_params, path
from src.data.schema import validate_prepared
from src.models import registry
from src.models.train import (
    CandidateResult,
    save_local,
    select_best,
    setup_mlflow,
    train_candidate,
)


@task(retries=3, retry_delay_seconds=5, cache_policy=NO_CACHE)
def load_datasets(
    processed_dir: Path, incoming_dir: Path, include_incoming: bool
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reference train/test plus labelled production batches, and a recent holdout."""
    logger = get_run_logger()
    train = pd.read_parquet(processed_dir / "train.parquet")
    test = pd.read_parquet(processed_dir / "test.parquet")
    batches = sorted(incoming_dir.glob("*.parquet"), key=lambda p: p.stat().st_mtime)
    if not include_incoming or not batches:
        logger.info("No production batches used; holdout = reference test set")
        return train, test, test

    latest = pd.read_parquet(batches[-1])
    older = [pd.read_parquet(b) for b in batches[:-1]]
    recent_train, holdout = train_test_split(
        latest, test_size=0.3, random_state=42, stratify=latest[TARGET]
    )
    train = pd.concat([train, *older, recent_train], ignore_index=True)
    logger.info(
        "Training on %d rows (%d production batches); recent holdout %d rows from %s",
        len(train),
        len(batches),
        len(holdout),
        batches[-1].name,
    )
    return train, test, holdout


@task(cache_policy=NO_CACHE)
def validate(df: pd.DataFrame, name: str) -> int:
    """Schema check before training (fails the flow on bad data)."""
    validate_prepared(df)
    return len(df)


@task(retries=1, retry_delay_seconds=10, cache_policy=NO_CACHE)
def train_one(
    name: str,
    train_params: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int,
    reason: str,
) -> CandidateResult:
    """Fit and log one candidate to MLflow."""
    return train_candidate(
        name,
        train_params.get(name, {}),
        train_df,
        test_df,
        train_params.get("decision_threshold", 0.5),
        random_state,
        {"pipeline": "prefect", "trigger": reason},
        path("reports", "figures", "prefect"),
    )


@task(cache_policy=NO_CACHE)
def pick_best(results: list[CandidateResult], metric: str) -> CandidateResult:
    """Highest score on the test set wins the right to challenge the champion."""
    best = select_best(results, metric)
    get_run_logger().info("Best candidate: %s (%s=%.4f)", best.name, metric, best.metrics[metric])
    return best


@task(retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def register_and_promote(
    best: CandidateResult, holdout: pd.DataFrame, params: dict[str, Any], reason: str
) -> dict[str, Any]:
    """Register the best model, then champion vs challenger on the recent holdout."""
    mp, tp = params["mlflow"], params["train"]
    version = registry.register(
        best.model_uri,
        mp["model_name"],
        {
            "model_type": best.name,
            "run_id": best.run_id,
            "trigger": reason,
            "test_f1": round(best.metrics["f1"], 4),
        },
    )
    return registry.promote_if_better(
        mp["model_name"],
        version,
        best.model,
        holdout,
        tp["decision_threshold"],
        tp["selection_metric"],
        mp.get("promotion_tolerance", 0.0),
    )


@task(cache_policy=NO_CACHE)
def save_local_model(
    best: CandidateResult, decision: dict[str, Any], params: dict[str, Any]
) -> str | None:
    """Refresh models/model.joblib when the new model became champion."""
    if not decision["promoted"]:
        return None
    meta = {
        "model_name": params["mlflow"]["model_name"],
        "model_type": best.name,
        "registry_version": decision["candidate_version"],
        "run_id": best.run_id,
        "decision_threshold": params["train"]["decision_threshold"],
        "holdout_score": decision["candidate_score"],
    }
    return str(save_local(best.model, meta, path("models")))


@task(retries=3, retry_delay_seconds=5, cache_policy=NO_CACHE)
def reload_api(api_url: str) -> dict[str, Any]:
    """Ask the running API to hot-swap to the new champion."""
    resp = requests.post(f"{api_url.rstrip('/')}/reload", timeout=30)
    resp.raise_for_status()
    return resp.json()


@flow(name="train-pipeline", log_prints=True)
def training_flow(
    reason: str = "manual",
    include_incoming: bool = True,
    candidates: list[str] | None = None,
    api_url: str | None = None,
) -> dict[str, Any]:
    """Train candidates, promote the best if it beats the champion, reload the API."""
    params = load_params()
    tp = dict(params["train"])
    if candidates:
        tp["candidates"] = candidates
    setup_mlflow(params["mlflow"]["experiment"])

    train_df, test_df, holdout = load_datasets(
        path(params["data"]["processed_dir"]), path("data", "incoming"), include_incoming
    )
    validate(train_df, "train")
    validate(holdout, "holdout")

    results = [
        train_one(name, tp, train_df, test_df, params["data"]["random_state"], reason)
        for name in tp["candidates"]
    ]
    best = pick_best(results, tp["selection_metric"])
    decision = register_and_promote(best, holdout, params, reason)
    save_local_model(best, decision, params)

    api_url = api_url or os.environ.get("API_URL")
    if decision["promoted"] and api_url:
        try:
            reload_api(api_url)
        except Exception as exc:  # noqa: BLE001 - the model is registered either way
            get_run_logger().warning("API reload failed: %s", exc)

    champ = decision["champion_score"]
    outcome = "promoted to champion" if decision["promoted"] else "kept as challenger (shadow)"
    create_markdown_artifact(
        key="promotion-decision",
        markdown=(
            f"### Retraining ({reason})\n\n"
            f"| | Version | Holdout {decision['metric']} |\n|---|---|---|\n"
            f"| Candidate ({best.name}) | {decision['candidate_version']} "
            f"| {decision['candidate_score']:.4f} |\n"
            f"| Previous champion | {decision['champion_version'] or '-'} "
            f"| {'-' if champ is None else f'{champ:.4f}'} |\n\n"
            f"**Decision:** {outcome}"
        ),
        description="Champion vs challenger on the recent holdout",
    )
    return decision
