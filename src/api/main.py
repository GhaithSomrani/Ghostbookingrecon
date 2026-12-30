"""Inference API.

Endpoints:

* ``GET  /health``         liveness + which model is serving
* ``POST /predict``        one booking
* ``POST /predict/batch``  up to 1,000 bookings
* ``POST /reload``         hot-swap to the latest champion (zero downtime)
* ``GET  /metrics``        Prometheus: traffic, latency, scores, shadow, drift

Run: ``uvicorn src.api.main:app --port 8000`` (Swagger UI at ``/docs``).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from src import __version__
from src.api.model_store import LoadedModel, ModelStore
from src.api.schemas import BatchRequest, BatchResponse, Booking, Health, Prediction
from src.monitoring.exporter import DriftCollector

log = logging.getLogger(__name__)

PREDICTIONS = Counter("hotel_predictions_total", "Bookings scored", ["risk_level"])
LATENCY = Histogram(
    "hotel_request_latency_seconds",
    "Time to score a request",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
SCORES = Histogram(
    "hotel_cancel_probability",
    "Distribution of predicted cancellation probabilities",
    buckets=tuple(i / 10 for i in range(1, 11)),
)
MODEL_INFO = Gauge(
    "hotel_model_info", "Model currently serving", ["version", "model_type", "source"]
)
SHADOW_SCORED = Counter("hotel_shadow_predictions_total", "Bookings also scored by the shadow")
SHADOW_DISAGREE = Counter(
    "hotel_shadow_disagreements_total", "Bookings where shadow and champion decisions differ"
)
RELOADS = Counter("hotel_model_reloads_total", "Successful model reloads")

DRIFT_JSON = Path(os.environ.get("DRIFT_LATEST_JSON", "reports/drift/latest.json"))
drift_collector = DriftCollector(DRIFT_JSON)
try:
    REGISTRY.register(drift_collector)
except ValueError:  # already registered (module re-import in tests)
    pass

store = ModelStore()


def _risk(p: float, threshold: float) -> tuple[str, str]:
    """Map a probability to (risk level, recommended action).

    High risk starts at ``threshold``, medium risk at 60% of it.
    """
    if p >= threshold:
        return "high", "Ask for a deposit or confirm by phone; room can be overbooked"
    if p >= threshold * 0.6:
        return "medium", "Send a reminder 7 days before arrival"
    return "low", "Standard confirmation"


def _publish_model_info() -> None:
    """Point the ``hotel_model_info`` gauge at the current champion."""
    MODEL_INFO.clear()
    champion, _ = store.snapshot()
    if champion is not None:
        MODEL_INFO.labels(champion.version, champion.model_type, champion.source).set(1)


def _score(bookings: list[Booking]) -> tuple[list[Prediction], LoadedModel]:
    """Score bookings with the champion, and with the shadow model when there is one.

    Returns the predictions and the model that made them.

    Raises:
        HTTPException: 503 if no model is loaded.
    """
    champion, shadow = store.snapshot()
    if champion is None:
        raise HTTPException(status_code=503, detail="No model loaded")
    df = pd.DataFrame([b.model_dump() for b in bookings])
    proba = champion.predict_proba(df)
    preds = []
    for p in proba:
        risk, action = _risk(float(p), champion.threshold)
        PREDICTIONS.labels(risk).inc()
        SCORES.observe(float(p))
        preds.append(
            Prediction(
                cancel_probability=round(float(p), 4),
                will_cancel=bool(p >= champion.threshold),
                risk_level=risk,
                recommended_action=action,
                model_version=champion.version,
            )
        )
    if shadow is not None:
        # Shadow deployment: the challenger scores the same traffic, its answer
        # is only measured, never returned to the caller.
        try:
            shadow_proba = shadow.predict_proba(df)
            SHADOW_SCORED.inc(len(df))
            SHADOW_DISAGREE.inc(
                int(((shadow_proba >= shadow.threshold) != (proba >= champion.threshold)).sum())
            )
        except Exception:  # noqa: BLE001 - a broken shadow must never break serving
            log.exception("Shadow model failed")
    return preds, champion


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load the models before the API starts taking requests."""
    store.load()
    _publish_model_info()
    yield


app = FastAPI(
    title="Hotel cancellation API",
    version=__version__,
    description="Scores hotel bookings by risk of cancellation.",
    lifespan=lifespan,
)


@app.get("/health", response_model=Health)
def health() -> Health:
    """Report whether a model is loaded, and which one is serving."""
    champion, shadow = store.snapshot()
    return Health(
        status="ok" if champion else "degraded",
        model_loaded=champion is not None,
        model_version=champion.version if champion else None,
        model_type=champion.model_type if champion else None,
        model_source=champion.source if champion else None,
        shadow_version=shadow.version if shadow else None,
    )


@app.post("/predict", response_model=Prediction)
def predict(booking: Booking) -> Prediction:
    """Score one booking."""
    start = time.perf_counter()
    preds, _ = _score([booking])
    LATENCY.labels("predict").observe(time.perf_counter() - start)
    return preds[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest) -> BatchResponse:
    """Score up to 1,000 bookings in one request."""
    start = time.perf_counter()
    preds, champion = _score(request.bookings)
    LATENCY.labels("predict_batch").observe(time.perf_counter() - start)
    return BatchResponse(predictions=preds, model_version=champion.version, count=len(preds))


@app.post("/reload", response_model=Health)
def reload() -> Health:
    """Reload the models without a restart and return the new health status."""
    store.load()
    _publish_model_info()
    RELOADS.inc()
    return health()


@app.get("/metrics")
def metrics() -> Response:
    """Expose all metrics in the Prometheus text format."""
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
