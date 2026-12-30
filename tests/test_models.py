"""Training, MLflow logging, registry promotion and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src import config
from src.config import TARGET
from src.models import evaluate, registry
from src.models.metrics import classification_metrics
from src.models.train import CandidateResult, select_best


def test_classification_metrics_perfect_and_threshold() -> None:
    """Perfect scores give 1.0; one false alarm out of two gives a 50% FPR."""
    y = np.array([0, 0, 1, 1])
    m = classification_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert m["f1"] == 1.0 and m["roc_auc"] == 1.0 and m["false_positive_rate"] == 0.0
    m2 = classification_metrics(y, np.array([0.1, 0.6, 0.8, 0.9]), 0.5)
    assert m2["false_positive_rate"] == 0.5


def test_classification_metrics_single_class_has_nan_auc() -> None:
    """ROC-AUC is NaN when only one class is present."""
    m = classification_metrics(np.array([1, 1]), np.array([0.7, 0.9]))
    assert np.isnan(m["roc_auc"])


def test_select_best_uses_metric() -> None:
    """The winner depends on the chosen metric."""
    a = CandidateResult("a", None, {"f1": 0.7, "roc_auc": 0.95}, "r1", "u1")
    b = CandidateResult("b", None, {"f1": 0.8, "roc_auc": 0.90}, "r2", "u2")
    assert select_best([a, b], "f1").name == "b"
    assert select_best([a, b], "roc_auc").name == "a"


def test_train_stage_logs_registers_and_saves(trained_project: Path) -> None:
    """Training logs three runs, registers a champion and saves model and figures."""
    summary = json.loads((trained_project / "reports" / "model_comparison.json").read_text())
    assert summary["best"] in {"logreg", "random_forest", "xgboost"}
    assert summary["promoted"] is True and summary["alias"] == "champion"
    assert set(summary["candidates"]) == {"logreg", "random_forest", "xgboost"}

    meta = json.loads((trained_project / "models" / "model_meta.json").read_text())
    assert meta["registry_version"] == "1"
    assert (trained_project / "models" / "model.joblib").exists()
    for fig in ("model_comparison.png", "roc_curve.png"):
        assert (trained_project / "reports" / "figures" / fig).stat().st_size > 1000

    mlflow.set_tracking_uri(config.tracking_uri())
    runs = mlflow.search_runs(experiment_names=["test-exp"])
    assert len(runs) == 3
    assert {"metrics.f1", "metrics.roc_auc", "params.decision_threshold"} <= set(runs.columns)
    assert registry.alias_version("test-model", "champion") == "1"


def test_champion_reloads_from_registry(trained_project: Path) -> None:
    """The champion can be reloaded and used; an absent alias gives None."""
    mlflow.set_tracking_uri(config.tracking_uri())
    model = registry.load_by_alias("test-model", "champion")
    test = pd.read_parquet(trained_project / "data" / "processed" / "test.parquet")
    from src.features.engineering import to_model_input

    assert model.predict_proba(to_model_input(test)).shape[0] == len(test)
    assert registry.load_by_alias("test-model", "challenger") is None


def test_worse_candidate_becomes_challenger(trained_project: Path) -> None:
    """A weaker model becomes challenger and the champion stays."""
    mlflow.set_tracking_uri(config.tracking_uri())
    test = pd.read_parquet(trained_project / "data" / "processed" / "test.parquet")
    dumb = Pipeline([("model", DummyClassifier(strategy="prior"))])
    from src.features.engineering import to_model_input

    dumb.fit(to_model_input(test), test[TARGET])
    with mlflow.start_run():
        info = mlflow.sklearn.log_model(dumb, name="model", serialization_format="cloudpickle")
    version = registry.register(info.model_uri, "test-model", {"model_type": "dummy"})
    decision = registry.promote_if_better("test-model", version, dumb, test)
    assert decision["promoted"] is False and decision["alias"] == "challenger"
    assert registry.alias_version("test-model", "challenger") == version
    assert registry.alias_version("test-model", "champion") == "1"
    tags = MlflowClient().get_model_version("test-model", version).tags
    assert "holdout_f1" in tags


def test_better_candidate_replaces_champion_and_keeps_previous(trained_project: Path) -> None:
    """An equal or better model takes over and the old champion becomes ``previous``."""
    mlflow.set_tracking_uri(config.tracking_uri())
    from src.models import train

    train.run(config.load_params())  # same data -> same score -> promoted (tolerance 0)
    assert registry.alias_version("test-model", "champion") == "2"
    assert registry.alias_version("test-model", "previous") == "1"


def test_evaluate_stage_writes_metrics(trained_project: Path) -> None:
    """Evaluation writes test, 2017 and latency metrics plus the monthly figure."""
    metrics = evaluate.run(config.load_params())
    assert set(metrics) == {"test", "out_of_time", "latency_ms"}
    assert 0 <= metrics["test"]["f1"] <= 1
    assert metrics["latency_ms"]["p95"] > 0
    monthly = json.loads((trained_project / "reports" / "f1_by_month.json").read_text())
    assert monthly and {"month", "rows", "f1"} <= set(monthly[0])
    assert (trained_project / "reports" / "figures" / "f1_by_month.png").exists()
