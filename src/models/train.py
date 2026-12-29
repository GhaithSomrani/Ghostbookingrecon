"""DVC stage ``train``: fit every candidate, log it to MLflow, register the best.

The same functions are reused by the Prefect retraining flow, so a model trained
by DVC and one retrained after drift go through identical code.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from mlflow.models import infer_signature

from src.config import NUMERIC_INPUTS, TARGET, load_params, path, tracking_uri
from src.features.engineering import to_model_input
from src.features.pipeline import build_pipeline
from src.models import registry
from src.models.metrics import (
    classification_metrics,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc,
)

log = logging.getLogger(__name__)


def skops_trusted_types(model: Any) -> list[str]:
    """Types skops must trust to reload ``model``.

    MLflow stores sklearn models with skops, which refuses to load any type not
    on an allow-list (no arbitrary pickle code). The list is computed from the
    pipeline we just fitted ourselves, so it only contains our feature function
    and the sklearn / xgboost internals of that pipeline.
    """
    import skops.io as sio

    return sorted(sio.get_untrusted_types(data=sio.dumps(model)))


@dataclass
class CandidateResult:
    """Outcome of training one candidate model."""

    name: str
    model: Any
    metrics: dict[str, float]
    run_id: str
    model_uri: str
    proba: Any = field(repr=False, default=None)


def model_requirements() -> list[str]:
    """Pinned runtime requirements stored with each MLflow model.

    Declared explicitly so MLflow does not spawn a subprocess to infer them.
    """
    from importlib.metadata import PackageNotFoundError, version

    reqs = []
    for pkg in ("scikit-learn", "xgboost", "pandas", "numpy", "skops"):
        try:
            reqs.append(f"{pkg}=={version(pkg)}")
        except PackageNotFoundError:
            reqs.append(pkg)
    return reqs


def setup_mlflow(experiment: str) -> None:
    """Point MLflow at the configured tracking server and experiment."""
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment)


def train_candidate(
    name: str,
    model_params: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    threshold: float = 0.5,
    random_state: int = 42,
    tags: dict[str, str] | None = None,
    figures_dir: Path | None = None,
) -> CandidateResult:
    """Fit one pipeline and log params, metrics, confusion matrix and model."""
    X_train, y_train = to_model_input(train_df), train_df[TARGET]
    X_test, y_test = to_model_input(test_df), test_df[TARGET]
    pipe = build_pipeline(name, model_params, random_state)

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"model_type": name, **(tags or {})})
        mlflow.log_params({**model_params, "decision_threshold": threshold})
        mlflow.log_params({"n_train": len(train_df), "n_test": len(test_df)})

        start = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start

        proba = pipe.predict_proba(X_test)[:, 1]
        metrics = classification_metrics(y_test, proba, threshold)
        mlflow.log_metrics({**metrics, "train_seconds": train_seconds})

        if figures_dir is not None:
            cm_path = plot_confusion_matrix(
                y_test,
                proba,
                threshold,
                figures_dir / f"confusion_matrix_{name}.png",
                f"{name}, test set",
            )
            mlflow.log_artifact(str(cm_path), artifact_path="figures")

        # numeric columns declared as doubles so the schema accepts missing values
        example = X_test.head(100).astype({c: "float64" for c in NUMERIC_INPUTS})
        signature = infer_signature(example, proba[:100])
        info = mlflow.sklearn.log_model(
            pipe,
            name="model",
            signature=signature,
            input_example=example.head(3),
            skops_trusted_types=skops_trusted_types(pipe),
            pip_requirements=model_requirements(),
        )
        log.info("%s: f1=%.4f roc_auc=%.4f", name, metrics["f1"], metrics["roc_auc"])
        return CandidateResult(name, pipe, metrics, run.info.run_id, info.model_uri, proba)


def train_all(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_params: dict[str, Any],
    random_state: int = 42,
    tags: dict[str, str] | None = None,
    figures_dir: Path | None = None,
) -> list[CandidateResult]:
    """Train every candidate listed in ``configs/config.yaml``."""
    return [
        train_candidate(
            name,
            train_params.get(name, {}),
            train_df,
            test_df,
            train_params.get("decision_threshold", 0.5),
            random_state,
            tags,
            figures_dir,
        )
        for name in train_params["candidates"]
    ]


def select_best(results: list[CandidateResult], metric: str = "f1") -> CandidateResult:
    """Pick the candidate with the highest ``metric``."""
    return max(results, key=lambda r: r.metrics[metric])


def save_local(model: Any, meta: dict[str, Any], models_dir: Path) -> Path:
    """Write the model file baked into the Docker image, plus its metadata."""
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "model.joblib"
    joblib.dump(model, model_path)
    (models_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    return model_path


def run(params: dict[str, Any], tags: dict[str, str] | None = None) -> dict[str, Any]:
    """Full training stage: candidates -> MLflow -> registry -> local artefacts."""
    data_dir = path(params["data"]["processed_dir"])
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    tp, mp = params["train"], params["mlflow"]
    figures = path("reports", "figures")

    setup_mlflow(mp["experiment"])
    results = train_all(
        train_df,
        test_df,
        tp,
        params["data"]["random_state"],
        {"pipeline": "dvc", **(tags or {})},
        figures,
    )
    best = select_best(results, tp["selection_metric"])

    version = registry.register(
        best.model_uri,
        mp["model_name"],
        {"model_type": best.name, "run_id": best.run_id, "test_f1": round(best.metrics["f1"], 4)},
    )
    decision = registry.promote_if_better(
        mp["model_name"],
        version,
        best.model,
        test_df,
        tp["decision_threshold"],
        tp["selection_metric"],
        mp.get("promotion_tolerance", 0.0),
    )

    table = pd.DataFrame({r.name: r.metrics for r in results}).T.round(4)
    plot_model_comparison(table, best.name, figures / "model_comparison.png")
    plot_roc(
        {r.name: (test_df[TARGET].to_numpy(), r.proba) for r in results},
        best.name,
        figures / "roc_curve.png",
    )
    meta = {
        "model_name": mp["model_name"],
        "model_type": best.name,
        "registry_version": version,
        "run_id": best.run_id,
        "decision_threshold": tp["decision_threshold"],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_metrics": {k: round(v, 4) for k, v in best.metrics.items()},
    }
    save_local(best.model, meta, path("models"))
    summary = {"best": best.name, "candidates": table.to_dict(orient="index"), **decision}
    path("reports").mkdir(exist_ok=True)
    path("reports", "model_comparison.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    """CLI entry point used by ``dvc.yaml``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default=None)
    args = parser.parse_args()
    summary = run(load_params(args.params))
    print(json.dumps({k: summary[k] for k in ("best", "candidate_version", "promoted")}))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
