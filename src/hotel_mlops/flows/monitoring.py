"""Prefect flow ``drift-monitoring``: nightly drift check, retraining on alert.

DAG::

    load_reference + load_batch -> check_drift -> publish_summary
        -> (drift >= threshold) trigger retraining

``trigger_mode``:

* ``deployment`` (scheduled runs): starts the ``train-pipeline/hotel-retrain``
  deployment on the work pool, so retraining runs as its own flow run.
* ``subflow`` (local demo, tests): runs the training flow inline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from prefect.artifacts import create_markdown_artifact

from hotel_mlops.config import load_params, path
from hotel_mlops.monitoring.check import run_check

RETRAIN_DEPLOYMENT = "train-pipeline/hotel-retrain"


@task(retries=3, retry_delay_seconds=5, cache_policy=NO_CACHE)
def load_reference(processed_dir: Path) -> pd.DataFrame:
    """Reference period the model was trained on."""
    return pd.read_parquet(processed_dir / "train.parquet")


@task(retries=3, retry_delay_seconds=5, cache_policy=NO_CACHE)
def load_batch(batch_path: str | None, incoming_dir: Path) -> tuple[pd.DataFrame, str]:
    """The batch to audit: the given file, or the newest file in data/incoming."""
    if batch_path:
        p = Path(batch_path)
    else:
        files = sorted(incoming_dir.glob("*.parquet"), key=lambda f: f.stat().st_mtime)
        if not files:
            raise FileNotFoundError(f"No batch in {incoming_dir}. Run the simulator first.")
        p = files[-1]
    label = p.stem.replace("batch_", "").replace("_none", "").replace("_", " · ")
    return pd.read_parquet(p), label


@task(cache_policy=NO_CACHE)
def check_drift(
    batch: pd.DataFrame, reference: pd.DataFrame, drift_params: dict, out_dir: Path, label: str
) -> dict[str, Any]:
    """KS / chi-squared / PSI per feature; writes HTML, JSON and .prom."""
    report, paths = run_check(batch, reference, drift_params, out_dir, label)
    return {
        "label": label,
        "n_drifted": report.n_drifted,
        "n_features": len(report.features),
        "share_drifted": report.share_drifted,
        "dataset_drift": report.dataset_drift,
        "threshold": report.thresholds["share_critical"],
        "top": [(f.feature, f.psi, f.drifted) for f in report.features[:6]],
        "html": str(paths["html"]),
    }


@task(cache_policy=NO_CACHE)
def publish_summary(summary: dict[str, Any]) -> None:
    """Markdown artifact shown in the Prefect UI for this run."""
    rows = "\n".join(
        f"| {name} | {psi:.3f} | {'drifted' if drifted else 'stable'} |"
        for name, psi, drifted in summary["top"]
    )
    verdict = "retraining triggered" if summary["dataset_drift"] else "no action"
    create_markdown_artifact(
        key="drift-summary",
        markdown=(
            f"### Drift check, batch {summary['label']}\n\n"
            f"**{summary['n_drifted']} of {summary['n_features']} features drifted** "
            f"({summary['share_drifted']:.0%}, threshold {summary['threshold']:.0%}): {verdict}\n\n"
            f"| Feature | PSI | Status |\n|---|---|---|\n{rows}\n\n"
            f"Full report: `{summary['html']}`"
        ),
        description="Drift summary",
    )


@task(retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def trigger_retraining_deployment(reason: str) -> str:
    """Start the retraining deployment without waiting for it to finish."""
    from prefect.deployments import run_deployment

    run = run_deployment(RETRAIN_DEPLOYMENT, parameters={"reason": reason}, timeout=0)
    return str(run.id)


@flow(name="drift-monitoring", log_prints=True)
def monitoring_flow(
    batch_path: str | None = None,
    trigger_mode: str = "deployment",
    auto_retrain: bool = True,
) -> dict[str, Any]:
    """Audit the latest production batch and close the loop if drift is critical."""
    logger = get_run_logger()
    params = load_params()
    reference = load_reference(path(params["data"]["processed_dir"]))
    batch, label = load_batch(batch_path, path("data", "incoming"))
    summary = check_drift(batch, reference, params["drift"], path("reports", "drift"), label)
    publish_summary(summary)

    summary["retraining"] = None
    if summary["dataset_drift"] and auto_retrain:
        reason = f"drift {summary['share_drifted']:.0%} on {label}"
        logger.warning("Drift above threshold: %s. Starting retraining", reason)
        if trigger_mode == "deployment":
            summary["retraining"] = {"flow_run_id": trigger_retraining_deployment(reason)}
        else:
            from hotel_mlops.flows.training import training_flow

            summary["retraining"] = training_flow(reason=reason)
    else:
        logger.info(
            "Drift below threshold (%.0f%%): champion keeps serving", summary["share_drifted"] * 100
        )
    return summary
