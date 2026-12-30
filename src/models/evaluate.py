"""DVC stage ``evaluate``: score the trained model in-time and out-of-time.

* ``test``            : held-out bookings from the reference period (2015-2016)
* ``out_of_time``     : 2017 bookings the model never saw, month by month
* ``latency``         : single-booking inference time, the API's hot path

Writes ``reports/metrics.json`` (tracked by ``dvc metrics``) and the figures
posted on every Pull Request by CML.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src import style
from src.config import TARGET, load_params, path
from src.features.engineering import to_model_input
from src.models.metrics import classification_metrics, plot_confusion_matrix

log = logging.getLogger(__name__)


def latency_ms(model: Pipeline, sample: pd.DataFrame, repeats: int = 200) -> dict[str, float]:
    """Median and p95 latency for one-row predictions, in milliseconds."""
    row = sample.head(1)
    model.predict_proba(row)  # warm-up
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_proba(row)
        timings.append((time.perf_counter() - start) * 1000)
    return {"p50": float(np.percentile(timings, 50)), "p95": float(np.percentile(timings, 95))}


def monthly_scores(model: Pipeline, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """F1 and ROC-AUC per arrival month."""
    rows = []
    for month, group in df.groupby(df["arrival_date"].dt.to_period("M")):
        proba = model.predict_proba(to_model_input(group))[:, 1]
        m = classification_metrics(group[TARGET], proba, threshold)
        rows.append(
            {"month": str(month), "rows": len(group), "f1": m["f1"], "roc_auc": m["roc_auc"]}
        )
    return pd.DataFrame(rows)


def plot_monthly(table: pd.DataFrame, reference_f1: float, out: Path) -> Path:
    """Line of monthly F1 against the in-time test score."""
    style.apply_matplotlib_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(table))
    ax.axhline(reference_f1, color=style.NEUTRAL_SERIES, linestyle="--", linewidth=1)
    ax.text(
        len(table) - 1,
        reference_f1 + 0.008,
        f"test set {reference_f1:.3f}",
        ha="right",
        color=style.MUTED,
        fontsize=9,
    )
    ax.plot(x, table["f1"], color=style.ACCENT, linewidth=2.2, marker="o", markersize=4)
    ax.set_xticks(x, [m[5:] for m in table["month"]])
    ax.set_xlabel("Arrival month, 2017")
    ax.set_ylabel("F1")
    ax.set_title("Out-of-time F1 by month")
    lo = min(table["f1"].min(), reference_f1)
    ax.set_ylim(max(0, lo - 0.08), min(1, max(table["f1"].max(), reference_f1) + 0.05))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def run(params: dict) -> dict:
    """Evaluate ``models/model.joblib`` and write metrics + figures."""
    data_dir = path(params["data"]["processed_dir"])
    threshold = params["train"]["decision_threshold"]
    model = joblib.load(path("models", "model.joblib"))
    test_df = pd.read_parquet(data_dir / "test.parquet")
    prod_df = pd.read_parquet(data_dir / "production.parquet")
    figures = path("reports", "figures")

    test_proba = model.predict_proba(to_model_input(test_df))[:, 1]
    prod_proba = model.predict_proba(to_model_input(prod_df))[:, 1]
    test_m = classification_metrics(test_df[TARGET], test_proba, threshold)
    prod_m = classification_metrics(prod_df[TARGET], prod_proba, threshold)
    lat = latency_ms(model, to_model_input(test_df))

    plot_confusion_matrix(
        test_df[TARGET],
        test_proba,
        threshold,
        figures / "confusion_matrix.png",
        "Champion, test set",
    )
    monthly = monthly_scores(model, prod_df, threshold)
    plot_monthly(monthly, test_m["f1"], figures / "f1_by_month.png")

    metrics = {
        "test": {k: round(v, 4) for k, v in test_m.items()},
        "out_of_time": {k: round(v, 4) for k, v in prod_m.items()},
        "latency_ms": {k: round(v, 2) for k, v in lat.items()},
    }
    path("reports", "metrics.json").write_text(json.dumps(metrics, indent=2))
    path("reports", "f1_by_month.json").write_text(
        json.dumps(monthly.round(4).to_dict(orient="records"), indent=2)
    )
    log.info("Evaluation: %s", metrics)
    return metrics


def main() -> None:
    """CLI entry point used by ``dvc.yaml``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default=None)
    args = parser.parse_args()
    run(load_params(args.params))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
