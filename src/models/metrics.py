"""Classification metrics and the figures logged to MLflow and CML."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import style


def classification_metrics(
    y_true: np.ndarray | pd.Series, proba: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Compute the metrics used to compare models and gate promotion."""
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) > 1
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, proba)) if both_classes else float("nan"),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
    }


def plot_confusion_matrix(
    y_true: np.ndarray | pd.Series, proba: np.ndarray, threshold: float, out: Path, title: str
) -> Path:
    """Save a confusion matrix with counts and row percentages."""
    style.apply_matplotlib_style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    pred = (np.asarray(proba) >= threshold).astype(int)
    cm = confusion_matrix(np.asarray(y_true), pred, labels=[0, 1])
    share = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    cmap = LinearSegmentedColormap.from_list("acc", [style.PAPER, style.ACCENT_SOFT, style.ACCENT])

    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    labels = ["Kept", "Cancelled"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            color = style.PAPER if share[i, j] > 0.6 else style.INK
            ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j]:.0%}", ha="center", va="center", color=color)
    ax.set_title(title)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], highlight: str, out: Path) -> Path:
    """Overlay ROC curves; the highlighted model gets the accent colour."""
    style.apply_matplotlib_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.plot([0, 1], [0, 1], color=style.HAIRLINE, linestyle="--", linewidth=1)
    for name, (y_true, proba) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        is_main = name == highlight
        ax.plot(
            fpr,
            tpr,
            color=style.ACCENT if is_main else style.NEUTRAL_SERIES,
            linewidth=2.2 if is_main else 1.3,
            label=f"{name}  {auc:.3f}",
            zorder=3 if is_main else 2,
        )
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve, test set")
    ax.legend(loc="lower right")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_model_comparison(table: pd.DataFrame, highlight: str, out: Path) -> Path:
    """Horizontal bars of F1 / ROC-AUC / PR-AUC per candidate."""
    style.apply_matplotlib_style()
    import matplotlib.pyplot as plt

    metrics = ["f1", "roc_auc", "pr_auc"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(9, 2.6), sharey=True)
    for ax, metric in zip(axes, metrics):
        values = table[metric]
        colors = [style.ACCENT if m == highlight else style.NEUTRAL_SERIES for m in table.index]
        ax.barh(table.index, values, color=colors, height=0.55)
        for y, v in enumerate(values):
            ax.text(v + 0.01, y, f"{v:.3f}", va="center", color=style.TEXT_2, fontsize=9)
        ax.set_xlim(0, 1.12)
        ax.set_title(metric.replace("_", "-").upper() if metric != "f1" else "F1")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
