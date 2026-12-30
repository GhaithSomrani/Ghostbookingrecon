"""Build the Markdown report CML posts on every Pull Request.

    python scripts/cml_report.py --images-url <base URL of the published PNGs> > report.md

Sections: metrics vs master (``dvc metrics diff``), candidate comparison, the
champion's curves, out-of-time decay by month and the 2017 drift baseline.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPORTS = Path("reports")


def metrics_diff(base: str) -> str:
    """``dvc metrics diff`` against the base branch, as a Markdown table."""
    try:
        out = subprocess.run(
            ["dvc", "metrics", "diff", base, "--md", "--precision", "4"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return f"_Could not compute the diff against `{base}`: {exc}_"
    keep = [
        line
        for line in out.splitlines()
        if line.startswith("| Path")
        or line.startswith("|--")
        or any(k in line for k in ("test.", "out_of_time.", "latency_ms"))
    ]
    return "\n".join(keep) if len(keep) > 2 else "_No metric changed against the base branch._"


def candidates_table() -> str:
    """Markdown table of the candidate models, followed by the promotion decision."""
    data = json.loads((REPORTS / "model_comparison.json").read_text())
    rows = ["| Model | F1 | Precision | Recall | ROC-AUC | PR-AUC |", "|---|---|---|---|---|---|"]
    for name, m in data["candidates"].items():
        mark = " **(selected)**" if name == data["best"] else ""
        rows.append(
            f"| {name}{mark} | {m['f1']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
            f"| {m['roc_auc']:.4f} | {m['pr_auc']:.4f} |"
        )
    status = "promoted to **champion**" if data["promoted"] else "kept as **challenger**"
    rows.append("")
    rows.append(
        f"Registered as version {data['candidate_version']}, {status} "
        f"(holdout F1 {data['candidate_score']:.4f}"
        + (f" vs {data['champion_score']:.4f}" if data["champion_score"] is not None else "")
        + ")."
    )
    return "\n".join(rows)


def evaluation_block() -> str:
    """Markdown table of in-time and out-of-time scores, plus the latency line."""
    m = json.loads((REPORTS / "metrics.json").read_text())
    t, o, lat = m["test"], m["out_of_time"], m["latency_ms"]
    return (
        "| Data | F1 | ROC-AUC | Recall | False positive rate |\n|---|---|---|---|---|\n"
        f"| Test set (2015-2016) | {t['f1']:.4f} | {t['roc_auc']:.4f} | {t['recall']:.4f} "
        f"| {t['false_positive_rate']:.4f} |\n"
        f"| Out of time (2017) | {o['f1']:.4f} | {o['roc_auc']:.4f} | {o['recall']:.4f} "
        f"| {o['false_positive_rate']:.4f} |\n\n"
        f"Single-booking latency: p50 {lat['p50']} ms, p95 {lat['p95']} ms (target < 150 ms)."
    )


def drift_block() -> str:
    """One-sentence summary of the drift baseline and its highest PSI values."""
    path = REPORTS / "drift_baseline" / "latest.json"
    if not path.exists():
        return "_No drift baseline._"
    d = json.loads(path.read_text())
    top = ", ".join(f"`{f['feature']}` {f['psi']:.3f}" for f in d["features"][:5])
    verdict = "above" if d["dataset_drift"] else "below"
    return (
        f"{d['n_drifted']} of {len(d['features'])} features drifted "
        f"({d['share_drifted']:.0%}, {verdict} the {d['thresholds']['share_critical']:.0%} "
        f"threshold). Highest PSI: {top}."
    )


def main() -> None:
    """CLI entry point: print the full Markdown report to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-url", default="reports/figures", help="base URL of the PNGs")
    parser.add_argument("--base", default="origin/master", help="git ref to diff metrics against")
    args = parser.parse_args()
    img = args.images_url.rstrip("/")
    raw = "?raw=true" if img.startswith("http") else ""

    print("## Model report\n")
    print(f"### Metrics vs `{args.base}`\n")
    print(metrics_diff(args.base) + "\n")
    print("### Candidates (test set)\n")
    print(candidates_table() + "\n")
    print(f"![Model comparison]({img}/model_comparison.png{raw})\n")
    print("### Champion\n")
    print(evaluation_block() + "\n")
    print(f"![ROC curve]({img}/roc_curve.png{raw})")
    print(f"![Confusion matrix]({img}/confusion_matrix.png{raw})\n")
    print(f"![Out-of-time F1 by month]({img}/f1_by_month.png{raw})\n")
    print("### Drift baseline, 2017 vs 2015-2016\n")
    print(drift_block())


if __name__ == "__main__":
    main()
