"""Self-contained HTML drift report ("night audit") plus JSON history.

One file, no external JavaScript: sortable feature table, expandable
reference-vs-batch distributions, and the share of drifted features over past runs.
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src import style
from src.monitoring.drift import DriftReport, FeatureDrift

PSI_SCALE_MAX = 0.5  # PSI bars are drawn on a 0..0.5 scale, capped


def _fmt_p(p: float) -> str:
    """Format a p-value, showing tiny ones as ``< 0.0001``."""
    if p < 1e-4:
        return "< 0.0001"
    return f"{p:.4f}"


def _fmt_stat(f: FeatureDrift) -> str:
    """Format the test statistic: 3 decimals for KS, 1 for chi-squared."""
    return f"{f.statistic:.3f}" if f.kind == "numeric" else f"{f.statistic:,.1f}"


def _status(f: FeatureDrift) -> tuple[str, str]:
    """(css class, label) shown in the status column."""
    if f.drifted:
        return ("critical", "Drifted") if f.severity == "critical" else ("warning", "Drifted")
    if f.severity != "stable":
        return "watch", "Watch"
    return "stable", "Stable"


def _psi_cell(f: FeatureDrift, warning: float, critical: float) -> str:
    """HTML bar for a PSI value, with ticks at the warning and critical thresholds."""
    width = min(f.psi, PSI_SCALE_MAX) / PSI_SCALE_MAX * 100
    cls, _ = _status(f)
    ticks = "".join(
        f'<span class="tick" style="left:{t / PSI_SCALE_MAX * 100:.1f}%"></span>'
        for t in (warning, critical)
    )
    return (
        f'<div class="psi"><span class="psi-num">{f.psi:.3f}</span>'
        f'<span class="psi-track">{ticks}<span class="psi-fill {cls}" '
        f'style="width:{width:.1f}%"></span></span></div>'
    )


def _distribution(f: FeatureDrift) -> str:
    """HTML bars comparing the reference and batch shares of one feature."""
    d = f.distribution
    peak = max(max(d.reference, default=0), max(d.current, default=0), 1e-9)
    rows = []
    for label, r, c in zip(d.labels, d.reference, d.current):
        rows.append(
            f"<div class='dist-row'><span class='dist-label'>{html.escape(label)}</span>"
            f"<span class='dist-bars'>"
            f"<span class='bar ref' style='width:{r / peak * 100:.1f}%'></span>"
            f"<span class='bar cur' style='width:{c / peak * 100:.1f}%'></span></span>"
            f"<span class='dist-num'>{r:.1%}</span><span class='dist-num cur'>{c:.1%}</span></div>"
        )
    return (
        "<div class='dist'>"
        "<div class='dist-head'><span></span><span class='legend'>"
        "<span class='key ref'></span>Reference<span class='key cur'></span>This batch</span>"
        "<span class='dist-num'>Ref</span><span class='dist-num'>Batch</span></div>"
        + "".join(rows)
        + f"<p class='dist-note'>Reference {html.escape(f.reference_summary)}"
        f" &nbsp;·&nbsp; Batch {html.escape(f.current_summary)}</p></div>"
    )


def _history_chart(history: list[dict[str, Any]], threshold: float) -> str:
    """SVG bar chart of the last 12 runs (empty string with fewer than 2 runs)."""
    if len(history) < 2:
        return ""
    runs = history[-12:]
    # viewBox close to the rendered width, so 11px text stays 11px
    w, h, pad_l, pad_t, pad_b = 1020, 160, 40, 16, 28
    top = max(0.6, max(float(r["share_drifted"]) for r in runs) * 1.15)
    plot_h = h - pad_t - pad_b
    slot = (w - pad_l) / len(runs)
    bar_w = min(56.0, slot * 0.5)

    def y(v: float) -> float:
        """Vertical SVG position of a share."""
        return pad_t + plot_h * (1 - min(v, top) / top)

    bars = []
    for i, run in enumerate(runs):
        cx = pad_l + slot * (i + 0.5)
        share = float(run["share_drifted"])
        color = style.ACCENT if run.get("dataset_drift") else style.NEUTRAL_SERIES
        label = html.escape(str(run.get("batch_label", ""))[:20])
        bars.append(
            f"<rect x='{cx - bar_w / 2:.1f}' y='{y(share):.1f}' width='{bar_w:.1f}' "
            f"height='{y(0) - y(share):.1f}' rx='3' fill='{color}'>"
            f"<title>{label}: {share:.0%}</title></rect>"
            f"<text x='{cx:.1f}' y='{y(share) - 6:.1f}' text-anchor='middle' "
            f"class='val'>{share:.0%}</text>"
            f"<text x='{cx:.1f}' y='{h - 8}' text-anchor='middle' class='axis'>{label}</text>"
        )
    ty = y(threshold)
    return f"""
    <section class="block">
      <div class="block-head"><h2>Previous runs</h2>
      <p class="muted">Share of features drifted per batch. Teal bars started a retraining run</p></div>
      <svg viewBox="0 0 {w} {h}" class="history" role="img" aria-label="Drift share per run">
        <line x1="{pad_l}" x2="{w}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="base"/>
        <text x="0" y="{y(0) + 4:.1f}" class="axis">0%</text>
        <line x1="{pad_l}" x2="{w}" y1="{ty:.1f}" y2="{ty:.1f}" class="threshold"/>
        <text x="0" y="{ty + 4:.1f}" class="axis">{threshold:.0%}</text>
        {''.join(bars)}
      </svg>
    </section>"""


def render_html(report: DriftReport, history: list[dict[str, Any]] | None = None) -> str:
    """Build the full HTML document for one drift report."""
    th = report.thresholds
    total = len(report.features)
    share_pct = report.share_drifted * 100
    top = report.features[0] if report.features else None
    created = datetime.fromisoformat(report.created_at).strftime("%d %b %Y, %H:%M UTC")
    if report.dataset_drift:
        verdict_cls = "alert"
        lede = (
            f"Above the {th['share_critical']:.0%} threshold. "
            "The monitoring flow started a retraining run"
        )
    else:
        verdict_cls = "calm"
        lede = f"Below the {th['share_critical']:.0%} threshold. The champion model keeps serving"

    rows = []
    for i, f in enumerate(report.features):
        cls, label = _status(f)
        rows.append(
            f"""<tbody class="item" data-feature="{html.escape(f.feature)}" data-psi="{f.psi}"
              data-p="{f.p_value}" data-stat="{f.statistic}" data-kind="{f.kind}" data-order="{i}">
            <tr class="row">
              <td><button class="rowbtn" aria-expanded="false">
                <svg class="chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M6 4l4 4-4 4"/></svg>
                <span class="fname">{html.escape(f.feature)}</span></button></td>
              <td class="muted">{"Numeric" if f.kind == "numeric" else "Categorical"}</td>
              <td class="mono">{f.test}</td>
              <td class="mono num">{_fmt_stat(f)}</td>
              <td class="mono num">{_fmt_p(f.p_value)}</td>
              <td>{_psi_cell(f, th["psi_warning"], th["psi_critical"])}</td>
              <td><span class="status {cls}"><span class="dot"></span>{label}</span></td>
            </tr>
            <tr class="detail" hidden><td colspan="7">{_distribution(f)}</td></tr>
          </tbody>"""
        )

    tick_left = th["share_critical"] * 100
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Drift report · {html.escape(report.batch_label or "batch")}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root {{
  --ink: {style.INK}; --text-2: {style.TEXT_2}; --muted: {style.MUTED};
  --hair: {style.HAIRLINE}; --surface: {style.SURFACE}; --paper: {style.PAPER};
  --neutral: {style.NEUTRAL_SERIES}; --accent: {style.ACCENT}; --accent-soft: {style.ACCENT_SOFT};
  --warning: {style.WARNING}; --critical: {style.CRITICAL}; --ok: {style.OK};
  --sans: {style.FONT_STACK}; --mono: {style.MONO_STACK};
  --ease: cubic-bezier(.2,.7,.2,1);
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--surface); color: var(--ink); font: 400 14px/1.5 var(--sans);
  -webkit-font-smoothing: antialiased; }}
.mono {{ font-family: var(--mono); font-variant-numeric: tabular-nums; }}
.muted {{ color: var(--muted); }}
.top {{ display: flex; justify-content: space-between; align-items: center; gap: 16px;
  padding: 16px 32px; border-bottom: 1px solid var(--hair); background: var(--paper); }}
.brand {{ font-weight: 500; }}
.brand span {{ color: var(--muted); font-weight: 400; }}
.top .meta {{ color: var(--muted); font: 400 12px/1 var(--mono); }}
main {{ max-width: 1120px; margin: 0 auto; padding: 32px; display: grid; gap: 24px; }}
.block {{ background: var(--paper); border: 1px solid var(--hair); border-radius: 14px; padding: 24px; }}
.block-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 16px;
  margin-bottom: 16px; flex-wrap: wrap; }}
h1 {{ font-size: 32px; line-height: 40px; font-weight: 500; margin: 4px 0 8px; letter-spacing: -0.01em; }}
h2 {{ font-size: 16px; line-height: 24px; font-weight: 500; margin: 0; }}
.eyebrow {{ margin: 0; color: var(--text-2); font: 400 13px/20px var(--mono); }}
.lede {{ margin: 0 0 36px; color: var(--text-2); font-size: 15px; }}
.verdict.alert .lede {{ color: var(--critical); }}
.share {{ position: relative; height: 12px; border-radius: 6px; background: var(--surface);
  border: 1px solid var(--hair); }}
.share-fill {{ position: absolute; inset: 0 auto 0 0; border-radius: 6px; background: var(--neutral); }}
.verdict.alert .share-fill {{ background: var(--accent); }}
.share-tick {{ position: absolute; top: -8px; bottom: -8px; width: 1px; background: var(--ink); }}
.share-tick span {{ position: absolute; top: -20px; left: 6px; white-space: nowrap;
  font: 400 12px/16px var(--mono); color: var(--text-2); }}
.share-scale {{ display: flex; justify-content: space-between; margin-top: 8px;
  font: 400 12px/16px var(--mono); color: var(--muted); }}
.facts {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px;
  margin: 24px 0 0; padding-top: 20px; border-top: 1px solid var(--hair); }}
.facts dt {{ color: var(--muted); font-size: 12px; line-height: 16px; margin-bottom: 4px; }}
.facts dd {{ margin: 0; font: 500 16px/24px var(--mono); font-variant-numeric: tabular-nums; }}
.facts dd small {{ display: block; font: 400 12px/16px var(--sans); color: var(--text-2); }}
table {{ width: 100%; border-collapse: collapse; }}
thead th {{ text-align: left; font-weight: 400; color: var(--muted); font-size: 12px;
  padding: 0 12px 8px; border-bottom: 1px solid var(--hair); white-space: nowrap; }}
thead th.num {{ text-align: right; }}
thead button {{ all: unset; cursor: pointer; border-radius: 4px; }}
thead button:hover {{ color: var(--ink); }}
thead button:focus-visible, .rowbtn:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
thead button[aria-sort]::after {{ content: " ↓"; color: var(--ink); }}
thead button[aria-sort="ascending"]::after {{ content: " ↑"; }}
td {{ padding: 0 12px; height: 44px; border-bottom: 1px solid var(--hair); vertical-align: middle; }}
td.num {{ text-align: right; }}
tbody.item:hover .row {{ background: var(--surface); }}
tbody.item.open .row {{ background: var(--surface); }}
.rowbtn {{ all: unset; cursor: pointer; display: inline-flex; align-items: center; gap: 8px; border-radius: 4px; }}
.chev {{ width: 16px; height: 16px; fill: none; stroke: var(--muted); stroke-width: 1.5;
  transition: transform .16s var(--ease); }}
tbody.item.open .chev {{ transform: rotate(90deg); }}
.fname {{ font: 500 13px/20px var(--mono); }}
.psi {{ display: flex; align-items: center; gap: 12px; }}
.psi-num {{ font: 400 13px/20px var(--mono); font-variant-numeric: tabular-nums; width: 44px; text-align: right; }}
.psi-track {{ position: relative; flex: 1; min-width: 96px; height: 6px; border-radius: 3px; background: var(--surface); }}
.psi-fill {{ position: absolute; inset: 0 auto 0 0; border-radius: 3px; background: var(--neutral); }}
.psi-fill.warning {{ background: var(--warning); }}
.psi-fill.critical {{ background: var(--critical); }}
.psi-fill.watch {{ background: var(--neutral); }}
.tick {{ position: absolute; top: -4px; bottom: -4px; width: 1px; background: var(--muted); z-index: 1; }}
.status {{ display: inline-flex; align-items: center; gap: 8px; color: var(--text-2); white-space: nowrap; }}
.dot {{ width: 8px; height: 8px; border-radius: 4px; background: var(--neutral); }}
.status.warning .dot {{ background: var(--warning); }}
.status.critical .dot {{ background: var(--critical); }}
.status.warning, .status.critical {{ color: var(--ink); }}
.detail td {{ height: auto; padding: 16px 12px 24px 44px; background: var(--surface); }}
.dist {{ max-width: 720px; display: grid; gap: 4px; }}
.dist-row, .dist-head {{ display: grid; grid-template-columns: 112px 1fr 56px 56px; gap: 12px; align-items: center; }}
.dist-head {{ color: var(--muted); font-size: 12px; margin-bottom: 4px; }}
.dist-label {{ font: 400 12px/16px var(--mono); color: var(--text-2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.dist-bars {{ display: grid; gap: 2px; }}
.bar {{ display: block; height: 8px; border-radius: 2px; min-width: 1px; }}
.bar.ref {{ background: var(--neutral); }}
.bar.cur {{ background: var(--accent); }}
.dist-num {{ font: 400 12px/16px var(--mono); text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }}
.dist-num.cur {{ color: var(--ink); }}
.legend {{ display: inline-flex; align-items: center; gap: 8px; }}
.key {{ width: 12px; height: 8px; border-radius: 2px; display: inline-block; }}
.key.ref {{ background: var(--neutral); }}
.key.cur {{ background: var(--accent); margin-left: 8px; }}
.dist-note {{ margin: 12px 0 0; color: var(--muted); font-size: 12px; }}
.history {{ width: 100%; height: auto; display: block; }}
.history .axis {{ font: 400 11px var(--mono); fill: var(--muted); }}\n.history .val {{ font: 400 11px var(--mono); fill: var(--text-2); }}
.history .base {{ stroke: var(--hair); }}
.history .threshold {{ stroke: var(--ink); stroke-width: 1; stroke-dasharray: 3 3; }}
.method {{ color: var(--text-2); font-size: 13px; display: grid; gap: 8px; }}
.method p {{ margin: 0; max-width: 760px; }}
.method code {{ font-family: var(--mono); font-size: 12px; background: var(--surface);
  padding: 2px 6px; border-radius: 4px; border: 1px solid var(--hair); }}
@media (max-width: 760px) {{
  main {{ padding: 16px; }} .top {{ padding: 12px 16px; flex-direction: column; align-items: flex-start; }}
  .facts {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .hide-sm {{ display: none; }} h1 {{ font-size: 26px; line-height: 32px; }}
}}
</style>
</head>
<body>
<header class="top">
  <div class="brand">Hotel cancellation model <span>· night audit</span></div>
  <div class="meta">{html.escape(created)}</div>
</header>
<main>
  <section class="block verdict {verdict_cls}">
    <p class="eyebrow">Batch {html.escape(report.batch_label or "-")}</p>
    <h1>{report.n_drifted} of {total} features drifted</h1>
    <p class="lede">{lede}</p>
    <div class="share" role="img" aria-label="{share_pct:.0f}% of features drifted">
      <span class="share-fill" style="width:{share_pct:.1f}%"></span>
      <span class="share-tick" style="left:{tick_left:.1f}%"><span>retrain at {th['share_critical']:.0%}</span></span>
    </div>
    <div class="share-scale"><span>0%</span><span>{share_pct:.0f}% drifted</span><span>100%</span></div>
    <dl class="facts">
      <div><dt>Reference rows</dt><dd>{report.reference_rows:,}</dd></div>
      <div><dt>Batch rows</dt><dd>{report.current_rows:,}</dd></div>
      <div><dt>Highest PSI</dt><dd>{(top.psi if top else 0):.3f}<small>{html.escape(top.feature if top else "-")}</small></dd></div>
      <div><dt>Thresholds</dt><dd>{th['psi_warning']:g} / {th['psi_critical']:g}<small>PSI watch / critical</small></dd></div>
    </dl>
  </section>

  <section class="block">
    <div class="block-head"><h2>Features</h2>
      <p class="muted">Select a row to compare the reference with this batch</p></div>
    <table>
      <thead><tr>
        <th><button data-sort="feature">Feature</button></th>
        <th class="hide-sm">Type</th>
        <th>Test</th>
        <th class="num hide-sm"><button data-sort="stat">Statistic</button></th>
        <th class="num"><button data-sort="p">p-value</button></th>
        <th><button data-sort="psi" aria-sort="descending">PSI</button></th>
        <th>Status</th>
      </tr></thead>
      {''.join(rows)}
    </table>
  </section>

  {_history_chart(history or [], th['share_critical'])}

  <section class="block method">
    <h2>Method</h2>
    <p>Numeric features use the two-sample Kolmogorov-Smirnov test, categorical features the
    χ² test of homogeneity (α {th['ks_alpha']:g}). The size of each shift is the Population
    Stability Index, <code>PSI = Σ (a − e) · ln(a / e)</code>, over reference quantile bins or categories.</p>
    <p>With thousands of rows a test flags even negligible differences, so a feature counts as
    drifted only when the test is significant and PSI ≥ {th['psi_warning']:g}. The batch is compared
    with reference bookings from the same arrival months, so normal seasonality is not reported as drift.</p>
  </section>
</main>
<script>
(() => {{
  const table = document.querySelector("table");
  table.addEventListener("click", (e) => {{
    const btn = e.target.closest(".rowbtn");
    if (!btn) return;
    const item = btn.closest("tbody.item");
    const open = !item.classList.contains("open");
    item.classList.toggle("open", open);
    item.querySelector(".detail").hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
  }});
  const heads = [...table.querySelectorAll("thead button")];
  heads.forEach((h) => h.addEventListener("click", () => {{
    const key = h.dataset.sort;
    const asc = h.getAttribute("aria-sort") === "descending";
    heads.forEach((o) => o.removeAttribute("aria-sort"));
    h.setAttribute("aria-sort", asc ? "ascending" : "descending");
    const items = [...table.querySelectorAll("tbody.item")];
    items.sort((a, b) => {{
      const va = key === "feature" ? a.dataset.feature : parseFloat(a.dataset[key]);
      const vb = key === "feature" ? b.dataset.feature : parseFloat(b.dataset[key]);
      const c = va < vb ? -1 : va > vb ? 1 : 0;
      return asc ? c : -c;
    }});
    items.forEach((i) => table.appendChild(i));
  }}));
}})();
</script>
</body>
</html>
"""


def write_report(
    report: DriftReport, out_dir: Path, history_file: Path | None = None
) -> dict[str, Path]:
    """Write ``drift_report.html``, ``latest.json`` and append to the run history."""
    out_dir.mkdir(parents=True, exist_ok=True)
    history_file = history_file or out_dir / "history.json"
    history: list[dict[str, Any]] = []
    if history_file.exists():
        history = json.loads(history_file.read_text())
    history.append(
        {
            "created_at": report.created_at,
            "batch_label": report.batch_label,
            "share_drifted": report.share_drifted,
            "n_drifted": report.n_drifted,
            "dataset_drift": report.dataset_drift,
            "max_psi": report.max_psi,
            "drifted_features": report.drifted_features,
        }
    )
    history_file.write_text(json.dumps(history, indent=2))

    html_path = out_dir / "drift_report.html"
    html_path.write_text(render_html(report, history), encoding="utf-8")
    json_path = out_dir / "latest.json"
    json_path.write_text(json.dumps(report.to_dict(), indent=2))
    return {"html": html_path, "json": json_path, "history": history_file}
