"""Statistical drift detection between a reference sample and a production batch.

Per feature:

* numeric      -> two-sample Kolmogorov-Smirnov test + PSI
* categorical  -> chi-squared test of homogeneity + PSI

PSI (Population Stability Index), computed from bin shares ``e`` (reference)
and ``a`` (current)::

    PSI = sum_i (a_i - e_i) * ln(a_i / e_i)

Usual reading: < 0.1 stable, 0.1-0.2 moderate shift, >= 0.2 significant shift.

Why both a test and PSI: with tens of thousands of rows a KS or chi-squared
test flags even negligible differences (p-values collapse to 0). A feature is
counted as drifted only when the test is significant AND the PSI says the
shift is large enough to matter (>= ``psi_warning``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-4
DISCRETE_MAX_UNIQUE = 20
RARE_SHARE = 0.005
MAX_CATEGORIES = 12


@dataclass
class Distribution:
    """Binned shares used by PSI and drawn in the HTML report."""

    labels: list[str]
    reference: list[float]
    current: list[float]


@dataclass
class FeatureDrift:
    """Drift result for a single feature."""

    feature: str
    kind: str
    test: str
    statistic: float
    p_value: float
    psi: float
    severity: str
    drifted: bool
    reference_summary: str
    current_summary: str
    distribution: Distribution


@dataclass
class DriftReport:
    """Drift result for a whole batch."""

    reference_rows: int
    current_rows: int
    features: list[FeatureDrift]
    n_drifted: int
    share_drifted: float
    dataset_drift: bool
    max_psi: float
    thresholds: dict[str, float]
    batch_label: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return asdict(self)

    @property
    def drifted_features(self) -> list[str]:
        """Names of the features flagged as drifted."""
        return [f.feature for f in self.features if f.drifted]


def psi_from_shares(expected: np.ndarray, actual: np.ndarray, eps: float = EPS) -> float:
    """PSI between two share vectors over the same bins."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def _shares(values: pd.Series, categories: list) -> np.ndarray:
    """Share of ``values`` in each category, in the given order."""
    counts = values.value_counts()
    total = max(len(values), 1)
    return np.array([counts.get(c, 0) / total for c in categories], dtype=float)


def _group_rare(ref: pd.Series, cur: pd.Series) -> tuple[pd.Series, pd.Series, list[str]]:
    """Keep the most common reference categories; fold the rest into 'Other'."""
    ref, cur = ref.astype(str), cur.astype(str)
    freq = ref.value_counts(normalize=True)
    keep = list(freq[freq >= RARE_SHARE].index[:MAX_CATEGORIES])
    # categories that only appear in the current batch but are frequent there
    cur_freq = cur.value_counts(normalize=True)
    keep += [c for c in cur_freq[cur_freq >= 0.05].index if c not in keep]
    ref_g = ref.where(ref.isin(keep), "Other")
    cur_g = cur.where(cur.isin(keep), "Other")
    cats = keep + (["Other"] if ((ref_g == "Other").any() or (cur_g == "Other").any()) else [])
    return ref_g, cur_g, cats


def categorical_distribution(ref: pd.Series, cur: pd.Series) -> Distribution:
    """Shares per category (rare ones grouped)."""
    ref_g, cur_g, cats = _group_rare(ref, cur)
    return Distribution(
        [str(c) for c in cats], _shares(ref_g, cats).tolist(), _shares(cur_g, cats).tolist()
    )


def numeric_distribution(ref: pd.Series, cur: pd.Series, bins: int = 10) -> Distribution:
    """Shares per bin.

    Discrete columns with few distinct values (adults, special requests...) get
    one bin per value, with a final "N+" bin. Continuous columns use reference
    quantile edges, so each reference bin holds about the same share.
    """
    ref, cur = ref.dropna().astype(float), cur.dropna().astype(float)
    uniques = np.sort(ref.unique())
    is_count = len(uniques) <= DISCRETE_MAX_UNIQUE and np.quantile(ref, 0.99) <= DISCRETE_MAX_UNIQUE
    if is_count:
        top = float(np.quantile(ref, 0.99))
        values = [float(v) for v in uniques if v <= top] or [float(uniques[0])]
        last = values[-1]

        def bucket(s: pd.Series) -> pd.Series:
            """Cap values at the last bin and mark unseen ones as -1."""
            capped = s.where(s < last, last)
            return capped.where(capped.isin(values), -1.0)  # -1 = value unseen in reference

        cats = values + [-1.0]
        ref_s, cur_s = _shares(bucket(ref), cats), _shares(bucket(cur), cats)
        labels = [f"{v:g}" for v in values[:-1]] + [f"{last:g}+", "unseen"]
        if ref_s[-1] == 0 and cur_s[-1] == 0:
            labels, ref_s, cur_s = labels[:-1], ref_s[:-1], cur_s[:-1]
        return Distribution(labels, ref_s.tolist(), cur_s.tolist())

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 4:
        # Zero-inflated column (e.g. days_in_waiting_list, 96% zeros): tail bins
        # would hold a handful of rows and make PSI noisy, so the signal kept is
        # the share of bookings above the dominant value.
        base = float(ref.min())
        ref_s = np.array([(ref <= base).mean(), (ref > base).mean()])
        cur_s = np.array([(cur <= base).mean(), (cur > base).mean()]) if len(cur) else ref_s
        return Distribution([f"{base:g}", f"> {base:g}"], ref_s.tolist(), cur_s.tolist())
    inner = edges[1:-1]
    ref_idx = np.digitize(ref, inner)
    cur_idx = np.digitize(cur, inner)
    n = len(inner) + 1
    ref_s = np.bincount(ref_idx, minlength=n) / max(len(ref), 1)
    cur_s = np.bincount(cur_idx, minlength=n) / max(len(cur), 1)
    bounds = [edges[0], *inner, edges[-1]]
    labels = [f"{bounds[i]:.0f}–{bounds[i + 1]:.0f}" for i in range(n)]
    return Distribution(labels, ref_s.tolist(), cur_s.tolist())


def ks_test(ref: pd.Series, cur: pd.Series) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and p-value."""
    res = stats.ks_2samp(ref.dropna().astype(float), cur.dropna().astype(float))
    return float(res.statistic), float(res.pvalue)


def chi2_test(ref: pd.Series, cur: pd.Series) -> tuple[float, float]:
    """Chi-squared test of homogeneity on category counts (rare ones grouped)."""
    ref_g, cur_g, cats = _group_rare(ref, cur)
    table = np.array(
        [
            [int((ref_g == c).sum()) for c in cats],
            [int((cur_g == c).sum()) for c in cats],
        ]
    )
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2:
        return 0.0, 1.0
    stat, p, _, _ = stats.chi2_contingency(table)
    return float(stat), float(p)


def _severity(psi: float, warning: float, critical: float) -> str:
    """Turn a PSI value into ``stable``, ``warning`` or ``critical``."""
    if psi >= critical:
        return "critical"
    if psi >= warning:
        return "warning"
    return "stable"


def _summary(series: pd.Series, kind: str) -> str:
    """Short text for the report: mean and median, or the most common category."""
    if kind == "numeric":
        s = series.astype(float)
        return f"mean {s.mean():.1f} · median {s.median():.0f}"
    top = series.astype(str).value_counts(normalize=True).head(1)
    return f"{top.index[0]} {top.iloc[0]:.0%}" if len(top) else "-"


def feature_drift(
    feature: str, ref: pd.Series, cur: pd.Series, kind: str, cfg: dict[str, float]
) -> FeatureDrift:
    """Run the right test and PSI for one feature."""
    if kind == "numeric":
        stat, p = ks_test(ref, cur)
        dist = numeric_distribution(ref, cur, int(cfg.get("psi_bins", 10)))
        alpha, test = cfg.get("ks_alpha", 0.05), "KS"
    else:
        stat, p = chi2_test(ref, cur)
        dist = categorical_distribution(ref, cur)
        alpha, test = cfg.get("chi2_alpha", 0.05), "χ²"
    psi = psi_from_shares(np.array(dist.reference), np.array(dist.current))
    warning, critical = cfg.get("psi_warning", 0.1), cfg.get("psi_critical", 0.2)
    return FeatureDrift(
        feature=feature,
        kind=kind,
        test=test,
        statistic=round(stat, 6),
        p_value=float(p) if math.isfinite(p) else 1.0,
        psi=round(psi, 6),
        severity=_severity(psi, warning, critical),
        drifted=bool(p < alpha and psi >= warning),
        reference_summary=_summary(ref, kind),
        current_summary=_summary(cur, kind),
        distribution=dist,
    )


def select_reference(
    reference: pd.DataFrame,
    batch: pd.DataFrame,
    mode: str = "seasonal",
    max_rows: int | None = 20000,
    min_rows: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Pick the reference rows a batch is compared with.

    ``seasonal`` keeps only reference bookings from the same arrival months as
    the batch, so normal seasonality (summer prices, winter lead times) is not
    reported as drift. Falls back to the full reference if too few rows match.
    """
    ref = reference
    if mode == "seasonal" and "arrival_date_month" in batch.columns:
        same_months = reference[
            reference["arrival_date_month"].isin(batch["arrival_date_month"].unique())
        ]
        if len(same_months) >= min_rows:
            ref = same_months
    if max_rows and len(ref) > max_rows:
        ref = ref.sample(max_rows, random_state=seed)
    return ref


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    cfg: dict[str, float],
    batch_label: str = "",
) -> DriftReport:
    """Compare ``current`` with ``reference`` on every monitored feature."""
    results = [feature_drift(f, reference[f], current[f], "numeric", cfg) for f in numeric]
    results += [feature_drift(f, reference[f], current[f], "categorical", cfg) for f in categorical]
    results.sort(key=lambda r: r.psi, reverse=True)
    n_drifted = sum(r.drifted for r in results)
    share = n_drifted / max(len(results), 1)
    threshold = cfg.get("share_critical", 0.3)
    return DriftReport(
        reference_rows=len(reference),
        current_rows=len(current),
        features=results,
        n_drifted=n_drifted,
        share_drifted=round(share, 4),
        dataset_drift=share >= threshold,
        max_psi=max((r.psi for r in results), default=0.0),
        thresholds={
            "share_critical": threshold,
            "psi_warning": cfg.get("psi_warning", 0.1),
            "psi_critical": cfg.get("psi_critical", 0.2),
            "ks_alpha": cfg.get("ks_alpha", 0.05),
            "chi2_alpha": cfg.get("chi2_alpha", 0.05),
        },
        batch_label=batch_label,
    )
