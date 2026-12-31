r"""Design effects and effective sample sizes for clustered instance scores.

Why this module exists
----------------------
A localisation benchmark reports one accuracy number per method and compares
methods on that number.  The number rests on *rows*: every measurement along
a trajectory produces one position error.  Rows inside one trajectory are not
independent observations -- they share the same anchor geometry, the same
multipath environment and, for fingerprinting, the same reference-point
library.  Treating them as independent understates the standard error by a
factor that can be computed exactly from the intra-cluster correlation.

The module implements the classical one-way random effects decomposition and
Kish's design effect, in the form used by the protocol's Proposition P3:

    ICC  = (MSB - MSW) / (MSB + (n0 - 1) MSW)
    DEFF = 1 + (n0 - 1) ICC
    n_eff = N / DEFF,          SE_naive = SE_true / sqrt(DEFF)

where ``N`` is the number of rows, ``k`` the number of clusters (trajectories,
sessions, spatial units) and ``n0`` the unbalanced-design average cluster
size.  ``SE_inflation = sqrt(DEFF)`` is the factor by which a naive row-level
standard error, and any confidence interval built from it, is too small.

Nothing here is claimed to be new statistics: the design effect is Kish
(1965) and ICC(1) is a one-way ANOVA estimator.  What the paper measures is
the *size* of the effect in this literature and what it does to published
claims.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

__all__ = [
    "icc_oneway",
    "cluster_stats",
    "welch_row_test",
    "welch_deff_corrected",
]


def icc_oneway(groups: Sequence[Sequence[float]]) -> Optional[Dict[str, float]]:
    """One-way random effects ICC(1) for unbalanced cluster sizes.

    Returns a dict with ``icc``, ``msb``, ``msw``, ``n0``, ``n_rows`` and
    ``n_clusters``, or ``None`` when the design cannot support an estimate
    (fewer than two clusters or no within-cluster degrees of freedom).
    """
    gs = [list(g) for g in groups if len(g) > 0]
    k = len(gs)
    n = sum(len(g) for g in gs)
    if k < 2 or n <= k:
        return None
    grand = sum(sum(g) for g in gs) / n
    msb = sum(len(g) * (sum(g) / len(g) - grand) ** 2 for g in gs) / (k - 1)
    msw = sum(sum((x - sum(g) / len(g)) ** 2 for x in g) for g in gs) / (n - k)
    n0 = (n - sum(len(g) ** 2 for g in gs) / n) / (k - 1)
    denom = msb + (n0 - 1) * msw
    if denom <= 0.0:
        icc = 0.0
    else:
        icc = (msb - msw) / denom
    # The estimator can leave [0, 1] on small samples; truncation is the
    # conventional fix and is conservative for DEFF at the lower bound.
    icc = max(0.0, min(1.0, icc))
    return {"icc": icc, "msb": msb, "msw": msw, "n0": n0,
            "n_rows": n, "n_clusters": k}


def cluster_stats(groups: Sequence[Sequence[float]]) -> Optional[Dict[str, float]]:
    """ICC, Kish design effect, effective sample size and SE inflation."""
    est = icc_oneway(groups)
    if est is None:
        return None
    deff = 1.0 + (est["n0"] - 1.0) * est["icc"]
    deff = max(1.0, deff)
    return {
        "n_clusters": est["n_clusters"],
        "n_rows": est["n_rows"],
        "rows_per_cluster": est["n_rows"] / est["n_clusters"],
        "n0": est["n0"],
        "icc": est["icc"],
        "deff": deff,
        "se_inflation": math.sqrt(deff),
        "n_eff": est["n_rows"] / deff,
    }


def welch_row_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Unpaired Welch t-test on pooled rows -- the 'loose' analysis."""
    from scipy import stats

    t, p = stats.ttest_ind(a, b, equal_var=False)
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    return {"t": float(t), "p": float(p),
            "mean_a": ma, "mean_b": mb,
            "improvement_pct": (mb - ma) / mb * 100.0}


def welch_deff_corrected(a: Sequence[float], b: Sequence[float],
                         deff: float, n_clusters: int) -> Dict[str, float]:
    """Same Welch statistic with the standard error inflated by sqrt(DEFF).

    The corrected statistic is referred to a t distribution with
    ``n_clusters - 1`` degrees of freedom -- the conservative choice when the
    variance is estimated from few clusters.  This is an approximation to the
    honest unit-level analysis (which the protocol performs exactly, with a
    paired test on the cluster means); it is reported so that readers can see
    what the *same* row-level statistic becomes once the design effect is paid.
    """
    from scipy import stats

    base = welch_row_test(a, b)
    deff = max(1.0, float(deff))
    t_corr = base["t"] / math.sqrt(deff)
    df = max(1, int(n_clusters) - 1)
    p_corr = float(2.0 * stats.t.sf(abs(t_corr), df))
    out = dict(base)
    out.update({"deff": deff, "t_corrected": float(t_corr),
                "df_corrected": df, "p_corrected": p_corr,
                "significant_corrected": bool(p_corr < 0.05)})
    return out
