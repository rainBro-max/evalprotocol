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
    "bootstrap_check",
    "bootstrap_cluster_ci",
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


def bootstrap_check(units: Sequence[Sequence[float]], n_boot: int = 1000,
                    seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    """Empirical check: row-level bootstrap vs unit-level (cluster) bootstrap.

    The estimand is the pooled RMSE over all rows.  Two bootstrap schemes
    resample the same data:

    * ``iid``     -- resample *rows* with replacement (what a row-level
                     analysis does implicitly when it reports a CI);
    * ``cluster`` -- resample *units* (trajectories / spatial groups) with
                     replacement, keeping every row of a sampled unit.

    If rows inside a unit are correlated the iid bootstrap cannot see the
    between-unit component and returns too small a standard deviation.  The
    theory says the ratio should be about ``1 / sqrt(DEFF)``; the returned
    ``coverage_iid`` is the share of cluster-bootstrap RMSE draws that fall
    inside the row-level 95% percentile interval (nominally 95%).
    """
    import numpy as np

    us = [np.asarray([e for e in u], dtype=float) for u in units if len(u) > 0]
    k = len(us)
    if k < 2:
        return {}
    rng = np.random.default_rng(seed)
    sq_unit = np.array([float(np.sum(u * u)) for u in us])
    n_unit = np.array([float(len(u)) for u in us])
    pooled = np.concatenate(us)
    n = len(pooled)

    idx = rng.integers(0, k, size=(n_boot, k))
    rep_sq = sq_unit[idx].sum(axis=1)
    rep_n = n_unit[idx].sum(axis=1)
    rmse_c = np.sqrt(rep_sq / rep_n)

    row_sq = pooled * pooled
    ii = rng.integers(0, n, size=(n_boot, n))
    rmse_i = np.sqrt(row_sq[ii].mean(axis=1))

    rmse0 = math.sqrt(float(row_sq.mean()))
    sd_i = float(rmse_i.std(ddof=1))
    sd_c = float(rmse_c.std(ddof=1))
    lo_i, hi_i = np.percentile(rmse_i, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    lo_c, hi_c = np.percentile(rmse_c, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    st = cluster_stats([[abs(float(x)) for x in u] for u in us]) or {}
    deff = st.get("deff", float("nan"))
    return {
        "rmse": rmse0,
        "sd_iid": sd_i,
        "sd_cluster": sd_c,
        "sd_ratio_iid_over_cluster": sd_i / sd_c if sd_c > 0 else float("nan"),
        "theory_ratio": 1.0 / math.sqrt(deff) if deff and deff > 0 else float("nan"),
        "deff": deff,
        "coverage_iid": float(np.mean((rmse_c >= lo_i) & (rmse_c <= hi_i))),
        "coverage_cluster": float(np.mean((rmse_c >= lo_c) & (rmse_c <= hi_c))),
        "ci_width_iid": float(hi_i - lo_i),
        "ci_width_cluster": float(hi_c - lo_c),
        "n_clusters": k,
        "n_rows": n,
    }


def bootstrap_cluster_ci(groups: Sequence[Sequence[float]], n_boot: int = 300,
                         seed: int = 0, alpha: float = 0.05
                         ) -> Optional[Dict[str, float]]:
    """Percentile bootstrap CI for ICC and DEFF by resampling whole clusters.

    With seven trajectories the point estimate of ICC is itself uncertain;
    reporting the interval keeps the design-effect claim honest.  Duplicate
    clusters in a resample are kept (they are distinct draws from the
    empirical cluster distribution), so the interval reflects how much the
    estimate would move had a different set of trajectories been recorded.

    The resampling loop is evaluated from per-cluster sufficient statistics
    (``n_i``, ``sum_i``, ``sum_sq_i``), which is algebraically identical to
    calling :func:`icc_oneway` on each resample but runs vectorised -- the
    granularity ladder calls this for every candidate unit, some of which
    have tens of thousands of rows.
    """
    import numpy as np

    gs = [np.asarray(g, dtype=float) for g in groups if len(g) > 0]
    k = len(gs)
    if k < 2:
        return None
    n_i = np.array([len(g) for g in gs], dtype=float)
    s_i = np.array([float(g.sum()) for g in gs], dtype=float)
    ss_i = np.array([float((g * g).sum()) for g in gs], dtype=float)
    if float(ss_i.sum()) <= 0.0:
        return None

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    n_rep = n_i[idx]
    N = n_rep.sum(axis=1)
    S = s_i[idx].sum(axis=1)
    SS = ss_i[idx].sum(axis=1)
    sum_n2 = (n_i ** 2)[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        within_term = (s_i ** 2 / n_i)[idx].sum(axis=1)
        msb = (within_term - S * S / N) / (k - 1)
        msw = (SS - within_term) / (N - k)
        n0 = (N - sum_n2 / N) / (k - 1)
        denom = msb + (n0 - 1.0) * msw
        icc = np.where(denom > 0.0, (msb - msw) / denom, 0.0)
        deff = np.maximum(1.0, 1.0 + (n0 - 1.0) * icc)
    ok = np.isfinite(icc) & np.isfinite(deff) & (N > k)
    icc = np.clip(icc[ok], 0.0, 1.0)
    deff = deff[ok]
    if icc.size < 10:
        return None
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    icc_lo, icc_hi = np.percentile(icc, [lo, hi])
    deff_lo, deff_hi = np.percentile(deff, [lo, hi])
    point = icc_oneway([list(g) for g in gs])
    return {"icc_lo": float(icc_lo), "icc_hi": float(icc_hi),
            "deff_lo": float(deff_lo), "deff_hi": float(deff_hi),
            "n_boot": int(icc.size),
            "n_clusters": k,
            "icc_point": float(point["icc"]) if point else None}
