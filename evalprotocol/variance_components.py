r"""Variance decomposition: where does the row-to-row correlation come from?

The design-effect study measures *that* rows inside a unit are correlated
(ICC, DEFF).  This module answers *why* by splitting the total variance of a
clustered outcome into the shares carried by each level of the design:

* :func:`nested_variance_shares` -- type-I (sequential) sum-of-squares shares
  for a nested hierarchy, e.g. building -> floor -> space -> position -> row.
  A level's share is the part of the total sum of squares left after the
  coarser level has been accounted for.
* :func:`two_way_variance_components` -- crossed random effects (row x anchor)
  for a balanced residual matrix, with method-of-moments variance components
  for the measurement row, the anchor and their interaction.  This is the
  decomposition that explains why *ranging* residuals are correlated: every
  position is measured against the same anchors, so an anchor-specific bias
  is shared by all of them.
* :func:`granularity_ladder` -- ICC / DEFF / n_eff at several candidate unit
  definitions for the same outcome, so the reader can see how the design
  effect shrinks as the unit gets finer and where it stops being a unit.

All three are descriptive decompositions of the observed sample, not
inferential models; no distributional test is attached.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

__all__ = ["nested_variance_shares", "two_way_variance_components",
           "granularity_ladder"]


def _group_ss(values: Sequence[float], keys: Sequence[Any]) -> Tuple[float, int, float]:
    """Between-group sum of squares, number of groups, grand mean."""
    n = len(values)
    if n == 0:
        return 0.0, 0, 0.0
    grand = sum(values) / n
    agg: Dict[Any, List[float]] = {}
    for v, k in zip(values, keys):
        s = agg.get(k)
        if s is None:
            agg[k] = [v, 1.0]
        else:
            s[0] += v
            s[1] += 1.0
    ss = sum((s[0] / s[1] - grand) ** 2 * s[1] for s in agg.values())
    return ss, len(agg), grand


def nested_variance_shares(values: Sequence[float],
                           levels: Sequence[Tuple[str, Sequence[Any]]]
                           ) -> Dict[str, Any]:
    """Sequential variance shares of a nested hierarchy (coarsest first).

    ``levels`` is a list of ``(name, ids)`` pairs, each ``ids`` aligned with
    ``values``.  Group membership at level *l* is the tuple of ids from the
    coarsest level down to *l*, so clusters are properly nested.  The share of
    level *l* is ``(SS_l - SS_{l-1}) / SS_total``; the remainder is the
    residual (row-level) share.
    """
    n = len(values)
    if n == 0:
        return {}
    grand = sum(values) / n
    sst = sum((v - grand) ** 2 for v in values)
    if sst <= 0.0:
        return {"n": n, "ss_total": 0.0, "levels": [], "residual_share": 0.0}
    out: List[Dict[str, Any]] = []
    prev_ss = 0.0
    path: List[Any] = [None] * n
    for name, ids in levels:
        path = [(path[i], ids[i]) for i in range(n)]
        ss, k, _ = _group_ss(values, path)
        out.append({"level": name, "n_clusters": k,
                    "ss": ss, "share": (ss - prev_ss) / sst,
                    "cum_share": ss / sst})
        prev_ss = ss
    return {"n": n, "ss_total": sst, "levels": out,
            "residual_share": max(0.0, 1.0 - prev_ss / sst)}


def two_way_variance_components(matrix: Sequence[Sequence[float]]
                                ) -> Dict[str, Any]:
    """Crossed row x anchor variance components for a balanced matrix.

    ``matrix[i][j]`` is the residual of measurement row *i* against anchor
    *j*.  Returns sums of squares, mean squares and method-of-moments variance
    components for the row effect, the anchor effect and the interaction.
    ``None`` if the matrix is empty or not balanced.
    """
    rows = [list(map(float, r)) for r in matrix if r]
    if not rows:
        return {}
    a = len(rows[0])
    n = len(rows)
    if a < 2 or n < 2 or any(len(r) != a for r in rows):
        return {}
    grand = sum(sum(r) for r in rows) / (n * a)
    row_means = [sum(r) / a for r in rows]
    col_means = [sum(rows[i][j] for i in range(n)) / n for j in range(a)]
    ss_row = a * sum((m - grand) ** 2 for m in row_means)
    ss_anchor = n * sum((m - grand) ** 2 for m in col_means)
    ss_total = sum((x - grand) ** 2 for r in rows for x in r)
    ss_resid = ss_total - ss_row - ss_anchor
    df_row, df_anchor, df_resid = n - 1, a - 1, (n - 1) * (a - 1)
    ms_row = ss_row / df_row
    ms_anchor = ss_anchor / df_anchor
    ms_resid = ss_resid / df_resid if df_resid > 0 else 0.0
    var_resid = ms_resid
    var_row = max(0.0, (ms_row - ms_resid) / a)
    var_anchor = max(0.0, (ms_anchor - ms_resid) / n)
    total = var_row + var_anchor + var_resid
    if total <= 0.0:
        return {"n_rows": n, "n_anchors": a, "ss_total": ss_total,
                "var_row": 0.0, "var_anchor": 0.0, "var_resid": 0.0,
                "share_row": 0.0, "share_anchor": 0.0, "share_resid": 0.0}
    return {
        "n_rows": n, "n_anchors": a, "ss_total": ss_total,
        "ss_row": ss_row, "ss_anchor": ss_anchor, "ss_resid": ss_resid,
        "ms_row": ms_row, "ms_anchor": ms_anchor, "ms_resid": ms_resid,
        "var_row": var_row, "var_anchor": var_anchor, "var_resid": var_resid,
        "share_row": var_row / total, "share_anchor": var_anchor / total,
        "share_resid": var_resid / total,
    }


def granularity_ladder(values: Sequence[float],
                       definitions: Sequence[Tuple[str, Sequence[Any]]],
                       n_boot: int = 0, seed: int = 0
                       ) -> List[Dict[str, Any]]:
    """ICC / DEFF / n_eff for the same outcome under several unit choices.

    With ``n_boot > 0`` each rung also carries a cluster-bootstrap 95% interval
    for ICC and DEFF (whole clusters resampled, :func:`bootstrap_cluster_ci`).
    The interval is as informative as the estimate: a rung backed by three
    clusters has a huge interval, one backed by hundreds a tight one.
    """
    from .design_effect import bootstrap_cluster_ci, cluster_stats

    out: List[Dict[str, Any]] = []
    for j, (name, ids) in enumerate(definitions):
        groups: Dict[Any, List[float]] = {}
        for v, k in zip(values, ids):
            groups.setdefault(k, []).append(float(v))
        gl = list(groups.values())
        st = cluster_stats(gl)
        if st is None:
            continue
        row = {"unit": name, "n_clusters": st["n_clusters"],
               "n_rows": st["n_rows"], "icc": st["icc"], "deff": st["deff"],
               "n_eff": st["n_eff"], "se_inflation": st["se_inflation"]}
        if n_boot and st["n_clusters"] >= 3:
            ci = bootstrap_cluster_ci(gl, n_boot=n_boot, seed=seed + 17 * j)
            if ci:
                row.update({"icc_lo": ci["icc_lo"], "icc_hi": ci["icc_hi"],
                            "deff_lo": ci["deff_lo"], "deff_hi": ci["deff_hi"]})
        out.append(row)
    return out
