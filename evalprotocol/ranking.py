"""Leaderboard resolution: which ranks can a benchmark actually resolve?

A leaderboard orders ``k`` algorithms by a test-set average, but the order is
only meaningful where the gaps exceed what the design can resolve.  Every
function here takes ``{algorithm: [per-unit score]}`` with the units aligned
(unit = an independent test instance, not a row), and turns it into

* average ranks and the Friedman test (the textbook omnibus test),
* the Nemenyi critical difference and the non-significant cliques,
* a pairwise exact-Wilcoxon matrix with Holm correction on the unit means,
* the bootstrap distribution of each algorithm's rank (rank stability),
* the smallest gap the design could resolve between adjacent entries.

The distinction that matters for the paper: a leaderboard has ``k`` entries
but the evidence for the ordering is a set of paired comparisons on ``G``
units.  When ``G`` is small the ordering can be stable-looking and still
unresolvable -- the stability of a bootstrap rank is a statement about
resampling noise, not about whether the gap is testable.  The two are reported
side by side so they cannot be confused.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from evalprotocol.inference import holm_adjust, wilcoxon_signed_rank
from evalprotocol.power import mde_paired
from evalprotocol.theory import min_pairs

__all__ = [
    "pairwise_floor",
    "average_ranks",
    "friedman",
    "critical_difference",
    "nemenyi_pvalue",
    "nonsignificant_cliques",
    "bootstrap_ranks",
    "adjacent_resolution",
    "resolution_report",
]

try:  # pragma: no cover - exercised through the public functions
    from scipy.stats import friedmanchisquare as _friedman
    from scipy.stats import studentized_range as _sr
except Exception:  # pragma: no cover
    _friedman = None
    _sr = None


# ---------------------------------------------------------------------------
# the floor for a full leaderboard
# ---------------------------------------------------------------------------
def pairwise_floor(k: int, alpha: float = 0.05) -> int:
    """Fewest units at which *any* pairwise difference can reach significance.

    A leaderboard with ``k`` entries makes ``m = k (k - 1) / 2`` comparisons;
    Holm's smallest threshold is ``alpha / m`` and the exact two-sided
    Wilcoxon p-value cannot go below ``2^(1 - n)``.  Below the returned
    number of units no pairwise difference can be rejected at all, whatever
    the effect.
    """
    if k < 2:
        return 0
    return int(min_pairs(alpha, k * (k - 1) // 2))


# ---------------------------------------------------------------------------
# ranks and the omnibus test
# ---------------------------------------------------------------------------
def _rank_values(vals: Sequence[float]) -> List[float]:
    """Average ranks (1 = smallest), ties share their mean rank."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(vals[order[j + 1]] - vals[order[i]]) <= 1e-12:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = r
        i = j + 1
    return ranks


def _aligned(scores: Mapping[str, Sequence[float]]) -> Tuple[List[str], List[List[float]]]:
    names = list(scores)
    if not names:
        return [], []
    n = min(len(scores[a]) for a in names)
    return names, [list(scores[a])[:n] for a in names]


def average_ranks(scores: Mapping[str, Sequence[float]]) -> Dict[str, float]:
    """Average per-unit rank of every algorithm (1 = lowest error)."""
    names, rows = _aligned(scores)
    if not names or not rows[0]:
        return {}
    totals = {a: 0.0 for a in names}
    for u in range(len(rows[0])):
        ranks = _rank_values([rows[i][u] for i in range(len(names))])
        for i, a in enumerate(names):
            totals[a] += ranks[i]
    return {a: totals[a] / len(rows[0]) for a in names}


def friedman(scores: Mapping[str, Sequence[float]]) -> Dict[str, Any]:
    """Friedman test on the per-unit scores; returns stat, df and p."""
    names, rows = _aligned(scores)
    if len(names) < 3 or not rows or len(rows[0]) < 2:
        return {"stat": float("nan"), "df": max(len(names) - 1, 0),
                "p": float("nan"), "ranks": average_ranks(scores)}
    n, k = len(rows[0]), len(names)
    ranks = average_ranks(scores)
    if _friedman is not None:
        try:
            stat, p = _friedman(*[list(r) for r in rows])
            if stat != stat or p != p:  # all columns identical: zero variance
                return {"stat": 0.0, "df": k - 1, "p": 1.0, "ranks": ranks}
            return {"stat": float(stat), "df": k - 1, "p": float(p),
                    "ranks": ranks}
        except Exception:
            pass
    # tie-corrected chi-square fallback
    ss = sum(ranks[a] ** 2 for a in names)
    stat = 12.0 / (n * k * (k + 1)) * ss - 3.0 * n * (k + 1)
    from scipy.stats import chi2 as _chi2
    return {"stat": float(stat), "df": k - 1,
            "p": float(_chi2.sf(stat, k - 1)), "ranks": ranks}


# ---------------------------------------------------------------------------
# Nemenyi critical difference and the cliques it defines
# ---------------------------------------------------------------------------
def _q(k: int, alpha: float) -> float:
    if _sr is None:
        raise RuntimeError("scipy is required for the Nemenyi critical difference")
    return float(_sr.ppf(1.0 - alpha, k, float("inf")))


def critical_difference(k: int, n_units: int, alpha: float = 0.05) -> float:
    """Nemenyi CD for ``k`` algorithms on ``n_units`` paired units."""
    if k < 2 or n_units < 1:
        return float("nan")
    return _q(k, alpha) * math.sqrt(k * (k + 1) / (6.0 * n_units))


def nemenyi_pvalue(diff: float, k: int, n_units: int) -> float:
    """Two-sided Nemenyi p-value for a rank difference ``diff``."""
    if k < 2 or n_units < 1 or _sr is None:
        return float("nan")
    se = math.sqrt(k * (k + 1) / (6.0 * n_units))
    if se <= 0:
        return float("nan")
    return float(_sr.sf(abs(diff) / se, k, float("inf")))


def nonsignificant_cliques(ranks: Mapping[str, float],
                           cd: float) -> List[List[str]]:
    """Maximal groups of algorithms whose ranks differ by at most ``cd``.

    Returns cliques ordered by their best rank; each clique is a list of
    algorithm names sorted by rank.  Two algorithms in the same clique cannot
    be separated by the Nemenyi test.
    """
    ordered = sorted(ranks.items(), key=lambda t: (t[1], t[0]))
    if not ordered or not (cd == cd):
        return []
    raw: List[List[str]] = []
    for i in range(len(ordered)):
        group = [ordered[i][0]]
        for j in range(i + 1, len(ordered)):
            if ordered[j][1] - ordered[i][1] <= cd + 1e-12:
                group.append(ordered[j][0])
            else:
                break
        raw.append(group)
    # keep maximal sets only
    out: List[List[str]] = []
    for g in raw:
        s = set(g)
        if any(s < set(h) for h in raw):
            continue
        if not any(set(g) == set(h) for h in out):
            out.append(g)
    return out


# ---------------------------------------------------------------------------
# bootstrap rank stability
# ---------------------------------------------------------------------------
def bootstrap_ranks(scores: Mapping[str, Sequence[float]], n_boot: int = 2000,
                    seed: int = 20260101,
                    alpha: float = 0.05) -> Dict[str, Dict[str, float]]:
    """Resample units with replacement and record every algorithm's rank.

    For each algorithm: probability of being (tied for) first, mean rank, the
    ``alpha`` interval of its rank and the probability of staying inside the
    top two.  Rank is by the resampled mean score (ties averaged).
    """
    names, rows = _aligned(scores)
    if not names or not rows[0]:
        return {}
    n = len(rows[0])
    rng = random.Random(seed)
    ranks: Dict[str, List[float]] = {a: [] for a in names}
    wins: Dict[str, int] = {a: 0 for a in names}
    top2: Dict[str, int] = {a: 0 for a in names}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        means = [sum(r[i] for i in idx) / n for r in rows]
        rk = _rank_values(means)
        best = min(rk)
        for i, a in enumerate(names):
            ranks[a].append(rk[i])
            if rk[i] <= best + 1e-9:
                wins[a] += 1
            if rk[i] <= 2.0 + 1e-9:
                top2[a] += 1
    out: Dict[str, Dict[str, float]] = {}
    for a in names:
        rs = sorted(ranks[a])
        lo = rs[max(0, int(math.floor(alpha / 2.0 * n_boot)))]
        hi = rs[min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)]
        out[a] = {
            "win_prob": wins[a] / n_boot,
            "top2_prob": top2[a] / n_boot,
            "mean_rank": sum(rs) / n_boot,
            "rank_lo": lo,
            "rank_hi": hi,
        }
    return out


# ---------------------------------------------------------------------------
# adjacent-gap resolution
# ---------------------------------------------------------------------------
def adjacent_resolution(scores: Mapping[str, Sequence[float]],
                        alpha: float = 0.05, power: float = 0.8,
                        m_comparisons: int = 1,
                        min_units: int = 0) -> List[Dict[str, Any]]:
    """For each adjacent pair on the leaderboard, gap vs smallest detectable gap.

    The gap is measured on the same per-unit metric the leaderboard is built
    from; the MDE is the paired-unit minimum detectable difference at the
    observed number of units, expressed as a percentage of the better entry.
    ``m_comparisons`` is the number of pairwise tests the leaderboard runs: the
    MDE is evaluated at the Holm threshold ``alpha / m_comparisons`` so that
    ``resolvable`` agrees with the pairwise verdict.  ``resolvable`` is true
    only when the observed gap is positive and reaches that MDE.
    """
    names, rows = _aligned(scores)
    if len(names) < 2 or not rows[0]:
        return []
    by_name = dict(zip(names, rows))
    means = {a: sum(by_name[a]) / len(by_name[a]) for a in names}
    order = sorted(names, key=lambda a: (means[a], a))
    n = len(rows[0])
    alpha_eff = alpha / max(1, m_comparisons)
    out: List[Dict[str, Any]] = []
    for hi, lo in zip(order[:-1], order[1:]):
        d = [x - y for x, y in zip(by_name[lo], by_name[hi])]
        sd = _sd(d)
        gap = means[lo] - means[hi]
        if sd == sd and sd == 0.0:
            # a constant difference has no sampling noise: any positive gap is
            # resolved at any number of units
            mde = 0.0
        else:
            mde = mde_paired(sd, n, alpha=alpha_eff, power=power)
        out.append({
            "higher": hi,
            "lower": lo,
            "gap": gap,
            "gap_pct": 100.0 * gap / means[hi] if means[hi] else None,
            "sd_diff": sd,
            "mde": mde,
            "mde_pct": 100.0 * mde / means[hi] if (mde and means[hi]) else None,
            "resolvable": bool(gap > 0 and mde is not None and gap >= mde
                               and n >= max(1, min_units)),
        })
    return out


def _sd(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# ---------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------
def resolution_report(scores: Mapping[str, Sequence[float]],
                      alpha: float = 0.05, n_boot: int = 2000,
                      seed: int = 20260101) -> Dict[str, Any]:
    """Everything the paper needs about one leaderboard."""
    names, rows = _aligned(scores)
    if not names:
        return {}
    by_name = dict(zip(names, rows))
    n = len(rows[0])
    k = len(names)
    floor = pairwise_floor(k, alpha)
    means = {a: sum(by_name[a]) / n for a in names}
    order = sorted(names, key=lambda a: (means[a], a))
    ranks = average_ranks(scores)
    fr = friedman(scores)
    cd = critical_difference(k, n, alpha)
    cliques = nonsignificant_cliques(ranks, cd)

    pairs: List[Dict[str, Any]] = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = names[i], names[j]
            _, p = wilcoxon_signed_rank(by_name[a], by_name[b])
            pairs.append({"a": a, "b": b, "p_raw": float(p),
                          "rank_diff": abs(ranks[a] - ranks[b])})
    adj = holm_adjust([p["p_raw"] for p in pairs])
    for p, pa in zip(pairs, adj):
        p["p_holm"] = float(pa)
        p["significant"] = bool(pa < alpha)
    pmat = {(p["a"], p["b"]): p for p in pairs}

    stability = bootstrap_ranks(scores, n_boot=n_boot, seed=seed, alpha=alpha)
    adjacent = adjacent_resolution(scores, alpha=alpha,
                                   m_comparisons=len(pairs),
                                   min_units=floor)

    n_sig = sum(1 for p in pairs if p["significant"])
    return {
        "n_units": n,
        "n_algorithms": k,
        "alpha": alpha,
        "m_pairs": len(pairs),
        "n_min_for_any_pair": floor,
        "can_resolve_any_pair": bool(n >= floor),
        "mean_error": means,
        "order": order,
        "mean_rank": ranks,
        "friedman": fr,
        "critical_difference": cd,
        "cliques": cliques,
        "n_cliques": len(cliques),
        "pairwise": [
            {"a": p["a"], "b": p["b"], "p_raw": p["p_raw"],
             "p_holm": p["p_holm"], "significant": p["significant"],
             "rank_diff": p["rank_diff"]} for p in pairs
        ],
        "n_pairs": len(pairs),
        "n_pairs_resolvable": n_sig,
        "fraction_resolvable": (n_sig / len(pairs)) if pairs else None,
        "stability": stability,
        "rank1_confidence": stability[order[0]]["win_prob"] if stability else None,
        "adjacent": adjacent,
        "n_adjacent_resolvable": sum(1 for a in adjacent if a["resolvable"]),
        "median_adjacent_mde_pct": _median(
            [a["mde_pct"] for a in adjacent if a["mde_pct"] is not None]),
    }


def _median(xs: Sequence[float]):
    ys = sorted(xs)
    if not ys:
        return None
    m = len(ys) // 2
    return ys[m] if len(ys) % 2 else 0.5 * (ys[m - 1] + ys[m])
