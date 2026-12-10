"""Paired inference with multiple-comparison control and effect sizes.

Implementations are dependency-light: SciPy is used when available, otherwise
the module falls back to an exact permutation null for small samples or a
tie-corrected normal approximation for larger ones.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Mapping, Sequence, Tuple

try:
    from scipy.stats import chi2 as _chi2
    from scipy.stats import friedmanchisquare as _friedman
    from scipy.stats import wilcoxon as _wilcoxon
except Exception:  # pragma: no cover - exercised only without SciPy
    _chi2 = _friedman = _wilcoxon = None


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _rank_abs(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank test, (statistic, p)."""
    if len(x) != len(y):
        raise ValueError("paired samples must have equal length")
    diffs = [a - b for a, b in zip(x, y)]
    diffs = [d for d in diffs if abs(d) > 1e-12]
    n = len(diffs)
    if n == 0:
        return 0.0, 1.0
    if _wilcoxon is not None:
        for kwargs in ({"method": "exact"}, {"mode": "exact"},
                       {"method": "auto"}, {"mode": "auto"}):
            try:
                res = _wilcoxon(diffs, zero_method="wilcox", correction=False,
                                alternative="two-sided", **kwargs)
                return float(res.statistic), float(res.pvalue)
            except Exception:
                continue
    absd = [abs(d) for d in diffs]
    ranks = _rank_abs(absd)
    w_plus = sum(r for r, d in zip(ranks, diffs) if d > 0)
    mu = n * (n + 1) / 4.0
    if n <= 20 and len(set(absd)) == n:
        obs = abs(w_plus - mu)
        extreme = 0
        for mask in range(1 << n):
            w = sum(ranks[i] for i in range(n) if mask & (1 << i))
            if abs(w - mu) >= obs - 1e-12:
                extreme += 1
        return w_plus, min(1.0, extreme / float(1 << n))
    counts: Dict[float, int] = {}
    for v in absd:
        counts[v] = counts.get(v, 0) + 1
    tie = sum(c ** 3 - c for c in counts.values())
    sigma2 = n * (n + 1) * (2 * n + 1) / 24.0 - tie / 48.0
    if sigma2 <= 0:
        return w_plus, 1.0
    z = (w_plus - mu) / math.sqrt(sigma2)
    return w_plus, min(1.0, max(0.0, 2.0 * (1.0 - _normal_cdf(abs(z)))))


def holm_adjust(pvalues: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjustment; NaNs are preserved in place."""
    indexed = [(i, p) for i, p in enumerate(pvalues) if p == p]
    adjusted = [float("nan")] * len(pvalues)
    indexed.sort(key=lambda t: t[1])
    running = 0.0
    m = len(indexed)
    for rank, (idx, p) in enumerate(indexed):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[idx] = running
    return adjusted


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """P(x>y) - P(x<y); negative means x (winner) has smaller errors."""
    if not x or not y:
        return float("nan")
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / float(len(x) * len(y))


def effect_magnitude(delta: float) -> str:
    if delta != delta:
        return "undetermined"
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 20260101) -> Tuple[float, float]:
    """Percentile CI of the mean with a fixed seed (reproducible intervals)."""
    vals = [float(v) for v in values if v == v]
    if len(vals) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = max(0, int(math.floor(alpha / 2.0 * n_boot)))
    hi = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    return means[lo], means[hi]


def paired_diff_ci(x: Sequence[float], y: Sequence[float],
                   n_boot: int = 2000, alpha: float = 0.05,
                   seed: int = 20260101) -> Tuple[float, float, float]:
    """Mean of x-y and its percentile bootstrap CI."""
    diffs = [a - b for a, b in zip(x, y)]
    if len(diffs) < 2:
        return float("nan"), float("nan"), float("nan")
    lo, hi = bootstrap_ci(diffs, n_boot=n_boot, alpha=alpha, seed=seed)
    return _mean(diffs), lo, hi


def align_paired(winner: Mapping[int, float],
                 baseline: Mapping[int, float]) -> Tuple[List[float], List[float], List[int]]:
    """Align two ``{seed: metric}`` maps on their common seeds."""
    common = sorted(set(winner) & set(baseline))
    return [winner[s] for s in common], [baseline[s] for s in common], common


def mean_ranks(by_algo: Mapping[str, Mapping[int, float]]) -> Dict[str, float]:
    """Average rank per algorithm across jointly observed seeds (1 = best)."""
    if not by_algo:
        return {}
    names = list(by_algo)
    seeds = set(by_algo[names[0]])
    for n in names[1:]:
        seeds &= set(by_algo[n])
    seeds = sorted(seeds)
    totals = {n: 0.0 for n in names}
    for s in seeds:
        vals = sorted(((by_algo[n][s], n) for n in names), key=lambda t: t[0])
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[j + 1][0] == vals[i][0]:
                j += 1
            rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                totals[vals[k][1]] += rank
            i = j + 1
    return {n: totals[n] / len(seeds) for n in names} if seeds else {}


def friedman_test(by_algo: Mapping[str, Mapping[int, float]]) -> Dict[str, float]:
    """Friedman test across algorithms on paired seeds."""
    ranks = mean_ranks(by_algo)
    names = list(by_algo)
    seeds = set(by_algo[names[0]]) if names else set()
    for n in names[1:]:
        seeds &= set(by_algo[n])
    seeds = sorted(seeds)
    if len(names) < 3 or len(seeds) < 3 or not ranks:
        return {"stat": float("nan"), "p": float("nan"), "ranks": ranks}
    if _friedman is not None and len(names) >= 3:
        groups = [[by_algo[n][s] for s in seeds] for n in names]
        stat, p = _friedman(*groups)
        return {"stat": float(stat), "p": float(p), "ranks": ranks}
    n, k = len(seeds), len(names)
    stat = (12.0 * n / (k * (k + 1)) * sum(ranks[x] ** 2 for x in names)
            - 3.0 * n * (k + 1))
    p = float(_chi2.sf(stat, k - 1)) if _chi2 is not None else float("nan")
    return {"stat": stat, "p": p, "ranks": ranks}
