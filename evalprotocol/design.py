r"""The design equation: floor, ceiling and effective level of paired designs.

A paired comparison on ``G`` independent units --- measurement positions,
trajectories, zones --- has two independent limits, and a benchmark that
quotes only a row count is blind to both.

Ceiling (rows cannot buy units)
-------------------------------
For a balanced design in which each of ``G`` units contributes ``r`` rows
with intra-class correlation ``rho``, Kish's design effect is
``DEFF = 1 + (r - 1) rho`` and

    n_eff = G r / (1 + (r - 1) rho),        r >= 1.

This is increasing in ``r`` and bounded above by

    n_eff < G / rho          (rho > 0),

with equality only in the limit ``r -> infinity``.  Hence the smallest effect
a design can resolve is bounded below by ``MDE(sd, G / rho)``: **additional
rows in the same positions converge to a ceiling and can never exceed it**.
The rows needed to reach a target ``T`` with ``G`` positions follow from
solving ``n_eff(r) = T``:

    r_min = T (1 - rho) / (G - T rho),     N_min = G r_min,

finite only when ``T < G / rho``.  ``N_min`` is decreasing in ``G`` and
attains its minimum ``T`` at ``G = T`` (one row per position): positions are
the cheaper currency, and the frontier ``N_min(G)`` says how much dearer rows
become when positions are scarce.

Floor (the exact test cannot go low enough)
-------------------------------------------
The two-sided exact Wilcoxon signed-rank test on ``n`` units can only return
p-values from a finite set whose minimum is ``2^(1-n)``
(:func:`evalprotocol.theory.p_min_two_sided`).  With ``m`` comparisons under
Holm the smallest threshold is ``alpha / m``, so no effect is detectable
below ``n = floor(1 + log2(m / alpha)) + 1`` independent units.  Because the
attainable p-values are discrete, the test is also conservative just above
the boundary: the level it actually realises is the largest attainable
p-value not exceeding ``alpha / m`` (:func:`effective_level`), which is
strictly below ``alpha / m`` and jumps to zero at the boundary.

Design equation
---------------
Both limits bind in the same direction, so a design that intends to resolve
an improvement ``delta`` at level ``alpha`` with ``m`` comparisons and power
``1 - beta`` needs at least

    G* = max( floor(1 + log2(m / alpha)) + 1 ,  n_power(delta) )

independent units, and at least ``G*`` rows (one per unit; repeats only add
rows).  :func:`design_units` returns both terms separately, so a planner can
see which one binds.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from .power import required_units
from .theory import min_pairs, p_min_two_sided

__all__ = [
    "attainable_p_values",
    "effective_level",
    "neff_ceiling",
    "rows_for_effective_units",
    "rows_frontier",
    "design_units",
    "design_equation",
]


# ---------------------------------------------------------------------------
# floor: discrete attainable p-values and the realised level
# ---------------------------------------------------------------------------
def _subset_counts(n: int) -> List[int]:
    """Counts of sign assignments with each value of W+ (ranks 1..n)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if n > 60:
        raise ValueError("subset-sum counts are limited to n <= 60")
    total = n * (n + 1) // 2
    counts = [0] * (total + 1)
    counts[0] = 1
    for i in range(1, n + 1):
        for w in range(total, i - 1, -1):
            counts[w] += counts[w - i]
    return counts


def attainable_p_values(n: int) -> List[float]:
    """Sorted distinct two-sided p-values the exact Wilcoxon test can return.

    With ``n`` pairs and no ties there are ``2^n`` sign assignments; the
    two-sided p-value at ``W+ = w`` is ``2 * P(W <= min(w, T - w))`` with
    ``T = n(n+1)/2``, capped at 1.  The smallest element is ``2^(1-n)``.
    """
    counts = _subset_counts(n)
    denom = float(1 << n)
    running = 0
    vals = set()
    for c in counts:
        running += c
        vals.add(min(1.0, 2.0 * running / denom))
    return sorted(vals)


def effective_level(n: int, alpha: float = 0.05, m: int = 1) -> float:
    """Level an exact two-sided test really realises against ``alpha / m``.

    Holm compares the smallest p-value with ``alpha / m``; the test can only
    reject at one of its attainable p-values, so the level it actually
    operates at is the largest attainable p-value not exceeding ``alpha / m``.
    It is ``0.0`` exactly when ``n`` is below the boundary
    (:func:`evalprotocol.theory.min_pairs`); being discrete, it can also be
    much smaller than ``alpha / m`` just above the boundary.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if m < 1:
        raise ValueError("m must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    threshold = alpha / m
    best = 0.0
    for p in attainable_p_values(n):
        if p <= threshold:
            best = p
    return best


# ---------------------------------------------------------------------------
# ceiling: positions cap the effective sample size
# ---------------------------------------------------------------------------
def neff_ceiling(n_positions: int, rho: float) -> float:
    """Supremum of ``n_eff`` over any number of repeated rows per position."""
    if n_positions < 1:
        raise ValueError("n_positions must be >= 1")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [0, 1]")
    if rho == 0.0:
        return float("inf")
    return n_positions / rho


def rows_for_effective_units(target: float, n_positions: int,
                             rho: float) -> Optional[int]:
    """Fewest rows that reach ``n_eff >= target`` with ``n_positions`` units.

    Solves ``G r / (1 + (r - 1) rho) = T`` for ``r`` and returns ``G r``
    rounded up.  ``None`` when ``target`` is at or above the ceiling
    ``G / rho`` (it would need infinitely many rows).
    """
    if n_positions < 1 or target <= 0.0:
        raise ValueError("n_positions and target must be positive")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [0, 1]")
    if rho == 0.0:
        return int(math.ceil(target))
    if rho == 1.0:
        # rows within a position are identical: n_eff == G exactly
        return int(n_positions) if target <= n_positions else None
    if target >= n_positions / rho - 1e-12:
        return None
    r = target * (1.0 - rho) / (n_positions - target * rho)
    r = max(1.0, r)
    n = int(math.ceil(n_positions * r - 1e-9))
    return max(n, n_positions)


def rows_frontier(target: float, rho: float,
                  n_positions: List[int]) -> List[Dict[str, Any]]:
    """The rows-versus-positions frontier for reaching ``n_eff = target``."""
    out = []
    for g in n_positions:
        n = rows_for_effective_units(target, g, rho)
        out.append({"n_positions": int(g), "rows": n,
                    "reachable": n is not None,
                    "rows_per_position": (None if n is None
                                          else round(n / float(g), 3))})
    return out


# ---------------------------------------------------------------------------
# design equation: the larger of the two limits
# ---------------------------------------------------------------------------
def design_units(sd_diff: float, delta: float, alpha: float = 0.05,
                 power: float = 0.8, m: int = 1) -> Dict[str, Any]:
    """Units needed for power ``n_power`` and for resolution ``n_floor``.

    Returns both terms and the binding one.  ``n_floor`` comes from the exact
    rank test's attainable p-values and does not depend on the effect size;
    ``n_power`` comes from the paired t approximation on unit means.
    """
    if sd_diff <= 0.0:
        raise ValueError("sd_diff must be positive")
    if delta == 0.0:
        raise ValueError("delta must be non-zero")
    n_floor = int(min_pairs(alpha, m))
    n_power = required_units(sd_diff, abs(delta), alpha=alpha, power=power)
    if n_power is None:
        return {"n_floor": n_floor, "n_power": None, "units": None,
                "bound_by": None}
    units = max(n_floor, n_power)
    return {
        "n_floor": n_floor,
        "n_power": int(n_power),
        "units": int(units),
        "bound_by": "resolution" if n_floor >= n_power else "power",
        "rows": int(units),   # one row per unit; repeats only add rows
    }


def design_equation(sd_diff: float, mean_ref: float, alpha: float = 0.05,
                    power: float = 0.8, m: int = 1,
                    deltas: tuple = (0.10, 0.20, 0.30)) -> Dict[str, Any]:
    """Design targets for a set of relative improvements."""
    out: Dict[str, Any] = {"alpha": alpha, "power": power, "m": m,
                           "p_min_at_floor": p_min_two_sided(
                               max(1, int(min_pairs(alpha, m)) - 1)),
                           "targets": {}}
    for d in deltas:
        delta = d * mean_ref
        row = design_units(sd_diff, delta, alpha=alpha, power=power, m=m)
        row["delta_rel"] = d
        row["delta_abs"] = delta
        out["targets"][f"{int(round(d * 100))}pct"] = row
    return out
