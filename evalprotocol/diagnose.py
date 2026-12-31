r"""Claim diagnosis: which claims die, and why.

A benchmark comparison that reports a significance verdict is answering two
different questions at once, and conflating them is what makes the literature
unreadable:

1. *Is the comparison structurally valid?*  Rows inside a measurement position,
   session or space are correlated, so a row-level test uses a standard error
   that is too small by approximately ``sqrt(DEFF)``.  A claim that survives
   only because of this is **pseudo-replicated**.
2. *Does the study design have enough independent units to resolve the claim
   at the pre-specified test at all?*  The exact paired Wilcoxon test cannot
   return a two-sided p-value below ``2^(1-n)`` with ``n`` independent units
   (:func:`evalprotocol.theory.p_min_two_sided`), while Holm over ``m``
   baselines compares the smallest p-value against ``alpha/m``.  When
   ``2^(1-n) >= alpha/m`` the test is *blind to the data*: no effect, however
   large, can be called significant.  Such claims are **resolution-limited**,
   not refuted.

The module turns a study's per-pair statistics into a four-way attribution and
reports the shortfall in units against the resolution boundary.  It is the
procedural inverse of the protocol: instead of deciding whether to believe a
claim, it says which repair would make the claim testable at all.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from .theory import min_pairs, p_min_two_sided

__all__ = [
    "LABELS",
    "classify_claim",
    "diagnose_case",
    "diagnose_study",
    "units_shortfall",
    "resolvability_fraction",
]

LABELS = ("supported", "pseudo_replicated", "resolution_limited", "unresolved")


def units_shortfall(n_units: int, m_comparisons: int, alpha: float = 0.05) -> int:
    """Additional independent units needed before rejection is possible at all.

    Zero when the design is already above the boundary of
    :func:`evalprotocol.theory.min_pairs`.
    """
    if n_units < 1 or m_comparisons < 1:
        raise ValueError("n_units and m_comparisons must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    return max(0, int(min_pairs(alpha, m_comparisons)) - int(n_units))


def resolvability_fraction(n_units: int, m_comparisons: int,
                           alpha: float = 0.05) -> float:
    """Room left above the exact test's floor: ``(alpha/m) / 2^(1-n)``.

    The Holm-corrected threshold for the smallest p-value is ``alpha/m``; the
    exact Wilcoxon test cannot go below ``2^(1-n)``.  A ratio >= 1 means the
    threshold sits above the floor and rejection is *possible*; a ratio < 1
    means the test is blind to any effect size.  At ``n = 7, m = 7`` the
    ratio is 0.46: the threshold 0.0073 is below the floor 0.0156.  At
    ``n = 9`` it is 1.83, so the boundary sits at ``min_pairs``.
    """
    if n_units < 1 or m_comparisons < 1:
        raise ValueError("n_units and m_comparisons must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    floor = p_min_two_sided(n_units)
    if floor <= 0.0:
        return float("inf")
    return (alpha / m_comparisons) / floor


def classify_claim(naive_p: Optional[float], corrected_p: Optional[float],
                   paired_t_holm: Optional[float],
                   protocol_p_holm: Optional[float],
                   alpha: float = 0.05) -> Dict[str, Any]:
    """Attribute one claimed improvement to a failure mode (or to support).

    Priority order matters:

    1. ``supported``            -- the pre-specified protocol rejects;
    2. ``resolution_limited``   -- unit-level evidence survives (the paired t
                                   on unit means rejects after Holm, or the
                                   DEFF-corrected test does) yet the exact
                                   rank gate fails: the *design* cannot resolve
                                   the claim, the data do support it;
    3. ``pseudo_replicated``    -- only the row-level test rejects; the
                                   unit-level corrections remove it;
    4. ``unresolved``           -- no evidence at any rung.

    ``naive_p`` / ``corrected_p`` may be ``None`` for a pair that was not
    evaluated at the row level; the classification then relies on the
    remaining rungs.
    """
    p_prot = 1.0 if protocol_p_holm is None else float(protocol_p_holm)
    p_naive = 1.0 if naive_p is None else float(naive_p)
    p_corr = 1.0 if corrected_p is None else float(corrected_p)
    p_t = 1.0 if paired_t_holm is None else float(paired_t_holm)

    if p_prot < alpha:
        label, why = "supported", "protocol rejects after Holm"
    elif p_t < alpha or p_corr < alpha:
        label, why = "resolution_limited", (
            "unit-level evidence survives but the exact rank gate cannot "
            "resolve it at this number of units")
    elif p_naive < alpha:
        label, why = "pseudo_replicated", (
            "row-level significance removed once the design effect is paid")
    else:
        label, why = "unresolved", "no rung reaches significance"
    return {"label": label, "reason": why,
            "naive_p": naive_p, "corrected_p": corrected_p,
            "paired_t_p_holm": paired_t_holm,
            "protocol_p_holm": protocol_p_holm}


def diagnose_case(case: Dict[str, Any], alpha: float = 0.05) -> Dict[str, Any]:
    """Diagnose every pair of one study case (the JSON written by the study)."""
    pairs = case.get("pairs") or []
    m = len(pairs)
    n_units = int(case.get("n_units") or 0)
    rows: List[Dict[str, Any]] = []
    for p in pairs:
        d = classify_claim(p.get("naive_p"), p.get("corrected_p"),
                           p.get("paired_t_p_holm"),
                           p.get("protocol_p_holm"), alpha)
        d["baseline"] = p.get("baseline")
        d["improvement_pct"] = p.get("naive_improvement_pct")
        d["deff"] = p.get("deff")
        rows.append(d)
    counts = {k: 0 for k in LABELS}
    for r in rows:
        counts[r["label"]] += 1
    # the m used for Holm is the number of pairs in the case
    min_units = min_pairs(alpha, m) if m else 0
    return {
        "dataset": case.get("dataset"),
        "n_units": n_units,
        "n_pairs": m,
        "alpha": alpha,
        "min_units_for_resolution": min_units,
        "units_shortfall": units_shortfall(n_units, m, alpha) if (n_units and m) else None,
        "resolvability_fraction": (resolvability_fraction(n_units, m, alpha)
                                   if (n_units and m) else None),
        "p_min_attainable": p_min_two_sided(n_units) if n_units else None,
        "counts": counts,
        "pairs": rows,
    }


def diagnose_study(design_effect: Dict[str, Any], alpha: float = 0.05
                   ) -> Dict[str, Any]:
    """Run :func:`diagnose_case` over every case of a design-effect study."""
    cases = [diagnose_case(c, alpha) for c in design_effect.get("cases", [])]
    total = {k: sum(c["counts"][k] for c in cases) for k in LABELS}
    per_ds = {c["dataset"]: c for c in cases}
    return {
        "track": design_effect.get("summary", {}).get("track"),
        "alpha": alpha,
        "n_cases": len(cases),
        "n_pairs": sum(c["n_pairs"] for c in cases),
        "counts": total,
        "cases": cases,
        "by_dataset": {
            k: {"n_units": v["n_units"], "n_pairs": v["n_pairs"],
                "min_units_for_resolution": v["min_units_for_resolution"],
                "units_shortfall": v["units_shortfall"],
                "resolvability_fraction": v["resolvability_fraction"],
                "counts": v["counts"]}
            for k, v in per_ds.items()
        },
    }
