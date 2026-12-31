"""A positive control: the same real effect certified at 65 units, unresolvable at 7.

Every comparison in the main study ends in "unresolved" or "pseudo-replicated",
which invites the reading that the diagnostic only ever says no.  This script
shows the other side.  On UJIIndoorLoc a deliberately weak baseline (predict
the library centroid) is compared with the best fingerprint learner; the
improvement is large and real.  The paired exact test is then run on the first
k independent units for a ladder of k, and the label is recorded at every rung.

Prediction of the design equation (``evalprotocol.design``): with m baselines
under Holm the exact test cannot reject below k = floor(1 + log2(m/alpha)) + 1,
so the same improvement must switch from "supported" to "resolution-limited"
as k crosses the boundary -- while the row-level test, which sees hundreds of
rows at every k, calls every rung significant.

Run:  python -m evalprotocol.examples.positive_case
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List

from evalprotocol import EvaluationProtocol
from evalprotocol.examples.acl_real import score
from evalprotocol.examples.design_effect_study import unit_rows
from evalprotocol.examples.multi_dataset import _fp_arrays, case_specs
from evalprotocol.inference import holm_adjust, wilcoxon_signed_rank
from evalprotocol.power import required_units
from evalprotocol.theory import min_pairs

OUTDIR = os.path.join("output", "evalprotocol_design")
K_LADDER = (5, 6, 7, 8, 9, 10, 12, 16, 21, 32, 48, 65)


def fp_offset(view, budget):
    """Positive control: library centroid shifted by a fixed 60 m.

    UJIIndoorLoc units are single spaces whose library samples share one
    coordinate, so predicting the centroid is already a competent predictor;
    a 60 m offset makes the error known and large (~90 % worse than the
    winner), which is what a calibration of the diagnostic needs.
    """
    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    c = XY.mean(axis=0) + 60.0
    return [tuple(c) for _ in Q]


def _unit_rmse(units: List[List[float]]) -> List[float]:
    return [math.sqrt(sum(e * e for e in u) / len(u)) for u in units]


def _welch(a: List[float], b: List[float]) -> float:
    from scipy import stats

    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def _median(xs):
    ys = sorted(xs)
    if not ys:
        return None
    mid = len(ys) // 2
    return ys[mid] if len(ys) % 2 else 0.5 * (ys[mid - 1] + ys[mid])


def run() -> Dict[str, Any]:
    spec = next(s for s in case_specs() if s[0] == "uji")
    _, cfg, factory, algos, _ = spec
    algos = dict(algos)
    algos["OFFSET"] = fp_offset

    proto = EvaluationProtocol(cfg, factory, score)
    study = proto.study(algos)
    winner = study.selected
    m = len(study.comparison.pairs)
    boundary = min_pairs(cfg.alpha, m)

    rows = {a: unit_rows(r) for a, r in study.test.items()}
    w_units, g_units = rows[winner], rows["OFFSET"]
    w_rmse, g_rmse = _unit_rmse(w_units), _unit_rmse(g_units)
    G = min(len(w_rmse), len(g_rmse))
    w_rmse, g_rmse = w_rmse[:G], g_rmse[:G]
    d_full = [w - g for w, g in zip(w_rmse, g_rmse)]
    sd_d = math.sqrt(sum((x - sum(d_full) / G) ** 2 for x in d_full) / (G - 1))
    effect_pct = (sum(g_rmse) / G - sum(w_rmse) / G) / (sum(g_rmse) / G) * 100.0

    # protocol's own verdict on the winner-vs-GLOBAL pair (full 65 units)
    pr = study.comparison.pairs.get("OFFSET")
    protocol_verdict = None if pr is None else {
        "p_raw": pr.p_raw, "p_holm": pr.p_holm,
        "significant": bool(pr.significant), "cliffs_delta": pr.delta}

    curve: List[Dict[str, Any]] = []
    for k in K_LADDER:
        if k > G:
            continue
        wk = w_rmse[:k]
        gk = g_rmse[:k]
        dk = [a - b for a, b in zip(wk, gk)]
        _, p_w = wilcoxon_signed_rank(wk, gk)
        # optimistic Holm: treat this pair as the smallest p-value, so the
        # adjusted p is m * p; rejection is possible iff p < alpha / m
        p_holm = min(1.0, m * p_w)
        naive_p = _welch([e for u in w_units[:k] for e in u],
                         [e for u in g_units[:k] for e in u])
        mean_diff = sum(dk) / k
        t_p = None
        if sd_d > 0:
            from scipy import stats
            se = math.sqrt(sum((x - mean_diff) ** 2 for x in dk) / (k - 1) / k)
            t_p = float(2.0 * stats.t.sf(abs(mean_diff / se), k - 1))
        if p_holm < cfg.alpha:
            label = "supported"
        elif p_w < cfg.alpha:
            label = "resolution_limited"
        else:
            label = "unresolved"
        curve.append({
            "k_units": k,
            "n_rows": sum(len(u) for u in w_units[:k]),
            "mean_improvement_pct": (sum(gk) - sum(wk)) / sum(gk) * 100.0,
            "paired_t_p": t_p,
            "exact_wilcoxon_p": p_w,
            "holm_p_optimistic": p_holm,
            "holm_threshold": cfg.alpha / m,
            "naive_welch_row_p": naive_p,
            "label": label,
            "attainable": k >= boundary,
        })

    return {
        "dataset": "uji",
        "winner": winner,
        "baseline": "OFFSET (library centroid + 60 m)",
        "m_baselines": m,
        "alpha": cfg.alpha,
        "min_units_for_resolution": boundary,
        "n_units": G,
        "n_rows": sum(len(u) for u in w_units[:G]),
        "effect_pct": effect_pct,
        "sd_paired_diff": sd_d,
        "units_needed_20pct": required_units(sd_d, 0.20 * (sum(g_rmse) / G)),
        "protocol_verdict": protocol_verdict,
        "curve": curve,
    }


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    out = run()
    with open(os.path.join(OUTDIR, "positive_case.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False, default=str)
    v = out["protocol_verdict"] or {}
    print(f"[positive] uji winner={out['winner']} vs offset: effect="
          f"{out['effect_pct']:.1f}% units={out['n_units']} rows={out['n_rows']} "
          f"m={out['m_baselines']} boundary={out['min_units_for_resolution']}")
    print(f"  protocol (full sample): p_raw={v.get('p_raw')} p_holm={v.get('p_holm')} "
          f"significant={v.get('significant')}")
    for c in out["curve"]:
        print(f"  k={c['k_units']:2d} rows={c['n_rows']:4d} "
              f"effect={c['mean_improvement_pct']:.0f}% "
              f"wilcoxon p={c['exact_wilcoxon_p']:.4g} "
              f"holm*={c['holm_p_optimistic']:.4g} "
              f"naive_row p={c['naive_welch_row_p']:.3g} -> {c['label']}")
    print("artifacts:", os.path.join(OUTDIR, "positive_case.json"))


if __name__ == "__main__":
    main()
