"""Case study on a public, real-world UWB data set (ACL).

This example runs the *same* enforcement path as the synthetic demonstration,
but on measured ranges from the Aircraft Cabin Localization data set
(doi:10.5281/zenodo.18373850).  Two things are demonstrated:

1. The published CSV carries truth-bearing columns (``true_range``,
   ``residual_range``, ``ref_x``, ``ref_y``).  The loader discards all four;
   only anchor coordinates and noisy measured ranges reach the algorithms.
2. The released ``uwb_test.csv`` rows are a strict subset of
   ``uwb_train.csv``.  The protocol therefore defines its own group-disjoint
   split by measurement trajectory, and pairs algorithms on those instances.

A deliberately loose analysis (pooling all row errors and using an unpaired
Welch test) is computed alongside the protocol's paired Wilcoxon + Holm gate,
so the two conclusions can be compared on exactly the same predictions.

Run:  python -m evalprotocol.examples.acl_real
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Any, Dict, List, Sequence, Tuple

from evalprotocol import Claim, EvaluationProtocol, ProtocolConfig, verify_claims
from evalprotocol.datasets import (CITATION, acl_instance_factory, audit_acl_split,
                                   load_acl)
from evalprotocol.reporting import write_bundle

OUTDIR = os.path.join("output", "evalprotocol_acl")
SPLIT_OF = {s: "dev" for s in range(1, 7)}
SPLIT_OF.update({s: "validation" for s in range(7, 13)})
SPLIT_OF.update({s: "test" for s in range(13, 20)})
BUDGET = 8000


# --------------------------------------------------------------------------
# Algorithms.  All three receive only (public points, budget).  None of them
# can see truth, validity, true_range or residual_range.
# --------------------------------------------------------------------------
def _centroid(points: Sequence) -> Tuple[float, float]:
    sx = sy = 0.0
    n = 0
    for anchors, _ in points:
        for ax, ay in anchors:
            sx += ax
            sy += ay
            n += 1
    return sx / n, sy / n


def _refine(anchors, ranges, start, step, rounds, mode, budget):
    x, y = start
    for _ in range(rounds):
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if mode == "rand":
                    jx = random.uniform(0.85, 1.15)
                    jy = random.uniform(0.85, 1.15)
                else:
                    jx = jy = 1.0
                cand.append((x + dx * step * jx, y + dy * step * jy))
        budget.consume(len(cand))

        def cost(p):
            px, py = p
            total = 0.0
            for (ax, ay), r in zip(anchors, ranges):
                e = math.hypot(px - ax, py - ay) - r
                if mode == "robust":
                    a = abs(e)
                    total += 0.5 * min(a, 1.5) ** 2 + 1.5 * max(a - 1.5, 0.0)
                else:
                    total += e * e
            return total

        x, y = min(cand, key=cost)
        step *= 0.55
    return x, y


def solve_ls(view, budget):
    """Least-squares grid refinement, deterministic."""
    points = view.inputs["points"]
    start = _centroid(points)
    return [_refine(a, r, start, 4.0, 4, "ls", budget)
            for a, r in points]


def solve_robust(view, budget):
    """Huber-style IRLS grid refinement, deterministic, NLOS-tolerant."""
    points = view.inputs["points"]
    start = _centroid(points)
    return [_refine(a, r, start, 4.0, 4, "robust", budget)
            for a, r in points]


def solve_rand(view, budget):
    """Least squares with jittered candidates; exposes restart variance."""
    points = view.inputs["points"]
    start = _centroid(points)
    return [_refine(a, r, start, 4.0, 4, "rand", budget)
            for a, r in points]


def solve_leak(view, budget):
    """Mis-designed algorithm that tries to use the CSV's truth columns."""
    leaked = view.inputs["true_range"]
    return [(float(r), 0.0) for r in leaked[:1]]


def score(instance, prediction) -> Dict[str, float]:
    """Score in the parent, where sealed truth and the validity mask live."""
    errs = []
    for (px, py), (tx, ty), ok in zip(prediction, instance.truth,
                                      instance.valid):
        errs.append(math.hypot(px - tx, py - ty) if ok else 0.0)
    valid_err = [e for e, ok in zip(errs, instance.valid) if ok]
    rmse = math.sqrt(sum(e * e for e in valid_err) / len(valid_err)) \
        if valid_err else float("nan")
    mean_all = math.sqrt(sum(e * e for e in errs) / len(errs)) if errs else float("nan")
    coverage = sum(instance.valid) / len(instance.valid)
    # ``row_errors`` holds the rows the instance declares valid.  Rows with an
    # unidentifiable position are excluded rather than scored as zero error:
    # a placeholder zero would look like a perfect prediction and would
    # silently shrink every row-level statistic.
    return {"rmse": rmse, "mean_all": mean_all, "coverage": coverage,
            "row_errors": valid_err}


def loose_analysis(study, metric: str = "rmse") -> Dict[str, Any]:
    """Typical 'loose' analysis: pool rows, ignore pairing, unpaired t-test."""
    from scipy import stats

    winner = study.selected
    out = {}
    for name, res in study.test.items():
        if name == winner:
            continue
        w = [e for trials in study.test[winner].by_seed.values()
             if trials for e in trials[0].get("row_errors", [])]
        b = [e for trials in res.by_seed.values()
             if trials for e in trials[0].get("row_errors", [])]
        if not w or not b:
            continue
        t, p = stats.ttest_ind(w, b, equal_var=False)
        mw, mb = sum(w) / len(w), sum(b) / len(b)
        out[name] = {"n_rows_winner": len(w), "n_rows_baseline": len(b),
                     "mean_winner": mw, "mean_baseline": mb,
                     "improvement_pct": (mb - mw) / mb * 100.0,
                     "welch_t": float(t), "welch_p": float(p),
                     "significant_0_05": bool(p < 0.05)}
    return out


def main() -> None:
    data = load_acl()
    split_audit = audit_acl_split()
    protocol = EvaluationProtocol(
        ProtocolConfig(splits={"dev": [1, 6],
                               "validation": [7, 6],
                               "test": [13, 7]},
                       restarts=2, budget=BUDGET, budget_tolerance=1.05,
                       alpha=0.05, metric="rmse", isolate=True,
                       description="ACL UWB real-data case study"),
        acl_instance_factory(data, SPLIT_OF), score)

    algorithms = {"LS": solve_ls, "ROBUST": solve_robust, "RAND": solve_rand}

    # A data-level leakage attempt: the source CSV contains true_range, but the
    # loader never puts it in the public view.  The trial must fail.
    leak_blocked = False
    try:
        protocol.evaluate("LEAK", solve_leak, "test")
    except RuntimeError:
        leak_blocked = True
    if not leak_blocked:
        raise AssertionError("truth-bearing CSV column reached an algorithm")

    study = protocol.study(algorithms)
    winner = study.selected
    comp = study.comparison
    agg = study.test[winner].aggregate("rmse")
    loose = loose_analysis(study)

    claims = []
    for name, pair in comp.pairs.items():
        claims.append(Claim(
            claim_id=f"C-{name}",
            statement=f"{winner} versus {name} on test trajectories",
            split="test", metric="rmse", value=agg.mean,
            comparator=name, comparator_value=pair.baseline_mean,
            p_holm=pair.p_holm, effect=pair.delta,
            ci=(pair.ci_low, pair.ci_high),
            asserts_significance=False))
    checks = verify_claims(claims, comp, agg)
    write_bundle(study, checks, OUTDIR)

    case = {
        "dataset": CITATION,
        "n_rows": data.n_rows,
        "n_trajectories": len(data.trajectory_ids()),
        "sha256": data.sha256,
        "released_split_audit": split_audit,
        "public_view_columns": ["anchors", "measured_range"],
        "withheld_truth_columns": ["ref_x", "ref_y", "true_range",
                                   "residual_range"],
        "leak_attempt_rejected": leak_blocked,
        "selection": {"dev": {n: a.aggregate("rmse").mean
                              for n, a in study.dev.items()},
                      "validation": {n: a.aggregate("rmse").mean
                                     for n, a in study.validation.items()},
                      "selected": winner},
        "test": {n: a.aggregate("rmse").as_row() for n, a in study.test.items()},
        "paired_inference": {n: {"improvement_pct": p.improvement_pct,
                                 "p_raw": p.p_raw, "p_holm": p.p_holm,
                                 "cliffs_delta": p.delta,
                                 "ci": [p.ci_low, p.ci_high],
                                 "significant": p.significant,
                                 "n_pairs": p.n}
                             for n, p in comp.pairs.items()},
        "friedman": comp.friedman,
        "loose_row_level_analysis": loose,
        "claim_checks": [{"id": c.claim_id, "ok": c.ok, "reasons": c.reasons}
                         for c in checks],
    }
    with open(os.path.join(OUTDIR, "case_study.json"), "w",
              encoding="utf-8") as fh:
        json.dump(case, fh, ensure_ascii=False, indent=2, default=str)

    print(f"ACL: {data.n_rows} measurements / {len(data.trajectory_ids())} trajectories")
    print(f"released test rows overlapping train: {split_audit['n_overlap']}"
          f"/{split_audit['n_test']}")
    print(f"truth-column access attempt rejected: {leak_blocked}")
    print(f"selected on validation: {winner}")
    for name, a in sorted(study.test.items(),
                          key=lambda kv: kv[1].aggregate("rmse").mean):
        agg_i = a.aggregate("rmse")
        print(f"  {name:7s} test RMSE {agg_i.mean:.3f} m "
              f"(between-SD {agg_i.between_std:.3f}, "
              f"within-SD {agg_i.within_std:.3f}, NFE {agg_i.nfe:.0f})")
    for name, p in comp.pairs.items():
        print(f"  paired vs {name}: {p.improvement_pct:+.1f}%, "
              f"Holm p={p.p_holm:.4g}, delta={p.delta:.2f}, "
              f"CI=[{p.ci_low:.3f},{p.ci_high:.3f}], "
              f"sig={p.significant}")
        if name in loose:
            l = loose[name]
            print(f"    loose row-level: {l['improvement_pct']:+.1f}%, "
                  f"Welch p={l['welch_p']:.4g}, sig={l['significant_0_05']}")
    print(f"artifacts in {OUTDIR}/")


if __name__ == "__main__":
    main()
