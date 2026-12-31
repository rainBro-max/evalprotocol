"""Multi-dataset case study: four public data sets, eight algorithms each.

Data sets
---------
1. ACL UWB (TUD-ITVS)  -- range-based, 19 trajectories, 8 anchors
2. ACL BLE (TUD-ITVS)  -- range-based, 19 trajectories, 5 anchors
3. UJIIndoorLoc (UCI 310) -- WiFi fingerprinting, 520 WAPs, spatial groups
4. UCI-402 hybrid indoor  -- WiFi fingerprinting, 31 APs, 21 zones

Every data set is evaluated with the same protocol configuration: paired
instances, truth isolation, fixed NFE cap, dev -> validation -> test split.
Range-based cases use eight localisation algorithms; fingerprint cases use
seven distance/regression base learners.  For each data set the script also
computes the "loose" row-level analysis (pool all rows, unpaired Welch t)
so that the two decision rules can be compared on identical predictions.

Run:  python -m evalprotocol.examples.multi_dataset
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from evalprotocol import EvaluationProtocol, ProtocolConfig
from evalprotocol.datasets import (acl_instance_factory, load_acl, load_acl_ble,
                                   load_uci402, load_uji, uci402_instance_factory,
                                   uci402_splits, uji_instance_factory,
                                   uji_splits)
from evalprotocol.examples.acl_real import SPLIT_OF, score

OUTDIR = os.path.join("output", "evalprotocol_multi")

# --------------------------------------------------------------------------
# Range-based localisation algorithms (ACL UWB / BLE)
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
                elif mode == "wls":
                    w = 1.0 / max(r, 0.5) ** 2
                    total += w * e * e
                elif mode == "l1":
                    total += abs(e)
                elif mode == "cauchy":
                    total += math.log1p((e / 1.5) ** 2)
                else:
                    total += e * e
            return total

        x, y = min(cand, key=cost)
        step *= 0.55
    return x, y


def solve_ls(view, budget):
    points = view.inputs["points"]
    start = _centroid(points)
    return [_refine(a, r, start, 4.0, 4, "ls", budget) for a, r in points]


def solve_robust(view, budget):
    points = view.inputs["points"]
    start = _centroid(points)
    return [_refine(a, r, start, 4.0, 4, "robust", budget) for a, r in points]


def solve_rand(view, budget):
    points = view.inputs["points"]
    start = _centroid(points)
    return [_refine(a, r, start, 4.0, 4, "rand", budget) for a, r in points]


def solve_wls(view, budget):
    points = view.inputs["points"]
    start = _centroid(points)
    return [_refine(a, r, start, 4.0, 4, "wls", budget) for a, r in points]


def solve_l1(view, budget):
    points = view.inputs["points"]
    start = _centroid(points)
    return [_refine(a, r, start, 4.0, 4, "l1", budget) for a, r in points]


def solve_cauchy(view, budget):
    points = view.inputs["points"]
    start = _centroid(points)
    return [_refine(a, r, start, 4.0, 4, "cauchy", budget) for a, r in points]


def _trilat_linear(anchors, ranges, idx):
    x1, y1 = anchors[idx[0]]
    r1 = ranges[idx[0]]
    a11 = a12 = a22 = b1 = b2 = 0.0
    for j in idx[1:]:
        xi, yi = anchors[j]
        ri = ranges[j]
        a = 2.0 * (xi - x1)
        b = 2.0 * (yi - y1)
        c = r1 * r1 - ri * ri + xi * xi + yi * yi - x1 * x1 - y1 * y1
        a11 += a * a
        a12 += a * b
        a22 += b * b
        b1 += a * c
        b2 += b * c
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-9:
        return None
    return ((b1 * a22 - b2 * a12) / det, (a11 * b2 - a12 * b1) / det)


def solve_ransac(view, budget):
    points = view.inputs["points"]
    out = []
    for anchors, ranges in points:
        n = len(anchors)
        best = None
        best_case = None
        for _ in range(8):
            idx = random.sample(range(n), 3)
            budget.consume(1)
            p = _trilat_linear(anchors, ranges, idx)
            if p is None:
                continue
            inliers = sum(1 for (ax, ay), r in zip(anchors, ranges)
                          if abs(math.hypot(p[0] - ax, p[1] - ay) - r) < 0.75)
            if best_case is None or inliers > best_case:
                best_case = inliers
                best = p
        if best is None:
            best = _centroid(points)
        out.append(best)
    return out


def solve_centroid(view, budget):
    points = view.inputs["points"]
    return [_centroid([(a, r)]) for a, r in points]


# --------------------------------------------------------------------------
# Fingerprint localisation algorithms (UJI / UCI-402)
# --------------------------------------------------------------------------
def _fp_arrays(view):
    lib = view.inputs["library"]
    L = np.asarray([r for r, _ in lib], dtype=float)
    XY = np.asarray([xy for _, xy in lib], dtype=float)
    Q = np.asarray(view.inputs["queries"], dtype=float)
    return L, XY, Q


def _dist2(Q, L):
    return ((Q[:, None, :] - L[None, :, :]) ** 2).sum(axis=2)


def fp_nn1(view, budget):
    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    d2 = _dist2(Q, L)
    idx = d2.argmin(axis=1)
    return [tuple(XY[i]) for i in idx]


def fp_knn3(view, budget):
    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    k = min(3, len(XY))
    d2 = _dist2(Q, L)
    idx = np.argsort(d2, axis=1)[:, :k]
    return [tuple(p) for p in XY[idx].mean(axis=1)]


def fp_knn5(view, budget):
    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    k = min(5, len(XY))
    d2 = _dist2(Q, L)
    idx = np.argsort(d2, axis=1)[:, :k]
    return [tuple(p) for p in XY[idx].mean(axis=1)]


def fp_knn7(view, budget):
    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    k = min(7, len(XY))
    d2 = _dist2(Q, L)
    idx = np.argsort(d2, axis=1)[:, :k]
    return [tuple(p) for p in XY[idx].mean(axis=1)]


def fp_wknn(view, budget):
    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    k = min(5, len(XY))
    d2 = _dist2(Q, L)
    order = np.argsort(d2, axis=1)[:, :k]
    dd = np.sqrt(np.take_along_axis(d2, order, axis=1))
    w = 1.0 / (dd + 1e-3)
    w = w / w.sum(axis=1, keepdims=True)
    return [tuple(p) for p in (XY[order] * w[:, :, None]).sum(axis=1)]


def fp_gknn(view, budget):
    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    k = min(5, len(XY))
    d2 = _dist2(Q, L)
    order = np.argsort(d2, axis=1)[:, :k]
    dd = np.take_along_axis(d2, order, axis=1)
    sigma2 = 30.0 ** 2
    w = np.exp(-dd / (2.0 * sigma2))
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return [tuple(p) for p in (XY[order] * w[:, :, None]).sum(axis=1)]


def fp_ridge(view, budget):
    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    K = L @ L.T
    lam = 1e-3 * float(np.trace(K)) / max(1, len(K)) + 1e-9
    y0 = XY.mean(axis=0)
    alpha = np.linalg.solve(K + lam * np.eye(len(K)), XY - y0)
    pred = (Q @ L.T) @ alpha + y0
    return [tuple(p) for p in pred]


def fp_cos(view, budget):
    L, XY, Q = _fp_arrays(view)
    budget.consume(len(Q))
    Ln = L / (np.linalg.norm(L, axis=1, keepdims=True) + 1e-9)
    Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
    sim = Qn @ Ln.T
    idx = sim.argmax(axis=1)
    return [tuple(XY[i]) for i in idx]


RANGE_ALGOS = {
    "LS": solve_ls, "ROBUST": solve_robust, "RAND": solve_rand,
    "WLS": solve_wls, "L1": solve_l1, "CAUCHY": solve_cauchy,
    "RANSAC": solve_ransac, "CENTROID": solve_centroid,
}
FP_ALGOS = {
    "NN1": fp_nn1, "KNN3": fp_knn3, "KNN5": fp_knn5, "KNN7": fp_knn7,
    "WKNN": fp_wknn, "GKNN": fp_gknn, "RIDGE": fp_ridge, "COS": fp_cos,
}


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
def loose_row_analysis(test: Dict[str, Any], selected: str) -> Dict[str, Any]:
    """Pool all row errors and run an unpaired Welch t per baseline."""
    from scipy import stats

    out = {}
    for name, res in test.items():
        if name == selected:
            continue
        w = [e for trials in test[selected].by_seed.values()
             if trials for e in trials[0].get("row_errors", [])]
        b = [e for trials in res.by_seed.values()
             if trials for e in trials[0].get("row_errors", [])]
        if not w or not b:
            continue
        t, p = stats.ttest_ind(w, b, equal_var=False)
        mw, mb = sum(w) / len(w), sum(b) / len(b)
        out[name] = {
            "n_rows_winner": len(w), "n_rows_baseline": len(b),
            "mean_winner": mw, "mean_baseline": mb,
            "improvement_pct": (mb - mw) / mb * 100.0,
            "welch_t": float(t), "welch_p": float(p),
            "significant_0_05": bool(p < 0.05),
        }
    return out


def run_case(name: str, config: ProtocolConfig, factory, algorithms,
             extra: Dict[str, Any]) -> Dict[str, Any]:
    protocol = EvaluationProtocol(config, factory, score)
    study = protocol.study(algorithms)
    winner = study.selected
    comp = study.comparison
    agg = study.test[winner].aggregate("rmse")
    loose = loose_row_analysis(study.test, winner)

    case = {
        "dataset": name,
        "config": {"splits": {k: list(v) for k, v in config.splits.items()},
                   "restarts": config.restarts, "budget": config.budget,
                   "alpha": config.alpha, "metric": config.metric},
        "extra": extra,
        "selection": {
            "dev": {n: a.aggregate("rmse").mean for n, a in study.dev.items()},
            "validation": {n: a.aggregate("rmse").mean
                           for n, a in study.validation.items()},
            "selected": winner,
        },
        "test": {n: a.aggregate("rmse").as_row() for n, a in study.test.items()},
        "paired_inference": {
            n: {"improvement_pct": p.improvement_pct, "p_raw": p.p_raw,
                "p_holm": p.p_holm, "cliffs_delta": p.delta,
                "ci": [p.ci_low, p.ci_high], "significant": p.significant,
                "n_pairs": p.n}
            for n, p in comp.pairs.items()},
        "friedman": comp.friedman,
        "loose_row_level_analysis": loose,
        "counts": {
            "n_pairs": len(comp.pairs),
            "loose_significant": sum(1 for v in loose.values()
                                     if v["significant_0_05"]),
            "protocol_significant": sum(1 for p in comp.pairs.values()
                                        if p.significant),
        },
    }
    path = os.path.join(OUTDIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(case, fh, ensure_ascii=False, indent=2, default=str)
    print(f"[{name}] selected={winner} n_test={agg.n_instances} "
          f"loose_sig={case['counts']['loose_significant']}/"
          f"{case['counts']['n_pairs']} proto_sig="
          f"{case['counts']['protocol_significant']}/{case['counts']['n_pairs']}")
    return case



def case_specs(public: bool = False
               ) -> List[Tuple[str, ProtocolConfig, Any, Dict[str, Any], Dict[str, Any]]]:
    """Return ``(name, config, factory, algorithms, extra)`` for every data set.

    Shared by :func:`main` and by ``design_effect_study`` so that both scripts
    always evaluate exactly the same instances with the same protocol.  With
    ``public=True`` the algorithm dictionaries are replaced by the reference
    implementations in :mod:`evalprotocol.public_baselines` (scipy /
    scikit-learn), same protocol and same instances.
    """
    if public:
        from evalprotocol.public_baselines import (PUBLIC_FP_ALGOS,
                                                   PUBLIC_RANGE_ALGOS)
        range_algos, fp_algos = PUBLIC_RANGE_ALGOS, PUBLIC_FP_ALGOS
    else:
        range_algos, fp_algos = RANGE_ALGOS, FP_ALGOS

    specs: List[Tuple[str, ProtocolConfig, Any, Dict[str, Any], Dict[str, Any]]] = []

    data = load_acl()
    specs.append((
        "acl_uwb",
        ProtocolConfig(splits={"dev": [1, 6], "validation": [7, 6],
                              "test": [13, 7]},
                       restarts=2, budget=8000, budget_tolerance=1.05,
                       alpha=0.05, metric="rmse", isolate=True,
                       description="ACL UWB multi-dataset case"),
        acl_instance_factory(data, SPLIT_OF), range_algos,
        {"n_rows": data.n_rows, "n_trajectories": len(data.trajectory_ids())}))

    data = load_acl_ble()
    specs.append((
        "acl_ble",
        ProtocolConfig(splits={"dev": [1, 6], "validation": [7, 6],
                              "test": [13, 7]},
                       restarts=2, budget=40000, budget_tolerance=1.05,
                       alpha=0.05, metric="rmse", isolate=True,
                       description="ACL BLE multi-dataset case"),
        acl_instance_factory(data, SPLIT_OF), range_algos,
        {"n_rows": data.n_rows, "n_trajectories": len(data.trajectory_ids())}))

    data = load_uji()
    keys, split_of = uji_splits(data)
    n = len(keys)
    specs.append((
        "uji",
        ProtocolConfig(splits={"dev": [0, n // 3],
                               "validation": [n // 3, n // 3],
                               "test": [2 * (n // 3), n - 2 * (n // 3)]},
                       restarts=1, budget=10000, budget_tolerance=1.05,
                       alpha=0.05, metric="rmse", isolate=True,
                       description="UJIIndoorLoc fingerprint case"),
        uji_instance_factory(data, keys, split_of), fp_algos,
        {"n_rows": data.n_rows, "n_groups_used": n}))

    data = load_uci402()
    keys, split_of = uci402_splits(data)
    n = len(keys)
    specs.append((
        "uci402",
        ProtocolConfig(splits={"dev": [0, n // 3],
                               "validation": [n // 3, n // 3],
                               "test": [2 * (n // 3), n - 2 * (n // 3)]},
                       restarts=1, budget=5000, budget_tolerance=1.05,
                       alpha=0.05, metric="rmse", isolate=True,
                       description="UCI-402 fingerprint case"),
        uci402_instance_factory(data, keys, split_of), fp_algos,
        {"n_rows": data.n_rows, "n_groups_used": n}))
    return specs


def main(only: Sequence[str] = ()) -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    cases: List[Dict[str, Any]] = []
    for name, cfg, factory, algos, extra in case_specs():
        if only and name not in only:
            continue
        cases.append(run_case(name, cfg, factory, algos, extra))

    if cases:
        summary = {
            "n_datasets": len(cases),
            "rows": [{"dataset": c["dataset"],
                      "n_test": c["test"][c["selection"]["selected"]]["n"],
                      "selected": c["selection"]["selected"],
                      "n_pairs": c["counts"]["n_pairs"],
                      "loose_significant": c["counts"]["loose_significant"],
                      "protocol_significant": c["counts"]["protocol_significant"]}
                     for c in cases],
            "total_pairs": sum(c["counts"]["n_pairs"] for c in cases),
            "total_loose_significant": sum(c["counts"]["loose_significant"] for c in cases),
            "total_protocol_significant": sum(c["counts"]["protocol_significant"] for c in cases),
        }
        with open(os.path.join(OUTDIR, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
        print("summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    import sys

    main([a for a in sys.argv[1:] if not a.startswith("-")])
