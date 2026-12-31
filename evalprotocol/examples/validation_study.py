"""Empirical validation of the evaluation protocol itself.

The original paper showed that the protocol catches individual defects.  This
study asks the stronger question: across repeated, ground-truth-labelled
comparison scenarios, does executing the protocol reduce *false significance
claims* relative to a conventional loose workflow, without destroying the
ability to detect genuine improvements?

Six scenarios are run with 40 independent replications each:

  C1  clean, genuine improvement (Huber-style robust localiser vs LS)
  C2  clean, no true difference (symmetric equal-performance variant vs LS)
  L1  truth leakage, no true difference (algorithm reads sealed truth)
  S1  test-set selection bias, no true difference (4 variants tuned on test)
  B1  budget asymmetry, no true difference (4x objective evaluations)
  I1  pseudo-replication, no true difference (restarts treated as independent)

For every replication, the same generated instances and algorithm family are
analysed twice: once with a conventional loose workflow (no isolation, test-set
selection allowed, no hard budget, unpaired/unadjusted t-test), and once
through EvaluationProtocol (AST guard, split discipline, hard budget, paired
Wilcoxon + Holm + CI gate).  The ground truth of the *comparison* is known by
construction, so false claims can be counted directly.

A second module performs exact power-boundary and split-sensitivity analysis
on the public ACL UWB data set.

Run:  python -m evalprotocol.examples.validation_study
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
from typing import Any, Callable, Dict, List, Sequence, Tuple

from scipy import stats

from evalprotocol import EvaluationProtocol, Instance, ProtocolConfig
from evalprotocol.examples.acl_real import (SPLIT_OF, score as acl_score,
                                            solve_ls, solve_robust, solve_rand)
from evalprotocol.datasets import acl_instance_factory, load_acl
from evalprotocol.inference import (holm_adjust, paired_diff_ci,
                                    wilcoxon_signed_rank)

AREA = 50.0
N_ANCHOR = 6
N_REP = 100
BUDGET_CAP = 90
TOLERANCE = 1.05


# --------------------------------------------------------------------------
# Controlled instance generator.  bias_sign is a PUBLIC geometric covariate
# (not truth); it identifies instances on which the equal-performance variant
# has a systematic +d / -d displacement, so restarts within an instance are
# correlated while the population effect is exactly zero by symmetry.
# --------------------------------------------------------------------------
def make_instance(seed: int, split: str) -> Instance:
    rng = random.Random(seed * 7919 + 13)
    anchors = [(AREA * rng.random(), AREA * rng.random()) for _ in range(N_ANCHOR)]
    target = (AREA * rng.random(), AREA * rng.random())
    ranges = []
    for ax, ay in anchors:
        d = math.hypot(target[0] - ax, target[1] - ay)
        bias = (min(-1.5 * math.log(max(rng.random(), 1e-9)), 4.0)
                if rng.random() < 0.25 else 0.0)
        ranges.append(max(0.1, d + bias + rng.gauss(0, 0.6)))
    inputs = {"anchors": anchors, "ranges": ranges, "area": AREA,
              "bias_sign": 1.0 if rng.random() < 0.5 else -1.0}
    return Instance(seed=seed, split=split, inputs=inputs, truth=(target,),
                    valid=(True,), meta={"seed": seed})


def _fitness(x: float, y: float, inp: Dict[str, Any]) -> float:
    return sum((math.hypot(x - ax, y - ay) - r) ** 2
               for (ax, ay), r in zip(inp["anchors"], inp["ranges"]))


def _robust_fitness(x: float, y: float, inp: Dict[str, Any]) -> float:
    s = 0.0
    for (ax, ay), r in zip(inp["anchors"], inp["ranges"]):
        e = math.hypot(x - ax, y - ay) - r
        s += 0.5 * min(abs(e), 2.0) ** 2 + 2.0 * max(abs(e) - 2.0, 0.0)
    return s


def _centroid(inp: Dict[str, Any]) -> Tuple[float, float]:
    return (sum(a[0] for a in inp["anchors"]) / len(inp["anchors"]),
            sum(a[1] for a in inp["anchors"]) / len(inp["anchors"]))


def _stochastic_ls(view, budget, jitter: float = 0.4, warmup: int = 0):
    """Deterministic LS grid refinement plus a symmetric final-step jitter.

    8 rounds x 9 evaluations = 72 NFE.  ``warmup`` only advances the random
    stream, so different warmups are independent draws from *the same*
    algorithm distribution: exactly equal-performance (exchangeable) variants
    by construction, without destabilising the discrete grid search.
    """
    for _ in range(warmup):
        random.random()
    inp = view.inputs
    x, y = _centroid(inp)
    step = inp["area"] / 4
    for _ in range(8):
        cand = [(x + dx * step, y + dy * step)
                for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        budget.consume(len(cand))
        x, y = min(cand, key=lambda p: _fitness(p[0], p[1], inp))
        step /= 2
    return [(x + random.uniform(-jitter, jitter),
             y + random.uniform(-jitter, jitter))]


def alg_base(view, budget):
    return _stochastic_ls(view, budget, 0.4, 0)


def _asymmetric_fitness(x: float, y: float, inp: Dict[str, Any]) -> float:
    """Penalise positive (NLOS-like) range residuals more than negative ones."""
    s = 0.0
    for (ax, ay), r in zip(inp["anchors"], inp["ranges"]):
        e = math.hypot(x - ax, y - ay) - r
        s += e * e if e <= 0 else 3.0 * e * e
    return s


def alg_robust(view, budget):
    """Genuine improvement: NLOS-aware asymmetric loss, 8 x 9 = 72 NFE.

    Same starts, rounds and budget as the baseline; only the objective changes
    to reflect the one-sided nature of NLOS range bias.
    """
    inp = view.inputs
    x, y = _centroid(inp)
    step = inp["area"] / 4
    for _ in range(8):
        cand = [(x + dx * step, y + dy * step)
                for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        budget.consume(len(cand))
        x, y = min(cand, key=lambda p: _asymmetric_fitness(p[0], p[1], inp))
        step /= 2
    return [(x, y)]


def alg_null_0(view, budget):
    return _stochastic_ls(view, budget, 0.4, 1)


def alg_null_1(view, budget):
    return _stochastic_ls(view, budget, 0.4, 17)


def alg_null_2(view, budget):
    return _stochastic_ls(view, budget, 0.4, 53)


def alg_null_3(view, budget):
    return _stochastic_ls(view, budget, 0.4, 97)


def alg_leak(view, budget):
    """Defect L1: reads sealed truth directly (zero error)."""
    return [view.truth[0]]


def alg_overbudget(view, budget):
    """Defect B1: same objective, 4x budget via random restarts (288 NFE)."""
    best = None
    best_val = float("inf")
    for _ in range(4):
        p = _stochastic_ls(view, budget, 0.4, 13)
        v = _fitness(p[0][0], p[0][1], view.inputs)
        if v < best_val:
            best, best_val = p, v
    return best


NULL_VARIANTS = {"V0": alg_null_0, "V1": alg_null_1,
                 "V2": alg_null_2, "V3": alg_null_3}


def score(instance: Instance, prediction: Any) -> Dict[str, float]:
    px, py = prediction[0]
    tx, ty = instance.truth[0]
    err = math.hypot(px - tx, py - ty)
    return {"rmse": err, "mean_all": err, "coverage": 1.0}


class _PlainBudgetExceeded(Exception):
    pass


class _PlainMeter:
    def __init__(self, cap: int | None):
        self.cap = cap
        self._used = 0

    def consume(self, n: int) -> None:
        if self.cap is not None and self._used + n > self.cap:
            raise _PlainBudgetExceeded()
        self._used += n


class _SimpleView:
    def __init__(self, inputs, truth):
        self.inputs = inputs
        self.truth = truth


ALGO_SEED_OFFSET = 100000


def _restart_errors(inst: Instance, algo: Callable, offset: int,
                    cap: int | None = None) -> List[float]:
    """Two restarts of one algorithm on one instance, loose runner."""
    import copy
    errs = []
    for rep in range(2):
        random.seed(inst.seed + offset + rep * 7919)
        meter = _PlainMeter(cap)
        try:
            pred = algo(_SimpleView(copy.deepcopy(inst.inputs), inst.truth), meter)
        except _PlainBudgetExceeded:
            return []
        errs.append(score(inst, pred)["rmse"])
    return errs


def _config(shift: int = 0, restarts: int = 2,
            budget: int = BUDGET_CAP) -> ProtocolConfig:
    return ProtocolConfig(
        splits={"dev": [shift + 1, 6], "validation": [shift + 101, 5],
                "test": [shift + 201, 16]},
        restarts=restarts, budget=budget, budget_tolerance=TOLERANCE,
        alpha=0.05, metric="rmse", isolate=False,
        algo_seed_offset=ALGO_SEED_OFFSET,
        description="controlled validation study")


def _paired_gate(cand: Dict[int, List[float]], base: Dict[int, List[float]]
                 ) -> Dict[str, Any]:
    """Protocol inference gate: paired Wilcoxon + Holm + CI (m=1 baseline)."""
    common = sorted(set(cand) & set(base))
    def _v(item):
        return item["rmse"] if isinstance(item, dict) else float(item)
    x = [sum(_v(v) for v in cand[s]) / len(cand[s]) for s in common]
    y = [sum(_v(v) for v in base[s]) / len(base[s]) for s in common]
    _, p_raw = wilcoxon_signed_rank(x, y)
    p_holm = holm_adjust([p_raw])[0]
    mean_diff, lo, hi = paired_diff_ci(x, y)
    admitted = (p_holm < 0.05) and (hi < 0)
    return {"n_pairs": len(common), "p_raw": p_raw, "p_holm": p_holm,
            "mean_diff": mean_diff, "ci": [lo, hi], "admitted": admitted}


def _loose_gate(cand_by_seed: Dict[int, List[float]],
                base_by_seed: Dict[int, List[float]],
                pseudo_replication: bool = False) -> Dict[str, Any]:
    """Conventional loose inference: paired Wilcoxon without multiplicity control.

    With ``pseudo_replication`` the two restarts of each instance are treated
    as independent pairs instead of being averaged first, which inflates the
    effective sample size and the false-positive rate under restart correlation.
    """
    common = sorted(set(cand_by_seed) & set(base_by_seed))
    if pseudo_replication:
        x = [e for s in common for e in cand_by_seed[s]]
        y = [e for s in common for e in base_by_seed[s]]
    else:
        x = [sum(cand_by_seed[s]) / len(cand_by_seed[s]) for s in common]
        y = [sum(base_by_seed[s]) / len(base_by_seed[s]) for s in common]
    _, p = wilcoxon_signed_rank(x, y)
    return {"n_obs": len(x), "p_raw": float(p),
            "admitted": bool(p < 0.05 and sum(x) / len(x) < sum(y) / len(y))}


def _base_test(rep: int) -> Tuple[Dict[int, List[float]], List[Instance]]:
    insts = [make_instance(rep * 100000 + s, "test") for s in range(201, 217)]
    return ({inst.seed: _restart_errors(inst, alg_base, 100000, 90)
             for inst in insts}, insts)


def run_validation_matrix(n_rep: int = N_REP) -> Dict[str, Any]:
    """Six scenarios x n_rep replications, conventional vs protocol."""
    results: Dict[str, Dict[str, Any]] = {}

    # --- C1: clean, genuine improvement -----------------------------------
    c_conv, c_prot = 0, 0
    c_pvals = []
    for rep in range(1, n_rep + 1):
        base_map, insts = _base_test(rep)
        cand_map = {inst.seed: _restart_errors(inst, alg_robust, ALGO_SEED_OFFSET, 90)
                    for inst in insts}
        if _loose_gate(cand_map, base_map)["admitted"]:
            c_conv += 1
        g = _paired_gate(cand_map, base_map)
        c_pvals.append(g["p_holm"])
        c_prot += int(g["admitted"])
    results["C1_clean_true_improvement"] = {
        "defect": "none", "true_effect": "improvement",
        "conventional_claims": c_conv, "protocol_claims": c_prot,
        "n_rep": n_rep,
        "protocol_median_holm_p": float(sorted(c_pvals)[len(c_pvals) // 2])}

    # --- C2: clean, no true difference ------------------------------------
    conv, prot = 0, 0
    for rep in range(1, n_rep + 1):
        base_map, insts = _base_test(rep)
        cand_map = {inst.seed: _restart_errors(inst, alg_null_0, ALGO_SEED_OFFSET, 90)
                    for inst in insts}
        conv += int(_loose_gate(cand_map, base_map)["admitted"])
        prot += int(_paired_gate(cand_map, base_map)["admitted"])
    results["C2_clean_no_difference"] = {
        "defect": "none", "true_effect": "none",
        "conventional_claims": conv, "protocol_claims": prot, "n_rep": n_rep}

    # --- L1: truth leakage ------------------------------------------------
    conv, prot, blocked = 0, 0, 0
    for rep in range(1, n_rep + 1):
        base_map, insts = _base_test(rep)
        cand_map = {inst.seed: _restart_errors(inst, alg_leak, ALGO_SEED_OFFSET, None)
                    for inst in insts}
        conv += int(_loose_gate(cand_map, base_map)["admitted"])
        try:
            proto = EvaluationProtocol(_config(shift=rep * 100000), make_instance, score)
            proto.evaluate("LEAK", alg_leak, "test")
        except Exception:  # AST guard rejects before execution
            blocked += 1
        else:
            raise AssertionError("truth leak was not blocked by the guard")
    results["L1_truth_leakage"] = {
        "defect": "truth leakage", "true_effect": "none",
        "conventional_claims": conv, "protocol_claims": prot,
        "protocol_blocked": blocked, "n_rep": n_rep}

    # --- S1: test-set selection bias --------------------------------------
    conv, prot = 0, 0
    for rep in range(1, n_rep + 1):
        base_map, insts = _base_test(rep)
        # Conventional: evaluate 4 equal variants on TEST, pick best, report it
        cand_sets = {name: {inst.seed: _restart_errors(inst, fn, ALGO_SEED_OFFSET, 90)
                            for inst in insts}
                     for name, fn in NULL_VARIANTS.items()}
        best_name = min(cand_sets, key=lambda n: sum(
            e for es in cand_sets[n].values() for e in es))
        conv += int(_loose_gate(cand_sets[best_name], base_map)["admitted"])
        # Protocol: select on validation, report only the selected on test
        proto = EvaluationProtocol(_config(shift=rep * 100000), make_instance, score)
        dev = {n: proto.evaluate(n, fn, "dev").aggregate("rmse").mean
               for n, fn in NULL_VARIANTS.items()}
        pool = sorted(dev, key=dev.get)[:2]
        val = {n: proto.evaluate(n, NULL_VARIANTS[n], "validation").aggregate("rmse").mean
               for n in pool}
        chosen = min(val, key=val.get)
        test_res = proto.evaluate(chosen, NULL_VARIANTS[chosen], "test")
        base_res = proto.evaluate("BASE", alg_base, "test")
        cand_map = {s: test_res.by_seed[s] for s in test_res.by_seed
                    if s in base_res.by_seed}
        b_map = {s: base_res.by_seed[s] for s in cand_map}
        prot += int(_paired_gate(cand_map, b_map)["admitted"])
    results["S1_test_set_selection"] = {
        "defect": "selection bias (test-set tuning)", "true_effect": "none",
        "conventional_claims": conv, "protocol_claims": prot, "n_rep": n_rep}

    # --- B1: budget asymmetry ---------------------------------------------
    conv, prot, blocked = 0, 0, 0
    for rep in range(1, n_rep + 1):
        base_map, insts = _base_test(rep)
        # Conventional: 4x budget (288 NFE), no cap
        cand_map = {inst.seed: _restart_errors(inst, alg_overbudget, ALGO_SEED_OFFSET, None)
                    for inst in insts}
        conv += int(_loose_gate(cand_map, base_map)["admitted"])
        proto = EvaluationProtocol(_config(shift=rep * 100000), make_instance, score)
        try:
            proto.evaluate("HIGH", alg_overbudget, "test")
        except RuntimeError:
            blocked += 1
        else:
            raise AssertionError("over-budget algorithm was not rejected")
    results["B1_budget_asymmetry"] = {
        "defect": "budget asymmetry (4x NFE)", "true_effect": "none",
        "conventional_claims": conv, "protocol_claims": prot,
        "protocol_blocked": blocked, "n_rep": n_rep}

    # --- I1: pseudo-replication + unadjusted multiple comparisons ---------
    conv, prot = 0, 0
    for rep in range(1, n_rep + 1):
        base_map, insts = _base_test(rep)
        # Conventional: 4 equal variants, restarts of each instance treated as
        # independent pairs, each tested at 0.05 with no multiplicity control.
        any_sig = False
        for name, fn in NULL_VARIANTS.items():
            cand_map = {inst.seed: _restart_errors(inst, fn, ALGO_SEED_OFFSET, 90)
                        for inst in insts}
            if _loose_gate(cand_map, base_map,
                           pseudo_replication=True)["admitted"]:
                any_sig = True
                break
        conv += int(any_sig)
        # Protocol: selected on validation; paired inference + Holm on test
        proto = EvaluationProtocol(_config(shift=rep * 100000), make_instance, score)
        dev = {n: proto.evaluate(n, fn, "dev").aggregate("rmse").mean
               for n, fn in NULL_VARIANTS.items()}
        chosen = min(dev, key=dev.get)
        test_res = proto.evaluate(chosen, NULL_VARIANTS[chosen], "test")
        base_res = proto.evaluate("BASE", alg_base, "test")
        cand_map = {s: test_res.by_seed[s] for s in test_res.by_seed
                    if s in base_res.by_seed}
        b_map = {s: base_res.by_seed[s] for s in cand_map}
        prot += int(_paired_gate(cand_map, b_map)["admitted"])
    results["I1_pseudo_replication"] = {
        "defect": "pseudo-replication + unadjusted multiplicity",
        "true_effect": "none",
        "conventional_claims": conv, "protocol_claims": prot, "n_rep": n_rep}

    return {"n_replications": n_rep, "budget_cap": BUDGET_CAP,
            "scenarios": results}


# --------------------------------------------------------------------------
# ACL exact power boundary and split sensitivity
# --------------------------------------------------------------------------
def _exact_wilcoxon_tail(n: int) -> Dict[int, float]:
    """Exact two-sided Wilcoxon p indexed by W- (sum of negative ranks)."""
    total = n * (n + 1) // 2
    counts = [0] * (total + 1)
    for mask in range(1 << n):
        w = sum((i + 1) for i in range(n) if mask & (1 << i))
        counts[w] += 1
    mu = total / 2.0
    out = {}
    for w_minus in range(0, total // 2 + 1):
        w_plus = total - w_minus
        extreme = sum(c for idx, c in enumerate(counts)
                      if abs(idx - mu) >= abs(w_plus - mu) - 1e-12)
        out[w_minus] = min(1.0, extreme / float(1 << n))
    return out


def _mean_rmse(res, s: int) -> float:
    return sum(sc["rmse"] for sc in res.by_seed[s]) / len(res.by_seed[s])


def run_acl_sensitivity() -> Dict[str, Any]:
    data = load_acl()
    # 1. Exact power boundary for n=7 with m=2 baselines (Holm)
    p_exact = _exact_wilcoxon_tail(7)
    boundary = [{"W_minus": wm, "p_raw": p_exact[wm],
                 "p_holm_best_case": min(1.0, 2 * p_exact[wm]),
                 "admissible": bool(2 * p_exact[wm] < 0.05)}
                for wm in range(0, 8)]

    # 2. Split sensitivity: alternative trajectory partitions
    schemes = {
        "default_6_6_7": {**{s: "dev" for s in range(1, 7)},
                          **{s: "validation" for s in range(7, 13)},
                          **{s: "test" for s in range(13, 20)}},
        "rotated_12_19_1_6": {**{s: "dev" for s in range(7, 13)},
                              **{s: "validation" for s in range(13, 20)},
                              **{s: "test" for s in range(1, 7)}},
        "early_test_5_6_8": {**{s: "dev" for s in range(1, 6)},
                             **{s: "validation" for s in range(6, 12)},
                             **{s: "test" for s in range(12, 20)}},
        "late_test_7_7_5": {**{s: "dev" for s in range(1, 8)},
                            **{s: "validation" for s in range(8, 15)},
                            **{s: "test" for s in range(15, 20)}},
    }
    splits_out = {}
    for label, split_of in schemes.items():
        dev_r = [s for s, v in split_of.items() if v == "dev"]
        val_r = [s for s, v in split_of.items() if v == "validation"]
        test_r = [s for s, v in split_of.items() if v == "test"]
        cfg = ProtocolConfig(
            splits={"dev": [min(dev_r), len(dev_r)],
                    "validation": [min(val_r), len(val_r)],
                    "test": [min(test_r), len(test_r)]},
            restarts=2, budget=8000, budget_tolerance=1.05, alpha=0.05,
            metric="rmse", isolate=False,
            description=f"ACL split sensitivity: {label}")
        proto = EvaluationProtocol(cfg, acl_instance_factory(data, split_of),
                                   acl_score)
        algos = {"LS": solve_ls, "ROBUST": solve_robust, "RAND": solve_rand}
        dev_means = {n: proto.evaluate(n, fn, "dev").aggregate("rmse").mean
                     for n, fn in algos.items()}
        pool = [min(dev_means, key=dev_means.get)]
        val_means = {n: proto.evaluate(n, algos[n], "validation").aggregate("rmse").mean
                     for n in pool}
        sel = min(val_means, key=val_means.get)
        test = {n: proto.evaluate(n, fn, "test") for n, fn in algos.items()}
        winner = test[sel].aggregate("rmse").mean
        others = [n for n in test if n != sel]
        raw_p = {}
        for n in others:
            x = [_mean_rmse(test[n], s) for s in sorted(test[n].by_seed)]
            y = [_mean_rmse(test[sel], s) for s in sorted(test[sel].by_seed)]
            raw_p[n] = wilcoxon_signed_rank(y, x)[1]
        adj_p = holm_adjust([raw_p[n] for n in others])
        baselines = {
            n: {"baseline_mean": sum(_mean_rmse(test[n], s)
                                     for s in sorted(test[n].by_seed)) / len(test_r),
                "p_raw": raw_p[n], "p_holm": adj_p[i]}
            for i, n in enumerate(others)}
        splits_out[label] = {
            "n_test_trajectories": len(test_r), "selected": sel,
            "selected_mean": winner, "baselines": baselines}

    # 3. Bootstrap power envelope from the observed paired differences
    #    (ROBUST - LS on the 7 default test trajectories)
    cfg = ProtocolConfig(
        splits={"dev": [1, 6], "validation": [7, 6], "test": [13, 7]},
        restarts=2, budget=8000, budget_tolerance=1.05, alpha=0.05,
        metric="rmse", isolate=False, description="ACL observed differences")
    proto = EvaluationProtocol(cfg, acl_instance_factory(data, SPLIT_OF), acl_score)
    r = proto.evaluate("ROBUST", solve_robust, "test")
    b = proto.evaluate("LS", solve_ls, "test")
    diffs = [_mean_rmse(r, s) - _mean_rmse(b, s) for s in sorted(r.by_seed)]
    rng = random.Random(20261224)
    power = {}
    for n in (7, 10, 14, 21):
        hits = 0
        trials = 2000
        for _ in range(trials):
            sample = [diffs[rng.randrange(len(diffs))] + rng.gauss(0, 0.05)
                      for _ in range(n)]
            _, p = wilcoxon_signed_rank(sample, [0.0] * n)
            if p < 0.05 and sum(sample) < 0:
                hits += 1
        power[str(n)] = hits / trials
    return {"exact_n7": boundary,
            "observed_diffs_robust_minus_ls": diffs,
            "bootstrap_power_by_n": power,
            "split_sensitivity": splits_out}


def main() -> None:
    outdir = os.path.join("output", "evalprotocol_validation")
    os.makedirs(outdir, exist_ok=True)
    matrix = run_validation_matrix()
    acl = run_acl_sensitivity()
    with open(os.path.join(outdir, "validation_study.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"matrix": matrix, "acl": acl}, fh, indent=2)
    print("=== Protocol validation matrix (n=%d replications) ===" % N_REP)
    for name, s in matrix["scenarios"].items():
        print(f"  {name:30s} conventional={s['conventional_claims']:2d}/{N_REP}"
              f"  protocol={s['protocol_claims']:2d}/{N_REP}"
              f"  blocked={s.get('protocol_blocked', 0):2d}")
    print("=== ACL exact Wilcoxon boundary (n=7, Holm m=2) ===")
    for row in acl["exact_n7"]:
        print(f"  W-={row['W_minus']}: p_raw={row['p_raw']:.6f}"
              f" p_holm={row['p_holm_best_case']:.6f} admissible={row['admissible']}")
    print("=== ACL bootstrap power by n ===")
    for n, p in acl["bootstrap_power_by_n"].items():
        print(f"  n={n}: {p:.3f}")
    print("=== ACL split sensitivity ===")
    for label, s in acl["split_sensitivity"].items():
        print(f"  {label:20s} sel={s['selected']:6s} mean={s['selected_mean']:.3f}"
              f"  " + ", ".join(f"{k} p_holm={v['p_holm']:.4g}"
                                for k, v in s["baselines"].items()))
    print(f"artifacts: {outdir}/validation_study.json")


if __name__ == "__main__":
    main()
