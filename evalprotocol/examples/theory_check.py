"""Numerical verification of the analytic propositions in evalprotocol.theory.

Sections
--------
P5  exact power boundary: enumerate the null distribution and confirm
    p_min(n) = 2^(1-n), then build the n_min(alpha, m) table
P3  clustered restarts: measure Var(mean) against 1 + (R-1) rho and the
    empirical coverage of a naive 95% CI
P2  leakage amplification: compare the simulated false-certification rate of
    an unadjusted gate with the binomial lower bound
P4  budget asymmetry: measure the budget-response curve f(b) of the grid
    localiser and the apparent "improvement" of a 4x budget
P1  family-wise error: run the protocol against three exchangeable null
    baselines and compare with three unadjusted tests

Run:  python -m evalprotocol.examples.theory_check
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Dict, List

from evalprotocol import theory
from evalprotocol.examples.validation_study import (ALGO_SEED_OFFSET, _fitness,
                                                    _paired_gate, _restart_errors,
                                                    _loose_gate, alg_base,
                                                    alg_null_0, alg_null_1,
                                                    alg_null_2, alg_null_3,
                                                    make_instance)
from evalprotocol.inference import paired_diff_ci

OUTDIR = os.path.join("output", "evalprotocol_theory")
N_TEST = 16


# ---------------------------------------------------------------------------
def check_p5() -> Dict:
    rows = []
    for n in range(1, 13):
        null = theory.exact_wilcoxon_null(n)
        total = n * (n + 1) // 2
        mu = total / 2.0
        pmin = min(
            min(1.0, sum(p for idx, p in enumerate(null)
                         if abs(idx - mu) >= abs(w - mu) - 1e-12))
            for w in range(total + 1))
        rows.append({"n": n, "p_min_empirical": round(pmin, 10),
                     "p_min_formula": theory.p_min_two_sided(n),
                     "matches": abs(pmin - theory.p_min_two_sided(n)) < 1e-9})
    return {"p_min_by_n": rows,
            "min_pairs_table": theory.min_pairs_table(),
            "k_star_by_n": {str(n): theory.k_star(n, 0.05) for n in (7, 10, 16, 20)}}


# ---------------------------------------------------------------------------
def check_p3(n_rep: int = 4000) -> Dict:
    n, R = N_TEST, 2
    rows = []
    rng = random.Random(20261231)
    for rho in (0.0, 0.2, 0.5, 0.8):
        tau2 = rho
        sig2 = 1.0 - rho
        num = 0.0
        naive_var = 0.0
        covered = 0
        for _ in range(n_rep):
            mu = [rng.gauss(0, math.sqrt(tau2)) for _ in range(n)]
            e = [[mu[i] + rng.gauss(0, math.sqrt(sig2)) for _ in range(R)]
                 for i in range(n)]
            flat = [v for row in e for v in row]          # naive: nR independent
            mean = sum(flat) / len(flat)
            num += mean * mean
            var_flat = sum((v - mean) ** 2 for v in flat) / (len(flat) - 1)
            naive_var += var_flat / len(flat)
            half = 1.96 * math.sqrt(var_flat / len(flat))
            covered += int(abs(mean) <= half)
        emp_var = num / n_rep
        theory_var = tau2 / n + sig2 / (n * R)
        rows.append({
            "rho": rho, "R": R,
            "empirical_var_of_mean": emp_var,
            "theory_var_of_mean": theory_var,
            "mean_naive_var_of_mean": naive_var / n_rep,
            "variance_ratio_empirical": emp_var / (naive_var / n_rep),
            "variance_ratio_formula": theory.variance_inflation(R, rho),
            "naive_ci95_coverage": covered / n_rep,
            "effective_n": theory.effective_sample_size(n, R, rho),
        })
    return {"n": n, "restarts": R, "n_rep": n_rep, "rows": rows}


# ---------------------------------------------------------------------------
def _wilcoxon_upper_table(n: int) -> List[float]:
    """One-sided p for 'candidate better' indexed by W-: P(W- >= w)."""
    null = theory.exact_wilcoxon_null(n)
    total = len(null) - 1
    out = []
    for w in range(total + 1):
        out.append(min(1.0, sum(null[w:])))
    return out


def check_p2(n_rep: int = 4000) -> Dict:
    from scipy.stats import rankdata

    n = N_TEST
    rng = random.Random(20261232)
    ptab = _wilcoxon_upper_table(n)
    rows = []
    for lam in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        hits = 0
        for _ in range(n_rep):
            diffs = []
            for _i in range(n):
                if rng.random() < lam:
                    diffs.append(-3.0)                  # leaked: error 0 vs base
                else:
                    diffs.append(rng.gauss(0, 1.0))     # exchangeable
            ranks = rankdata([abs(d) for d in diffs])
            w = int(sum(r for r, d in zip(ranks, diffs) if d < 0))
            hits += int(ptab[w] < 0.05)
        rows.append({"lambda": lam, "simulated_rate": hits / n_rep,
                     "binomial_lower_bound": theory.leakage_rejection_prob(n, lam, 0.05),
                     "k_star": theory.k_star(n, 0.05)})
    return {"n": n, "n_rep": n_rep, "rows": rows}


# ---------------------------------------------------------------------------
def _grid_ls(inp: Dict, truth, rounds: int) -> float:
    """Grid localiser identical to the study's baseline, with a fixed number
    of refinement rounds; returns its absolute localisation error."""
    x = sum(a[0] for a in inp["anchors"]) / len(inp["anchors"])
    y = sum(a[1] for a in inp["anchors"]) / len(inp["anchors"])
    step = inp["area"] / 4.0
    for _ in range(rounds):
        cand = [(x + dx * step, y + dy * step)
                for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        x, y = min(cand, key=lambda p: _fitness(p[0], p[1], inp))
        step /= 2.0
    tx, ty = truth[0]
    return math.hypot(x - tx, y - ty)


def _random_search(inp: Dict, truth, nfe: int, rng: random.Random) -> float:
    """Pure random search: the error a budget of ``nfe`` samples buys."""
    best, best_val = None, float("inf")
    for _ in range(nfe):
        p = (rng.random() * inp["area"], rng.random() * inp["area"])
        v = _fitness(p[0], p[1], inp)
        if v < best_val:
            best, best_val = p, v
    tx, ty = truth[0]
    return math.hypot(best[0] - tx, best[1] - ty)


def check_p4() -> Dict:
    rounds_list = [1, 2, 3, 4, 6, 8, 12, 16]
    nfe_list = [18, 36, 72, 144, 288]
    insts = [make_instance(100000 + s, "test") for s in range(201, 217)]
    curve = {}
    for r in rounds_list:
        errs = [_grid_ls(inst.inputs, inst.truth, r) for inst in insts]
        curve[str(r)] = {"nfe": 9 * r, "mean_error": sum(errs) / len(errs)}
    rng = random.Random(7)
    rand_curve = {}
    for k in nfe_list:
        errs = [_random_search(inst.inputs, inst.truth, k, rng) for inst in insts]
        rand_curve[str(k)] = {"nfe": k, "mean_error": sum(errs) / len(errs)}
    base = curve["8"]["mean_error"]
    quad = curve["16"]["mean_error"]
    rb, rq = rand_curve["72"]["mean_error"], rand_curve["288"]["mean_error"]
    return {"curve": curve,
            "random_search": rand_curve,
            "budget_term_4x": base - quad,
            "budget_term_4x_relative": (base - quad) / base,
            "budget_term_4x_random_search": rb - rq,
            "budget_term_4x_random_search_relative": (rb - rq) / rb,
            "note": "apparent gain from a 4x budget alone, same algorithm"}


# ---------------------------------------------------------------------------
def check_p1(n_rep: int = 400) -> Dict:
    """FWER: one candidate vs three exchangeable baselines.

    Under the protocol the three p-values are Holm-adjusted and the CI gate
    is applied; under the loose workflow each of the three comparisons is
    tested at 0.05 without adjustment.
    """
    from evalprotocol.inference import holm_adjust, wilcoxon_signed_rank

    proto_fp = loose_fp = 0
    marg_hits = [0, 0, 0]
    for rep in range(1, n_rep + 1):
        insts = [make_instance(rep * 100000 + s, "test") for s in range(201, 217)]
        cand = {i.seed: _restart_errors(i, alg_null_0, ALGO_SEED_OFFSET, 90)
                for i in insts}
        bases = [{i.seed: _restart_errors(i, fn, ALGO_SEED_OFFSET, 90)
                  for i in insts}
                 for fn in (alg_null_1, alg_null_2, alg_null_3)]
        raw_p, ci_ok = [], []
        loose_any = False
        for j, b in enumerate(bases):
            g = _loose_gate(cand, b)
            loose_any = loose_any or g["admitted"]
            marg_hits[j] += int(g["admitted"])
            keys = sorted(set(cand) & set(b))
            x = [sum(cand[s]) / len(cand[s]) for s in keys]
            y = [sum(b[s]) / len(b[s]) for s in keys]
            _, p = wilcoxon_signed_rank(x, y)
            _, lo, hi = paired_diff_ci(x, y)
            raw_p.append(p)
            ci_ok.append(hi < 0)
        adj = holm_adjust(raw_p)
        proto_any = any((p < 0.05) and c for p, c in zip(adj, ci_ok))
        proto_fp += int(proto_any)
        loose_fp += int(loose_any)
    return {"n_rep": n_rep, "m_baselines": 3, "n_test": N_TEST,
            "protocol_fwer": proto_fp / n_rep,
            "loose_fwer": loose_fp / n_rep,
            "loose_marginal_rates": [h / n_rep for h in marg_hits],
            "nominal_alpha": 0.05}


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    out = {
        "P5_power_boundary": check_p5(),
        "P3_clustered_restarts": check_p3(),
        "P2_leakage": check_p2(),
        "P4_budget": check_p4(),
        "P1_fwer": check_p1(),
    }
    with open(os.path.join(OUTDIR, "theory_check.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print("== P5 ==")
    for row in out["P5_power_boundary"]["min_pairs_table"]:
        print(f"  alpha={row['alpha']} m={row['m']} -> n_min={row['min_pairs']}"
              f" p_min={row['p_min']:.5f}")
    print("== P3 ==")
    for r in out["P3_clustered_restarts"]["rows"]:
        print(f"  rho={r['rho']}: var ratio {r['variance_ratio_empirical']:.3f}"
              f" (formula {r['variance_ratio_formula']:.3f}),"
              f" naive CI coverage {r['naive_ci95_coverage']:.3f}")
    print("== P2 ==")
    for r in out["P2_leakage"]["rows"]:
        print(f"  lambda={r['lambda']}: simulated {r['simulated_rate']:.3f}"
              f" bound {r['binomial_lower_bound']:.3f}")
    print("== P4 ==")
    for k, v in out["P4_budget"]["curve"].items():
        print(f"  rounds={k} nfe={v['nfe']} mean_error={v['mean_error']:.3f}")
    print(f"  budget term (4x, grid LS): {out['P4_budget']['budget_term_4x']:.3f} m"
          f" ({out['P4_budget']['budget_term_4x_relative']:.1%})")
    for k, v in out["P4_budget"]["random_search"].items():
        print(f"  random search nfe={k} mean_error={v['mean_error']:.3f}")
    print(f"  budget term (4x, random search):"
          f" {out['P4_budget']['budget_term_4x_random_search']:.3f} m"
          f" ({out['P4_budget']['budget_term_4x_random_search_relative']:.1%})")
    print("== P1 ==")
    print("  protocol FWER", out["P1_fwer"]["protocol_fwer"],
          "loose FWER", out["P1_fwer"]["loose_fwer"],
          "loose marginals", [round(x, 3) for x in out["P1_fwer"]["loose_marginal_rates"]])
    print(f"artifacts: {OUTDIR}/theory_check.json")


if __name__ == "__main__":
    main()
