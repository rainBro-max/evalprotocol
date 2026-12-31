"""Numerical verification of propositions P6-P8 (design effects and the design equation).

Sections
--------
P6  row-level test level: simulate the random-effects model and compare the
    empirical rejection rate of the row-level t-test with
    ``row_level_rejection_prob(DEFF)``; the unit-level test should stay at alpha
P7  iid bootstrap coverage: simulate the two bootstrap schemes on the same
    model and compare with ``iid_bootstrap_coverage(DEFF)``; then compare the
    closed form with the 52 benchmark cells already computed by
    ``design_effect_study``
P8  ceiling and rows frontier: verify monotonicity, the limit G/rho, the
    closed-form row count and its minimum at G = T
C   leaderboard floor corollary: pairwise_floor(k) == min_pairs(alpha, k(k-1)/2)

Run:  python -m evalprotocol.examples.propositions_check
"""
from __future__ import annotations

import json
import math
import os
from statistics import NormalDist
from typing import Dict, List

import numpy as np
from scipy.stats import t as _t_dist

from evalprotocol import design
from evalprotocol import theory
from evalprotocol.ranking import pairwise_floor

OUTDIR = os.path.join("output", "evalprotocol_design")
OUTFILE = os.path.join(OUTDIR, "propositions.json")

TRACKS = (os.path.join("output", "evalprotocol_design", "design_effect.json"),
          os.path.join("output", "evalprotocol_design_public", "design_effect.json"))


# ---------------------------------------------------------------------------
# P6: row-level test level
# ---------------------------------------------------------------------------
def check_p6(reps: int = 4000, seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    G, r = 7, 40
    N = G * r
    zc = NormalDist().inv_cdf(0.975)
    rows = []
    for rho in (0.0, 0.1, 0.3, 0.5, 0.8):
        mu = rng.normal(0.0, math.sqrt(rho), size=(reps, G))
        eps = rng.normal(0.0, math.sqrt(1.0 - rho), size=(reps, G, r))
        e = mu[:, :, None] + eps                       # reps x G x r, true mean 0
        # row-level one-sample t-test on all N rows
        flat = e.reshape(reps, N)
        m = flat.mean(axis=1)
        s = flat.std(axis=1, ddof=1)
        t_row = m / (s / math.sqrt(N))
        rej_row = float(np.mean(np.abs(t_row) > zc))
        # unit-level test on the G unit means
        um = e.mean(axis=2)
        um_mean = um.mean(axis=1)
        um_sd = um.std(axis=1, ddof=1)
        t_unit = um_mean / (um_sd / math.sqrt(G))
        tc = float(_t_dist.ppf(0.975, G - 1))
        rej_unit = float(np.mean(np.abs(t_unit) > tc))
        deff = theory.variance_inflation(r, rho)
        rows.append({
            "rho": rho,
            "deff": deff,
            "row_level_rejection": rej_row,
            "predicted": theory.row_level_rejection_prob(deff),
            "unit_level_rejection": rej_unit,
        })
    max_err = max(abs(x["row_level_rejection"] - x["predicted"]) for x in rows)
    unit_ok = all(abs(x["unit_level_rejection"] - 0.05) < 0.02 for x in rows)
    return {"G": G, "r": r, "reps": reps, "rows": rows,
            "max_abs_error": max_err, "unit_level_near_alpha": unit_ok,
            "verified": bool(max_err < 0.03 and unit_ok)}


# ---------------------------------------------------------------------------
# P7: iid bootstrap coverage
# ---------------------------------------------------------------------------
def _one_rep_coverage(rng, G, r, rho, n_boot, alpha=0.05):
    mu = rng.normal(0.0, math.sqrt(rho), size=G)
    e = mu[:, None] + rng.normal(0.0, math.sqrt(1.0 - rho), size=(G, r))
    pooled = e.reshape(-1)
    n = pooled.size
    idx_c = rng.integers(0, G, size=(n_boot, G))
    boot_c = e[idx_c].mean(axis=(1, 2))               # cluster bootstrap of the mean
    idx_i = rng.integers(0, n, size=(n_boot, n))
    boot_i = pooled[idx_i].mean(axis=1)               # row (iid) bootstrap
    lo, hi = np.percentile(boot_i, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    cov = float(np.mean((boot_c >= lo) & (boot_c <= hi)))
    ratio = float(boot_i.std(ddof=1) / boot_c.std(ddof=1))
    return cov, ratio


def check_p7(reps: int = 200, n_boot: int = 300, seed: int = 1) -> Dict:
    rng = np.random.default_rng(seed)
    G, r = 7, 40
    rows = []
    Z = NormalDist().inv_cdf(0.975)
    for rho in (0.0, 0.1, 0.3, 0.5):
        out = [_one_rep_coverage(rng, G, r, rho, n_boot) for _ in range(reps)]
        cov = float(np.mean([c for c, _ in out]))
        ratio = float(np.mean([s for _, s in out]))
        deff = theory.variance_inflation(r, rho)
        rows.append({"rho": rho, "deff": deff, "coverage": cov,
                     "mean_ratio": ratio,
                     "predicted": max(0.0, 2.0 * NormalDist().cdf(Z * ratio) - 1.0),
                     "predicted_deff": theory.iid_bootstrap_coverage(deff)})
    sim_err = max(abs(x["coverage"] - x["predicted"]) for x in rows)
    sim_err_deff = max(abs(x["coverage"] - x["predicted_deff"]) for x in rows)
    return {"G": G, "r": r, "reps": reps, "n_boot": n_boot, "rows": rows,
            "max_abs_error": sim_err, "max_abs_error_deff": sim_err_deff,
            "verified": bool(sim_err < 0.05)}


def check_p7_real() -> Dict:
    """Closed form against the 52 benchmark cells of the design-effect study."""
    Z = NormalDist().inv_cdf(0.975)
    obs, err_ratio, err_deff = [], [], []
    for path in TRACKS:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        for case in data["cases"]:
            for algo, v in case["algorithms"].items():
                b = v.get("bootstrap")
                if not b or "sd_ratio_iid_over_cluster" not in b:
                    continue
                ratio = b["sd_ratio_iid_over_cluster"]
                pred = max(0.0, 2.0 * NormalDist().cdf(Z * ratio) - 1.0)
                obs.append(b["coverage_iid"])
                err_ratio.append(abs(pred - b["coverage_iid"]))
                err_deff.append(abs(theory.iid_bootstrap_coverage(b["deff"])
                                    - b["coverage_iid"]))
    if not obs:
        return {}
    return {
        "n_cells": len(obs),
        "observed_min": min(obs), "observed_max": max(obs),
        "mean_abs_error_measured_ratio": float(np.mean(err_ratio)),
        "max_abs_error_measured_ratio": float(np.max(err_ratio)),
        "mean_abs_error_deff": float(np.mean(err_deff)),
        "max_abs_error_deff": float(np.max(err_deff)),
    }


# ---------------------------------------------------------------------------
# P8: ceiling and rows frontier
# ---------------------------------------------------------------------------
def check_p8() -> Dict:
    G = 7
    mono, below = True, True
    for rho in (0.1, 0.3, 0.5, 0.8):
        cap = design.neff_ceiling(G, rho)
        prev = 0.0
        for r in (1, 2, 5, 10, 50, 500, 5000):
            ne = G * r / (1.0 + (r - 1) * rho)
            mono &= ne > prev
            below &= ne < cap
            prev = ne
    rows_ok = True
    for T in (8.0, 10.0, 12.0, 20.0):
        for rho in (0.3, 0.5, 0.8):
            N = design.rows_for_effective_units(T, G, rho)
            if N is None:
                rows_ok &= T >= G / rho - 1e-12
                continue
            r = N / G
            ne = G * r / (1.0 + (r - 1) * rho)
            rows_ok &= ne >= T - 1e-9
            if N > G:
                r2 = (N - 1) / G
                ne2 = G * r2 / (1.0 + (r2 - 1) * rho)
                rows_ok &= ne2 < T
    # minimum at G = T: N_min = T (one row per unit)
    at_T = all(design.rows_for_effective_units(float(T), T, rho) == T
               for T in (5, 9, 20) for rho in (0.1, 0.5, 0.9))
    return {"monotone_in_r": bool(mono), "strictly_below_ceiling": bool(below),
            "rows_formula_minimal": bool(rows_ok), "one_row_per_unit_is_minimal": bool(at_T),
            "verified": bool(mono and below and rows_ok and at_T)}


# ---------------------------------------------------------------------------
# Corollary: leaderboard floor
# ---------------------------------------------------------------------------
def check_corollary() -> Dict:
    rows = []
    for k in range(2, 13):
        m = k * (k - 1) // 2
        rows.append({"k": k, "m": m, "floor": pairwise_floor(k, 0.05),
                     "min_pairs": int(theory.min_pairs(0.05, m))})
    ok = all(r["floor"] == r["min_pairs"] for r in rows)
    return {"rows": rows, "verified": bool(ok)}


def main() -> Dict:
    os.makedirs(OUTDIR, exist_ok=True)
    out = {
        "P6": check_p6(),
        "P7_simulated": check_p7(),
        "P7_real_cells": check_p7_real(),
        "P8": check_p8(),
        "corollary_leaderboard_floor": check_corollary(),
    }
    with open(OUTFILE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("P6  max |obs-pred| = %.4f  unit-level near alpha: %s" %
          (out["P6"]["max_abs_error"], out["P6"]["unit_level_near_alpha"]))
    for x in out["P6"]["rows"]:
        print("    rho=%.1f DEFF=%5.1f row-level reject %.3f (pred %.3f)  unit-level %.3f"
              % (x["rho"], x["deff"], x["row_level_rejection"], x["predicted"],
                 x["unit_level_rejection"]))
    print("P7  simulated max |obs-pred| = %.4f (DEFF-based %.4f)"
          % (out["P7_simulated"]["max_abs_error"], out["P7_simulated"]["max_abs_error_deff"]))
    for x in out["P7_simulated"]["rows"]:
        print("    rho=%.1f DEFF=%5.1f coverage %.3f (pred %.3f via ratio %.3f, DEFF pred %.3f)"
              % (x["rho"], x["deff"], x["coverage"], x["predicted"], x["mean_ratio"],
                 x["predicted_deff"]))
    r = out["P7_real_cells"]
    print("P7  real cells: n=%d  mean abs err %.3f (measured ratio) / %.3f (DEFF)"
          % (r["n_cells"], r["mean_abs_error_measured_ratio"], r["mean_abs_error_deff"]))
    print("P8  %s  corollary %s" % (out["P8"], out["corollary_leaderboard_floor"]["verified"]))
    return out


if __name__ == "__main__":
    main()
