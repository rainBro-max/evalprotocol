"""Verify the design equation and apply it to the four benchmarks.

Three checks, one JSON:

1. Floor.  Enumerate the attainable p-values of the exact two-sided Wilcoxon
   test, report the level the test really realises against ``alpha / m``, and
   verify that this level is zero exactly below ``theory.min_pairs``.
2. Ceiling.  Verify the closed forms ``n_eff <= G / rho``,
   ``N_min = G * T(1-rho) / (G - T rho)`` and the rows-versus-positions
   frontier by direct evaluation of Kish's formula.
3. Application.  For every benchmark (from ``design_effect.json``) report the
   observed ceiling utilisation, the units the design equation asks for at
   10 / 20 / 30 % improvements, which term binds (resolution floor or
   power), and the shortfall against the positions the benchmark actually
   has.

Run:  python -m evalprotocol.examples.design_equation
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from evalprotocol.design import (attainable_p_values, design_units,
                                 effective_level, neff_ceiling,
                                 rows_for_effective_units, rows_frontier)
from evalprotocol.power import required_units
from evalprotocol.theory import min_pairs, p_min_two_sided

OUTDIR = os.path.join("output", "evalprotocol_design")
DESIGN = os.path.join(OUTDIR, "design_effect.json")


def _median(xs: List[float]) -> float:
    ys = sorted(xs)
    if not ys:
        return float("nan")
    mid = len(ys) // 2
    return ys[mid] if len(ys) % 2 else 0.5 * (ys[mid - 1] + ys[mid])


def _neff(G: int, r: float, rho: float) -> float:
    return G * r / (1.0 + (r - 1.0) * rho)


# ---------------------------------------------------------------------------
def check_floor(alpha: float = 0.05) -> Dict[str, Any]:
    out: Dict[str, Any] = {"alpha": alpha, "rows": []}
    ok_zero = True
    for n in range(4, 15):
        row = {"n": n, "p_min": p_min_two_sided(n)}
        for m in (1, 7, 12):
            lvl = effective_level(n, alpha, m)
            row[f"level_m{m}"] = lvl
            if (lvl == 0.0) != (n < min_pairs(alpha, m)):
                ok_zero = False
        out["rows"].append(row)
    out["level_is_zero_exactly_below_min_pairs"] = ok_zero
    out["attainable_p_n7"] = attainable_p_values(7)
    out["examples"] = {
        "n7_m7": {"p_min": p_min_two_sided(7), "holm_threshold": alpha / 7,
                  "effective_level": effective_level(7, alpha, 7),
                  "min_pairs": min_pairs(alpha, 7)},
        "n9_m7": {"p_min": p_min_two_sided(9), "holm_threshold": alpha / 7,
                  "effective_level": effective_level(9, alpha, 7)},
        "n7_m1": {"p_min": p_min_two_sided(7), "threshold": alpha,
                  "effective_level": effective_level(7, alpha, 1)},
    }
    return out


def check_ceiling() -> Dict[str, Any]:
    ok_bound = True
    ok_minimal = True
    for rho in (0.3, 0.6, 0.9, 0.95):
        for G in (7, 20, 65):
            cap = neff_ceiling(G, rho)
            # the cap is approached from below and never exceeded
            for r in (1, 2, 5, 50, 5000):
                if _neff(G, r, rho) > cap + 1e-9:
                    ok_bound = False
            for target in (G * 0.9, G * 1.05, min(cap * 0.99, G * 1.5)):
                if target <= 0 or target >= cap:
                    continue
                n = rows_for_effective_units(target, G, rho)
                if n is None:
                    ok_minimal = False
                    continue
                r = n / float(G)
                if _neff(G, r, rho) < target - 1e-9:
                    ok_minimal = False
                # the row just below must miss the target
                if n > G and _neff(G, (n - 1) / float(G), rho) >= target - 1e-12:
                    ok_minimal = False
    # frontier example: G = 7, rho = 0.6, target 8 effective units
    frontier = rows_frontier(8.0, 0.6, [5, 6, 7, 8, 10, 14])
    return {"never_exceeds_ceiling": ok_bound,
            "rows_formula_is_minimal": ok_minimal,
            "frontier_example": {"target": 8.0, "rho": 0.6,
                                 "ceiling_at_G5": neff_ceiling(5, 0.6),
                                 "points": frontier}}


def apply_to_datasets() -> Dict[str, Any]:
    if not os.path.exists(DESIGN):
        return {}
    with open(DESIGN, encoding="utf-8") as fh:
        study = json.load(fh)
    alpha = 0.05
    per_ds: Dict[str, Any] = {}
    for case in study["cases"]:
        G = int(case["n_units"])
        rows = int(case["n_rows_test"])
        win = case["winner"]
        cell = case["algorithms"][win]["abs"]
        rho = float(cell["icc"])
        deff = float(cell["deff"])
        neff = float(cell["n_eff"])
        cap = neff_ceiling(G, rho)
        pairs = case["pairs"]
        m = len(pairs)
        floor_u = int(min_pairs(alpha, m))
        r_bar = rows / float(G)
        # balanced-Kish n_eff (r rows per position); the stored n_eff uses the
        # ANOVA balanced cluster size n0 <= r_bar, hence can sit slightly above
        # the balanced ceiling when cluster sizes are uneven (acl_uwb, 3 %).
        neff_balanced = rows / (1.0 + (r_bar - 1.0) * rho)
        sd_med = _median([p["sd_diff_units"] for p in pairs])
        mean_med = _median([p["baseline_mean_units_rmse"] for p in pairs])
        targets = {}
        for d in (0.10, 0.20, 0.30):
            need = [required_units(p["sd_diff_units"], d * p["baseline_mean_units_rmse"])
                    for p in pairs]
            need = [x for x in need if x]
            row = design_units(sd_med, d * mean_med, alpha=alpha, m=m)
            row["median_units_needed"] = _median(need) if need else None
            row["min_units_needed"] = min(need) if need else None
            row["max_units_needed"] = max(need) if need else None
            row["shortfall_vs_positions"] = (max(0, int(row["units"]) - G)
                                             if row["units"] else None)
            targets[f"{int(round(d * 100))}pct"] = row
        per_ds[case["dataset"]] = {
            "n_positions": G,
            "n_rows_test": rows,
            "rows_per_position": round(r_bar, 2),
            "icc": rho,
            "deff": deff,
            "n_eff": neff,
            "n_eff_balanced": neff_balanced,
            "ceiling": cap,
            "ceiling_utilisation": (neff_balanced / cap
                                    if cap not in (0.0, float("inf")) else None),
            "ceiling_utilisation_reported": (neff / cap
                                             if cap not in (0.0, float("inf")) else None),
            "n_floor_at_m": floor_u,
            "above_floor": G >= floor_u,
            "median_sd_diff": sd_med,
            "median_baseline_mean": mean_med,
            "targets": targets,
        }
    return {"datasets": per_ds,
            "n_above_floor": sum(1 for v in per_ds.values() if v["above_floor"]),
            "n_datasets": len(per_ds)}


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    floor = check_floor()
    ceiling = check_ceiling()
    applied = apply_to_datasets()
    out = {"floor": floor, "ceiling": ceiling, "application": applied}
    with open(os.path.join(OUTDIR, "design_equation.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False, default=str)

    print("== floor: realised level of the exact test (alpha=0.05) ==")
    for r in floor["rows"]:
        print(f"  n={r['n']:2d} p_min={r['p_min']:.5f} "
              f"level(m=1)={r['level_m1']:.5f} level(m=7)={r['level_m7']:.5f}")
    print("  zero iff below boundary:", floor["level_is_zero_exactly_below_min_pairs"])
    print("== ceiling ==")
    print("  never exceeds G/rho:", ceiling["never_exceeds_ceiling"],
          "| rows formula minimal:", ceiling["rows_formula_is_minimal"])
    for p in ceiling["frontier_example"]["points"]:
        print(f"  G={p['n_positions']:2d} rows={p['rows']} reachable={p['reachable']}")
    print("== application ==")
    for name, d in applied.get("datasets", {}).items():
        t = d["targets"]
        print(f"  {name:8s} G={d['n_positions']:2d} rows={d['n_rows_test']:4d} "
              f"rho={d['icc']:.3f} n_eff={d['n_eff']:6.1f} "
              f"(bal {d['n_eff_balanced']:6.1f}) cap={d['ceiling']:6.1f} "
              f"used={d['ceiling_utilisation']:.2f} "
              f"floor={d['n_floor_at_m']} above={d['above_floor']}")
        for k, v in t.items():
            print(f"      {k}: n_power={v['n_power']} n_floor={v['n_floor']} "
                  f"-> G*={v['units']} ({v['bound_by']}) shortfall={v['shortfall_vs_positions']}")
    print("artifacts:", os.path.join(OUTDIR, "design_equation.json"))


if __name__ == "__main__":
    main()
