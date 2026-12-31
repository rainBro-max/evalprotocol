"""Design-effect study: how many independent units does a benchmark really have?

For each of the four public data sets and each algorithm, the study computes

    ICC, Kish design effect, effective sample size, SE inflation

from the *row-level* errors of the test instances, and then re-tests every
winner-versus-baseline pair three ways:

    1. naive  : unpaired Welch t on pooled rows  (the published practice)
    2. corrected: the same statistic with SE inflated by sqrt(DEFF)
    3. protocol : paired exact Wilcoxon on the cluster means + Holm

The point of the table is the distance between (1) and (3): the rows are not
independent observations, and the design effect is large enough to erase the
apparent significance.

Run:  python -m evalprotocol.examples.design_effect_study
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Sequence

from evalprotocol import EvaluationProtocol
from evalprotocol.design_effect import (bootstrap_check, bootstrap_cluster_ci,
                                        cluster_stats, icc_oneway,
                                        welch_deff_corrected, welch_row_test)
from evalprotocol.power import mde_paired, required_units, row_level_mde
from evalprotocol.examples.acl_real import score
from evalprotocol.examples.multi_dataset import case_specs

OUTDIR = os.path.join("output", "evalprotocol_design")
OUTDIR_PUBLIC = os.path.join("output", "evalprotocol_design_public")


def unit_rows(result: Any) -> List[List[float]]:
    """Per-unit row errors, one restart per unit.

    One restart per instance: restarts are optimisation reruns over the same
    measurements, not independent observations.  Rows the instance declares
    invalid are already excluded by ``score``.
    """
    units: List[List[float]] = []
    for seed in sorted(result.by_seed):
        trials = result.by_seed[seed]
        if not trials:
            continue
        errs = trials[0].get("row_errors") or []
        if errs:
            units.append([float(e) for e in errs])
    return units


def _flatten(units: Sequence[Sequence[float]]) -> List[float]:
    return [x for g in units for x in g]


def _var(xs: Sequence[float]) -> float:
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _median(xs: Sequence[float]):
    ys = sorted(xs)
    if not ys:
        return None
    mid = len(ys) // 2
    return ys[mid] if len(ys) % 2 else 0.5 * (ys[mid - 1] + ys[mid])


def analyse_case(name: str, protocol: EvaluationProtocol, algorithms) -> Dict[str, Any]:
    study = protocol.study(algorithms)
    winner = study.selected
    rows = {a: unit_rows(r) for a, r in study.test.items()}

    per_algo: Dict[str, Any] = {}
    for algo, units in rows.items():
        abs_err = [[abs(e) for e in u] for u in units]
        sq_err = [[e * e for e in u] for u in units]
        log_err = [[math.log1p(abs(e)) for e in u] for u in units]
        abs_st = cluster_stats(abs_err)
        ci = bootstrap_cluster_ci(abs_err, n_boot=300,
                                  seed=sum(algo.encode()) + 7)
        if abs_st is not None and ci:
            abs_st = dict(abs_st)
            abs_st.update({"icc_lo": ci["icc_lo"], "icc_hi": ci["icc_hi"],
                           "deff_lo": ci["deff_lo"], "deff_hi": ci["deff_hi"]})
        per_algo[algo] = {
            "abs": abs_st,
            "sq": cluster_stats(sq_err),
            "log": cluster_stats(log_err),
            "bootstrap": bootstrap_check(units, n_boot=1000,
                                         seed=sum(algo.encode())),
            "rmse": study.test[algo].aggregate("rmse").mean,
            "n_units": len(units),
            "n_rows": sum(len(u) for u in units),
        }

    def unit_metrics(units):
        # per-unit RMSE: the quantity the protocol pairs on
        return [math.sqrt(sum(e * e for e in u) / len(u)) for u in units if u]

    wm_units = unit_metrics(rows[winner])
    k = len(wm_units)

    pairs: List[Dict[str, Any]] = []
    for base, pr in study.comparison.pairs.items():
        a = _flatten(rows[winner])
        b = _flatten(rows[base])
        combined = [[abs(e) for e in u] for u in rows[winner]] + \
                   [[abs(e) for e in u] for u in rows[base]]
        st = cluster_stats(combined)
        naive = welch_row_test(a, b)
        corr = welch_deff_corrected(a, b, st["deff"], st["n_clusters"])

        bm_units = unit_metrics(rows[base])
        n_pr = min(len(wm_units), len(bm_units))
        d = [x - y for x, y in zip(wm_units, bm_units)]
        mu_b = sum(bm_units[:n_pr]) / n_pr
        sd_d = (sum((x - sum(d) / len(d)) ** 2 for x in d) / (len(d) - 1)) ** 0.5
        mde_u = mde_paired(sd_d, n_pr)
        se_row = math.sqrt(_var(a) / len(a) + _var(b) / len(b))
        mde_row = row_level_mde(se_row)
        # paired row-level analysis: the same pairing as the protocol, but the
        # unit is the row.  Its SE is the one a naive paired test would quote.
        se_paired_row = None
        mde_paired_row = None
        if len(a) == len(b):
            d_rows = [x - y for x, y in zip(a, b)]
            sd_rows = _var(d_rows) ** 0.5
            if sd_rows > 0:
                se_paired_row = sd_rows / math.sqrt(len(d_rows))
                mde_paired_row = row_level_mde(se_paired_row)
        se_units = sd_d / math.sqrt(len(d)) if sd_d > 0 else None
        from scipy import stats as _st
        t_paired = sum(d) / len(d) / (sd_d / math.sqrt(len(d))) if sd_d > 0 else 0.0
        paired_t_p = float(2.0 * _st.t.sf(abs(t_paired), len(d) - 1)) if sd_d > 0 else 1.0
        pairs.append({
            "baseline": base,
            "n_clusters_winner": len(rows[winner]),
            "n_rows_winner": len(a),
            "n_rows_baseline": len(b),
            "deff": st["deff"],
            "se_inflation": st["se_inflation"],
            "n_eff": st["n_eff"],
            "naive_p": naive["p"],
            "naive_improvement_pct": naive["improvement_pct"],
            "corrected_p": corr["p_corrected"],
            "protocol_p_raw": pr.p_raw,
            "protocol_p_holm": pr.p_holm,
            "protocol_significant": bool(pr.significant),
            "cliffs_delta": pr.delta,
            "paired_t_p_raw": paired_t_p,
            "paired_t_stat": float(t_paired),
            "baseline_mean_units_rmse": mu_b,
            "sd_diff_units": sd_d,
            "sd_diff_rel": sd_d / mu_b,
            "mde_units_abs": mde_u,
            "mde_units_pct": (mde_u / mu_b * 100.0) if mde_u and mu_b else None,
            "mde_naive_rows_pct": (mde_row / mu_b * 100.0) if mde_row and mu_b else None,
            "mde_naive_paired_rows_pct": (mde_paired_row / mu_b * 100.0)
            if mde_paired_row and mu_b else None,
            "se_paired_row": se_paired_row,
            "se_units": se_units,
            "se_understatement_paired_row": (se_units / se_paired_row)
            if (se_paired_row and se_units) else None,
            "units_needed_10pct": required_units(sd_d, 0.10 * mu_b),
            "units_needed_20pct": required_units(sd_d, 0.20 * mu_b),
        })
    # Holm over the paired t-test on unit means: the parametric rung of the
    # ladder, reported to separate the design-effect step from the resolution
    # limit of the exact rank test.
    from evalprotocol.inference import holm_adjust
    adj_t = holm_adjust([p["paired_t_p_raw"] for p in pairs])
    for p, pa in zip(pairs, adj_t):
        p["paired_t_p_holm"] = float(pa)
        p["paired_t_significant"] = bool(pa < 0.05)
    pairs.sort(key=lambda d: d["naive_p"])

    need20 = [p["units_needed_20pct"] for p in pairs if p["units_needed_20pct"]]
    need10 = [p["units_needed_10pct"] for p in pairs if p["units_needed_10pct"]]
    mdep = [p["mde_units_pct"] for p in pairs if p["mde_units_pct"] is not None]
    power = {
        "n_units": k,
        "median_mde_units_pct": _median(mdep),
        "median_units_needed_10pct": _median(need10),
        "median_units_needed_20pct": _median(need20),
        "median_se_understatement_paired_row": _median(
            [p["se_understatement_paired_row"] for p in pairs
             if p["se_understatement_paired_row"]]),
        "max_units_needed_20pct": max(need20) if need20 else None,
    }
    counts = {
        "n_pairs": len(pairs),
        "naive_significant": sum(1 for p in pairs if p["naive_p"] < 0.05),
        "corrected_significant": sum(1 for p in pairs if p["corrected_p"] < 0.05),
        "paired_t_significant": sum(1 for p in pairs if p["paired_t_significant"]),
        "protocol_significant": sum(1 for p in pairs if p["protocol_significant"]),
    }
    return {
        "dataset": name,
        "winner": winner,
        "n_units": len(rows[winner]),
        "n_rows_test": sum(len(u) for u in rows[winner]),
        "algorithms": per_algo,
        "pairs": pairs,
        "counts": counts,
        "power": power,
    }


def main(only: Sequence[str] = (), public: bool = False) -> None:
    outdir = OUTDIR_PUBLIC if public else OUTDIR
    os.makedirs(outdir, exist_ok=True)
    cases: List[Dict[str, Any]] = []
    for name, cfg, factory, algos, extra in case_specs(public=public):
        if only and name not in only:
            continue
        protocol = EvaluationProtocol(cfg, factory, score)
        case = analyse_case(name, protocol, algos)
        case["n_rows_total"] = extra.get("n_rows")
        cases.append(case)
        c = case["counts"]
        pw = case["power"]
        print(f"[{name}] winner={case['winner']} units={case['n_units']} "
              f"rows={case['n_rows_test']} naive_sig={c['naive_significant']}"
              f" corrected_sig={c['corrected_significant']}"
              f" paired_t_sig={c['paired_t_significant']}"
              f" protocol_sig={c['protocol_significant']}/{c['n_pairs']}")
        print(f"    power: median MDE={pw['median_mde_units_pct']:.1f}% "
              f"units_needed_10pct={pw['median_units_needed_10pct']} "
              f"units_needed_20pct={pw['median_units_needed_20pct']}")
        for p in case["pairs"]:
            print(f"    vs {p['baseline']:9s} deff={p['deff']:7.1f} "
                  f"naive p={p['naive_p']:.3g} "
                  f"-> corrected p={p['corrected_p']:.3g} "
                  f"-> protocol p={p['protocol_p_raw']:.3g} "
                  f"(holm {p['protocol_p_holm']:.3g})")

    if cases:
        flat = [p for c in cases for p in c["pairs"]]
        wins = [a["abs"] for c in cases for a in c["algorithms"].values() if a["abs"]]
        summary = {
            "n_datasets": len(cases),
            "n_pairs": sum(c["counts"]["n_pairs"] for c in cases),
            "naive_significant": sum(c["counts"]["naive_significant"] for c in cases),
            "corrected_significant": sum(c["counts"]["corrected_significant"] for c in cases),
            "paired_t_significant": sum(c["counts"]["paired_t_significant"] for c in cases),
            "protocol_significant": sum(c["counts"]["protocol_significant"] for c in cases),
            "deff_range": [min(w["deff"] for w in wins), max(w["deff"] for w in wins)],
            "icc_range": [min(w["icc"] for w in wins), max(w["icc"] for w in wins)],
            "se_inflation_range": [min(w["se_inflation"] for w in wins),
                                   max(w["se_inflation"] for w in wins)],
            "n_eff_range": [min(w["n_eff"] for w in wins), max(w["n_eff"] for w in wins)],
            "max_deff_pair": max((p["deff"] for p in flat), default=None),
            "mde_units_pct_range": [
                min(p["mde_units_pct"] for p in flat if p["mde_units_pct"] is not None),
                max(p["mde_units_pct"] for p in flat if p["mde_units_pct"] is not None)],
            "median_units_needed_20pct": _median(
                [p["units_needed_20pct"] for p in flat if p["units_needed_20pct"]]),
            "se_understatement_paired_row_range": [
                min(p["se_understatement_paired_row"] for p in flat
                    if p["se_understatement_paired_row"]),
                max(p["se_understatement_paired_row"] for p in flat
                    if p["se_understatement_paired_row"])],
            "icc_ci_cells_excluding_half": sum(
                1 for c in cases for a in c["algorithms"].values()
                if a["abs"] and a["abs"].get("icc_lo", 0) > 0.5),
            "bootstrap_coverage_iid_range": [
                min(a["bootstrap"]["coverage_iid"] for c in cases
                    for a in c["algorithms"].values() if a["bootstrap"]),
                max(a["bootstrap"]["coverage_iid"] for c in cases
                    for a in c["algorithms"].values() if a["bootstrap"])],
            "bootstrap_sd_ratio_range": [
                min(a["bootstrap"]["sd_ratio_iid_over_cluster"] for c in cases
                    for a in c["algorithms"].values() if a["bootstrap"]),
                max(a["bootstrap"]["sd_ratio_iid_over_cluster"] for c in cases
                    for a in c["algorithms"].values() if a["bootstrap"])],
        }
        summary["track"] = "public (scipy / scikit-learn)" if public else "author"
        payload = {"summary": summary, "cases": cases}
        if public:
            from evalprotocol.public_baselines import provenance
            payload["provenance"] = provenance()
        with open(os.path.join(outdir, "design_effect.json"), "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
        print("summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    main([a for a in args if not a.startswith("-")], public="--public" in args)
