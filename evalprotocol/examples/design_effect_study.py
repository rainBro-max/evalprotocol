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
import os
from typing import Any, Dict, List, Sequence

from evalprotocol import EvaluationProtocol
from evalprotocol.design_effect import (cluster_stats, icc_oneway,
                                        welch_deff_corrected, welch_row_test)
from evalprotocol.examples.acl_real import score
from evalprotocol.examples.multi_dataset import case_specs

OUTDIR = os.path.join("output", "evalprotocol_design")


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


def analyse_case(name: str, protocol: EvaluationProtocol, algorithms) -> Dict[str, Any]:
    study = protocol.study(algorithms)
    winner = study.selected
    rows = {a: unit_rows(r) for a, r in study.test.items()}

    per_algo: Dict[str, Any] = {}
    for algo, units in rows.items():
        abs_err = [[abs(e) for e in u] for u in units]
        sq_err = [[e * e for e in u] for u in units]
        per_algo[algo] = {
            "abs": cluster_stats(abs_err),
            "sq": cluster_stats(sq_err),
            "rmse": study.test[algo].aggregate("rmse").mean,
            "n_units": len(units),
            "n_rows": sum(len(u) for u in units),
        }

    pairs: List[Dict[str, Any]] = []
    for base, pr in study.comparison.pairs.items():
        a = _flatten(rows[winner])
        b = _flatten(rows[base])
        combined = [[abs(e) for e in u] for u in rows[winner]] + \
                   [[abs(e) for e in u] for u in rows[base]]
        st = cluster_stats(combined)
        naive = welch_row_test(a, b)
        corr = welch_deff_corrected(a, b, st["deff"], st["n_clusters"])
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
        })
    pairs.sort(key=lambda d: d["naive_p"])

    counts = {
        "n_pairs": len(pairs),
        "naive_significant": sum(1 for p in pairs if p["naive_p"] < 0.05),
        "corrected_significant": sum(1 for p in pairs if p["corrected_p"] < 0.05),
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
    }


def main(only: Sequence[str] = ()) -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    cases: List[Dict[str, Any]] = []
    for name, cfg, factory, algos, extra in case_specs():
        if only and name not in only:
            continue
        protocol = EvaluationProtocol(cfg, factory, score)
        case = analyse_case(name, protocol, algos)
        case["n_rows_total"] = extra.get("n_rows")
        cases.append(case)
        c = case["counts"]
        print(f"[{name}] winner={case['winner']} units={case['n_units']} "
              f"rows={case['n_rows_test']} naive_sig={c['naive_significant']}"
              f" corrected_sig={c['corrected_significant']}"
              f" protocol_sig={c['protocol_significant']}/{c['n_pairs']}")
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
            "protocol_significant": sum(c["counts"]["protocol_significant"] for c in cases),
            "deff_range": [min(w["deff"] for w in wins), max(w["deff"] for w in wins)],
            "icc_range": [min(w["icc"] for w in wins), max(w["icc"] for w in wins)],
            "se_inflation_range": [min(w["se_inflation"] for w in wins),
                                   max(w["se_inflation"] for w in wins)],
            "n_eff_range": [min(w["n_eff"] for w in wins), max(w["n_eff"] for w in wins)],
            "max_deff_pair": max((p["deff"] for p in flat), default=None),
        }
        payload = {"summary": summary, "cases": cases}
        with open(os.path.join(OUTDIR, "design_effect.json"), "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
        print("summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    import sys

    main([a for a in sys.argv[1:] if not a.startswith("-")])
