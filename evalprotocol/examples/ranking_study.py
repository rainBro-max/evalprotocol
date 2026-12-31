"""Leaderboard resolution study: which ranks can a benchmark resolve?

For each data set the study takes the per-unit test error of every algorithm
(unit = one independent test instance, not a row), orders them, and reports

    * the average rank and the Friedman test,
    * the Nemenyi critical difference and the cliques it leaves unresolved,
    * pairwise exact Wilcoxon on unit means with Holm correction,
    * bootstrap rank stability (probability of being first, rank intervals),
    * the smallest gap between adjacent entries that the design can resolve.

Run:  python -m evalprotocol.examples.ranking_study [--public] [--only uji]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Sequence

from evalprotocol import EvaluationProtocol
from evalprotocol.examples.acl_real import score
from evalprotocol.examples.design_effect_study import unit_rows
from evalprotocol.examples.multi_dataset import case_specs
from evalprotocol.ranking import resolution_report

OUTDIR = os.path.join("output", "evalprotocol_design")
OUTDIR_PUBLIC = os.path.join("output", "evalprotocol_design_public")


def unit_scores(study: Any) -> Dict[str, List[float]]:
    """Per-unit RMSE for every algorithm (the quantity the protocol pairs on)."""
    out: Dict[str, List[float]] = {}
    for algo, res in study.test.items():
        units = unit_rows(res)
        out[algo] = [math.sqrt(sum(e * e for e in u) / len(u)) for u in units if u]
    return out


def main(only: Sequence[str] = (), public: bool = False,
         n_boot: int = 2000) -> Dict[str, Any]:
    outdir = OUTDIR_PUBLIC if public else OUTDIR
    os.makedirs(outdir, exist_ok=True)
    reports: Dict[str, Any] = {}
    for name, cfg, factory, algos, extra in case_specs(public=public):
        if only and name not in only:
            continue
        t0 = time.time()
        protocol = EvaluationProtocol(cfg, factory, score)
        study = protocol.study(algos)
        scores = unit_scores(study)
        rep = resolution_report(scores, alpha=float(cfg.alpha),
                                n_boot=n_boot,
                                seed=20260101 + sum(name.encode()))
        rep["unit_scores"] = {a: [round(x, 6) for x in v] for a, v in scores.items()}
        rep["dataset"] = name
        rep["track"] = "public" if public else "author"
        rep["winner"] = study.selected
        rep["n_rows_total"] = extra.get("n_rows")
        rep["seconds"] = round(time.time() - t0, 1)
        reports[name] = rep

        print(f"[{name}] units={rep['n_units']} algos={rep['n_algorithms']} "
              f"friedman p={rep['friedman']['p']:.3g} "
              f"CD={rep['critical_difference']:.2f} "
              f"cliques={rep['n_cliques']} "
              f"resolvable pairs={rep['n_pairs_resolvable']}/{rep['n_pairs']} "
              f"rank1 conf={rep['rank1_confidence']:.2f}")
        print("    order: " + " < ".join(
            f"{a}({rep['mean_error'][a]:.3g})" for a in rep["order"]))
        for a in rep["adjacent"]:
            gp = "  n/a" if a["gap_pct"] is None else f"{a['gap_pct']:6.1f}%"
            mp = "  n/a" if a["mde_pct"] is None else f"{a['mde_pct']:6.1f}%"
            print(f"    {a['higher']:10s} vs {a['lower']:10s} "
                  f"gap={gp}  mde={mp}  "
                  f"{'resolvable' if a['resolvable'] else 'not resolvable'}")

    path = os.path.join(outdir, "ranking.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"track": "public" if public else "author",
                   "datasets": reports}, fh, indent=2, sort_keys=False)
    print("wrote", path)
    return reports


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    main(only=args.only, public=args.public, n_boot=args.n_boot)


if __name__ == "__main__":
    _cli()
