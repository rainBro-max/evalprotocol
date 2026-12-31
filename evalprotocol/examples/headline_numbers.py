"""Recompute every headline number quoted in the text from the stored JSON.

The manuscript's selling point is that each number can be recomputed from the
released results.  Transcription slips are the one kind of error that damages
that claim most, so this module derives the quoted quantities directly from
``output/`` and a test compares them with the prose (README, figure captions,
positioning draft).

Run ``python -m evalprotocol.examples.headline_numbers`` to print the table;
anything the text says should be reproducible from here.
"""

from __future__ import annotations

import json
import os
import statistics as st
from typing import Any, Dict, List, Optional


DESIGN = os.path.join("output", "evalprotocol_design", "design_effect.json")
PUBLIC = os.path.join("output", "evalprotocol_design_public", "design_effect.json")
GRAN = os.path.join("output", "evalprotocol_design", "granularity_icc.json")
DIAG = os.path.join("output", "evalprotocol_design", "claim_diagnosis.json")
RANK = os.path.join("output", "evalprotocol_design", "ranking.json")


def _load(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _median(xs: List[float]) -> Optional[float]:
    return st.median(xs) if xs else None


def track_summary(study: Dict[str, Any]) -> Dict[str, Any]:
    """All per-track quantities quoted in the paper text."""
    cells: List[Dict[str, Any]] = []
    pairs: List[Dict[str, Any]] = []
    for c in study["cases"]:
        for algo, v in c["algorithms"].items():
            ab = v.get("abs")
            if ab:
                cells.append({"dataset": c["dataset"], "algo": algo,
                              "icc": ab["icc"], "deff": ab["deff"],
                              "n_eff": ab["n_eff"], "n_rows": ab["n_rows"],
                              "se_inflation": ab["se_inflation"],
                              "coverage": v["bootstrap"]["coverage_iid"],
                              "sd_ratio": v["bootstrap"]["sd_ratio_iid_over_cluster"],
                              "theory_ratio": v["bootstrap"]["theory_ratio"]})
        pairs.extend(c["pairs"])

    def rng(key: str, items=cells):
        vs = [x[key] for x in items]
        return [min(vs), max(vs)]

    ne_sorted = sorted(cells, key=lambda x: x["n_eff"])
    exception = None
    if len(ne_sorted) > 1 and ne_sorted[-1]["n_eff"] > 3.0 * ne_sorted[-2]["n_eff"]:
        exception = ne_sorted[-1]
    rest = [x for x in cells if x is not exception]

    se_paired = [p["se_understatement_paired_row"] for p in pairs
                 if p.get("se_understatement_paired_row")]
    ratio = [c["sd_ratio"] / c["theory_ratio"] for c in cells
             if c["theory_ratio"]]
    mde = {}
    for case in study["cases"]:
        ms = [p["mde_units_pct"] for p in case["pairs"]
              if p.get("mde_units_pct") is not None]
        n20 = [p["units_needed_20pct"] for p in case["pairs"]
               if p.get("units_needed_20pct")]
        mde[case["dataset"]] = {
            "units": case["n_units"],
            "median_mde_pct": _median(ms),
            "median_units_needed_20pct": _median(n20),
        }
    return {
        "n_cells": len(cells),
        "n_pairs": len(pairs),
        "rows_range": rng("n_rows"),
        "icc_range": rng("icc"),
        "icc_median": _median([c["icc"] for c in cells]),
        "deff_range": rng("deff"),
        "deff_median": _median([c["deff"] for c in cells]),
        "n_eff_range": rng("n_eff"),
        "n_eff_median": _median([c["n_eff"] for c in cells]),
        "n_eff_range_without_exception": [min(x["n_eff"] for x in rest),
                                          max(x["n_eff"] for x in rest)] if rest else None,
        "n_eff_exception": exception,
        "se_inflation_range": rng("se_inflation"),
        "se_inflation_median": _median([c["se_inflation"] for c in cells]),
        "coverage_range": rng("coverage"),
        "coverage_median": _median([c["coverage"] for c in cells]),
        "paired_row_understatement_range": [min(se_paired), max(se_paired)]
        if se_paired else None,
        "sd_ratio_range": rng("sd_ratio"),
        "sd_over_theory_range": [min(ratio), max(ratio)] if ratio else None,
        "mde": mde,
        "counts": study["summary"],
    }


def granularity_summary(gran: Dict[str, Any]) -> Dict[str, Any]:
    """ICC point estimate and 95% interval of every rung, keyed by data set."""
    out: Dict[str, Any] = {}
    for tech, blk in gran.get("ranging_residual", {}).items():
        out[f"ranging_{tech}"] = {
            g["unit"]: {"icc": g["icc"], "lo": g.get("icc_lo"),
                        "hi": g.get("icc_hi"), "k": g["n_clusters"]}
            for g in blk["granularity"]}
    for name, blk in gran.get("position_error", {}).items():
        out[name] = {
            g["unit"]: {"icc": g["icc"], "lo": g.get("icc_lo"),
                        "hi": g.get("icc_hi"), "k": g["n_clusters"]}
            for g in blk["granularity"]}
    return out


def ranking_summary(rank: Dict[str, Any]) -> Dict[str, Any]:
    """Leaderboard-resolution quantities quoted in the text."""
    out: Dict[str, Any] = {}
    for name, r in rank["datasets"].items():
        out[name] = {
            "units": r["n_units"],
            "algos": r["n_algorithms"],
            "m_pairs": r.get("m_pairs", len(r["pairwise"])),
            "floor": r.get("n_min_for_any_pair"),
            "resolvable": r["n_pairs_resolvable"],
            "n_pairs": r["n_pairs"],
            "cliques": r["n_cliques"],
            "friedman_p": r["friedman"]["p"],
            "rank1": r["rank1_confidence"],
            "adjacent": r.get("n_adjacent_resolvable"),
        }
    out["_total"] = {
        "resolvable": sum(v["resolvable"] for k, v in out.items() if k != "_total"),
        "n_pairs": sum(v["n_pairs"] for k, v in out.items() if k != "_total"),
    }
    return out


def _f(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}"


def format_table() -> str:
    lines: List[str] = []
    for tag, path in (("author", DESIGN), ("public", PUBLIC)):
        study = _load(path)
        if not study:
            continue
        s = track_summary(study)
        lines.append(f"## {tag} track  ({s['n_cells']} cells, {s['n_pairs']} pairs)")
        lines.append("")
        lines.append("| quantity | value |")
        lines.append("|---|---|")
        fmt = lambda r, nd=1: f"{_f(r[0], nd)}-{_f(r[1], nd)}"
        lines.append(f"| test rows per cell | {fmt(s['rows_range'], 0)} |")
        lines.append(f"| ICC(1) | {fmt(s['icc_range'], 3)} "
                     f"(median {_f(s['icc_median'], 3)}) |")
        lines.append(f"| DEFF | {fmt(s['deff_range'])} "
                     f"(median {_f(s['deff_median'])}) |")
        exc = s["n_eff_exception"]
        neff = fmt(s["n_eff_range"])
        if exc:
            neff += (f"; {fmt(s['n_eff_range_without_exception'])} for the other "
                     f"{s['n_cells'] - 1} cells, exception "
                     f"{exc['algo']} on {exc['dataset']} "
                     f"(ICC {exc['icc']:.3f}, n_eff {exc['n_eff']:.1f})")
        lines.append(f"| n_eff | {neff} (median {_f(s['n_eff_median'])}) |")
        lines.append(f"| SE inflation | {fmt(s['se_inflation_range'])} "
                     f"(median {_f(s['se_inflation_median'])}) |")
        lines.append(f"| paired-row SE understatement | "
                     f"{fmt(s['paired_row_understatement_range'])}x |")
        lines.append(f"| iid bootstrap coverage | "
                     f"{_f(s['coverage_range'][0] * 100)}-"
                     f"{_f(s['coverage_range'][1] * 100)}% (nominal 95%, median "
                     f"{_f(s['coverage_median'] * 100)}%) |")
        lines.append(f"| sd ratio / predicted 1/sqrt(DEFF) | "
                     f"{fmt(s['sd_over_theory_range'], 2)} |")
        c = s["counts"]
        lines.append(f"| significance ladder | {c['naive_significant']} loose -> "
                     f"{c['corrected_significant']} DEFF-corrected -> "
                     f"{c['paired_t_significant']} paired t (Holm) -> "
                     f"{c['protocol_significant']} protocol |")
        lines.append("")
        lines.append("| data set | units | median MDE | median units for 20% |")
        lines.append("|---|---|---|---|")
        for ds, v in s["mde"].items():
            lines.append(f"| {ds} | {v['units']} | {_f(v['median_mde_pct'])}% | "
                         f"{_f(v['median_units_needed_20pct'])} |")
        lines.append("")
    rank = _load(RANK)
    if rank:
        rs = ranking_summary(rank)
        lines.append("## Leaderboard resolution (pairwise exact Wilcoxon + Holm)")
        lines.append("")
        lines.append("| data set | G | k | m | floor n_min | resolvable | cliques | Friedman p | rank-1 conf |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for name, v in rs.items():
            if name == "_total":
                continue
            lines.append(
                f"| {name} | {v['units']} | {v['algos']} | {v['m_pairs']} | "
                f"{v['floor']} | {v['resolvable']}/{v['n_pairs']} | "
                f"{v['cliques']} | {v['friedman_p']:.3g} | {v['rank1']:.2f} |")
        lines.append(f"| **total** | | | | | **{rs['_total']['resolvable']}/"
                     f"{rs['_total']['n_pairs']}** | | | |")
        lines.append("")
    gran = _load(GRAN)
    if gran:
        g = granularity_summary(gran)
        lines.append("## Granularity ladder (ICC [95% CI], clusters)")
        lines.append("")
        for name, rungs in g.items():
            lines.append(f"- {name}: " + "; ".join(
                f"{u} {r['icc']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] (k={r['k']})"
                if r["lo"] is not None else f"{u} {r['icc']:.2f}"
                for u, r in rungs.items()))
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    print(format_table())


if __name__ == "__main__":
    main()
