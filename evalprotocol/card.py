"""Benchmark card: one command that turns a results table into a design report.

A *benchmark card* answers, for a benchmark supplied as long-format rows
``algorithm, unit, value`` (e.g. per-row errors or per-row correctness, where
``unit`` is the independent replicate: a position, a subject, a session):

* how many independent units the table really has (ICC, Kish DEFF, n_eff,
  SE inflation, optional iid-bootstrap coverage check);
* whether the claimed comparisons are resolvable at all (exact-test floor,
  shortfall, realised level);
* for the best algorithm against every other one: the naive row-level p, the
  DEFF-corrected p, the paired exact Wilcoxon p after Holm, the minimum
  detectable improvement, and the attribution label;
* the leaderboard view: pairwise floor for k entries and how many pairs are
  resolvable.

Usage
-----
    python -m evalprotocol.card results.csv [--alpha 0.05] [--boot 400]
                                      [--json out.json]

CSV columns: ``algorithm,unit,value`` (header required, case-insensitive).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

from evalprotocol import design_effect as de
from evalprotocol.diagnose import (classify_claim, resolvability_fraction,
                                   units_shortfall)
from evalprotocol.inference import holm_adjust, wilcoxon_signed_rank
from evalprotocol.power import mde_paired
from evalprotocol.ranking import pairwise_floor, resolution_report
from evalprotocol.theory import min_pairs, p_min_two_sided

__all__ = ["from_csv", "benchmark_card", "format_card", "main"]


def from_csv(path: str) -> Dict[str, Dict[str, List[float]]]:
    """Read long-format ``algorithm,unit,value`` rows into a nested mapping."""
    out: Dict[str, Dict[str, List[float]]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("empty CSV")
        cols = {c.lower().strip(): c for c in reader.fieldnames}
        for need in ("algorithm", "unit", "value"):
            if need not in cols:
                raise ValueError(f"CSV must have a '{need}' column")
        for row in reader:
            a = row[cols["algorithm"]].strip()
            u = row[cols["unit"]].strip()
            v = float(row[cols["value"]])
            out.setdefault(a, {}).setdefault(u, []).append(v)
    return out


def _group(table: Mapping[str, Mapping[str, Sequence[float]]], algo: str
           ) -> Dict[str, List[float]]:
    return {str(u): [float(x) for x in vs] for u, vs in table[algo].items()}


def benchmark_card(table: Mapping[str, Mapping[str, Sequence[float]]],
                   alpha: float = 0.05, winner: Optional[str] = None,
                   n_boot: int = 0, seed: int = 0) -> Dict[str, Any]:
    """Build the card for a ``{algorithm: {unit: [values]}}`` table."""
    algos = list(table)
    if not algos:
        raise ValueError("table is empty")
    unit_ids = sorted({str(u) for a in algos for u in table[a]})
    if len(unit_ids) < 2:
        raise ValueError("need at least two independent units")

    per_algo: Dict[str, Any] = {}
    unit_means: Dict[str, List[float]] = {}
    for a in algos:
        g = _group(table, a)
        missing = [u for u in unit_ids if u not in g]
        if missing:
            raise ValueError(f"algorithm {a} is missing units: {missing[:5]}")
        groups = [g[u] for u in unit_ids]
        flat = [x for grp in groups for x in grp]
        st = de.cluster_stats(groups) or {}
        entry: Dict[str, Any] = {
            "n_rows": len(flat),
            "n_units": len(unit_ids),
            "mean": sum(flat) / len(flat),
            "unit_mean_sd": _sd([sum(grp) / len(grp) for grp in groups]),
            "icc": st.get("icc"), "deff": st.get("deff"),
            "n_eff": st.get("n_eff"), "se_inflation": st.get("se_inflation"),
        }
        if n_boot > 0:
            bc = de.bootstrap_check(groups, n_boot=n_boot, seed=seed, alpha=alpha)
            entry["bootstrap"] = {k: bc.get(k) for k in (
                "sd_ratio_iid_over_cluster", "theory_ratio", "coverage_iid",
                "coverage_cluster")}
        per_algo[a] = entry
        unit_means[a] = [sum(grp) / len(grp) for grp in groups]

    # lower mean is better; the winner is the algorithm with the lowest mean
    if winner is None:
        winner = min(algos, key=lambda a: per_algo[a]["mean"])
    baselines = [a for a in algos if a != winner]
    m = len(baselines)
    raw: List[Dict[str, Any]] = []
    for b in baselines:
        g_w, g_b = _group(table, winner), _group(table, b)
        flat_w = [x for u in unit_ids for x in g_w[u]]
        flat_b = [x for u in unit_ids for x in g_b[u]]
        wt = de.welch_row_test(flat_w, flat_b)
        deff = max(per_algo[winner]["deff"] or 1.0, per_algo[b]["deff"] or 1.0)
        corr = de.welch_deff_corrected(flat_w, flat_b, deff, len(unit_ids))
        _, p_exact = wilcoxon_signed_rank(unit_means[winner], unit_means[b])
        diff = [x - y for x, y in zip(unit_means[winner], unit_means[b])]
        sd_diff = _sd(diff)
        mde = mde_paired(sd_diff, len(unit_ids), alpha=alpha / max(1, m))
        base = per_algo[b]["mean"]
        raw.append({
            "baseline": b,
            "mean_diff": sum(diff) / len(diff),
            "improvement_pct": (100.0 * wt["improvement_pct"]
                                if wt["improvement_pct"] is not None else None),
            "naive_row_p": wt["p"],
            "deff": deff,
            "corrected_p": corr["p_corrected"],
            "exact_p": float(p_exact),
            "mde_units": mde,
            "mde_units_pct": (100.0 * mde / base) if (mde is not None and base) else None,
        })
    adj = holm_adjust([r["exact_p"] for r in raw])
    for r, p in zip(raw, adj):
        r["holm_p"] = float(p)
        verdict = classify_claim(r["naive_row_p"], r["corrected_p"], None,
                                 r["holm_p"], alpha)
        r["label"] = verdict["label"]

    floor = int(min_pairs(alpha, m)) if m else 0
    board = resolution_report(unit_means, alpha=alpha, n_boot=max(1, n_boot),
                              seed=seed) if len(algos) > 1 else {}
    return {
        "alpha": alpha,
        "winner": winner,
        "n_units": len(unit_ids),
        "m_comparisons": m,
        "p_min_attainable": p_min_two_sided(len(unit_ids)),
        "n_floor_at_m": floor,
        "units_above_floor": bool(len(unit_ids) >= floor),
        "units_shortfall": units_shortfall(len(unit_ids), m, alpha) if m else 0,
        "resolvability_fraction": resolvability_fraction(len(unit_ids), m, alpha) if m else None,
        "algorithms": per_algo,
        "pairs": raw,
        "leaderboard": {
            "k": len(algos),
            "pairwise_floor": pairwise_floor(len(algos), alpha),
            "n_pairs": board.get("n_pairs"),
            "n_pairs_resolvable": board.get("n_pairs_resolvable"),
            "n_cliques": board.get("n_cliques"),
            "critical_difference": board.get("critical_difference"),
            "rank1_confidence": board.get("rank1_confidence"),
        } if board else {},
    }


def _sd(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mu = sum(xs) / n
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))


def format_card(card: Mapping[str, Any]) -> str:
    lines: List[str] = []
    n = card["n_units"]
    lines.append(f"Benchmark card: {n} independent units, alpha = {card['alpha']}")
    lines.append("")
    lines.append(f"{'algorithm':<12}{'rows':>7}{'mean':>11}{'ICC':>7}{'DEFF':>8}"
                 f"{'n_eff':>8}{'SE x':>7}")
    for a, v in card["algorithms"].items():
        lines.append(f"{a:<12}{v['n_rows']:>7}{v['mean']:>11.4g}"
                     f"{(v['icc'] if v['icc'] is not None else float('nan')):>7.3f}"
                     f"{(v['deff'] if v['deff'] is not None else float('nan')):>8.1f}"
                     f"{(v['n_eff'] if v['n_eff'] is not None else float('nan')):>8.1f}"
                     f"{(v['se_inflation'] if v['se_inflation'] is not None else float('nan')):>7.1f}")
    lines.append("")
    lines.append(f"winner: {card['winner']}   m = {card['m_comparisons']} comparisons")
    lines.append(f"exact-test floor: n >= {card['n_floor_at_m']} units "
                 f"(p_min = {card['p_min_attainable']:.4g}); "
                 f"{'above' if card['units_above_floor'] else 'BELOW'} the floor"
                 + (f", short by {card['units_shortfall']}" if card["units_shortfall"] else ""))
    lines.append("")
    lines.append(f"{'vs':<12}{'diff':>10}{'naive p':>11}{'corr p':>11}{'exact p':>10}"
                 f"{'Holm':>10}{'MDE %':>9}  verdict")
    for r in card["pairs"]:
        mp = "   n/a" if r["mde_units_pct"] is None else f"{r['mde_units_pct']:6.1f}"
        lines.append(f"{r['baseline']:<12}{r['mean_diff']:>10.4g}"
                     f"{r['naive_row_p']:>11.2e}{r['corrected_p']:>11.2e}"
                     f"{r['exact_p']:>10.4f}{r['holm_p']:>10.4f}{mp:>9}  {r['label']}")
    lb = card.get("leaderboard") or {}
    if lb:
        lines.append("")
        lines.append(f"leaderboard: k = {lb['k']}, pairwise floor {lb['pairwise_floor']} units, "
                     f"{lb['n_pairs_resolvable']}/{lb['n_pairs']} pairs resolvable, "
                     f"{lb['n_cliques']} clique(s)")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark card for a long-format results table")
    ap.add_argument("csv", help="CSV with columns algorithm,unit,value")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--boot", type=int, default=0, help="iid-bootstrap checks (0 = off)")
    ap.add_argument("--winner", default=None)
    ap.add_argument("--json", default=None, help="write the card as JSON to this path")
    args = ap.parse_args(argv)
    table = from_csv(args.csv)
    card = benchmark_card(table, alpha=args.alpha, winner=args.winner, n_boot=args.boot)
    print(format_card(card))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(card, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
