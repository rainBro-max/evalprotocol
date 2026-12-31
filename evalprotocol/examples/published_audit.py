"""Audit of published comparison claims on UJIIndoorLoc.

Three questions are answered from the curated corpus
(``evalprotocol.audit_corpus``) plus one run of the protocol on the same
data set:

1. Reporting practice  -- do the papers report a test, a dispersion or a
   confidence interval for their headline comparison?
2. Comparability      -- how far apart are published values for the *same*
   method on the *same* data set, and how large are the partitions the
   papers actually used?
3. Claim vs spread    -- is a claimed improvement larger than the
   cross-paper discrepancy of the baseline it is measured against?
4. Noise floor        -- using the paired-difference dispersion measured on
   UJIIndoorLoc under the protocol, what effect size needs how many paired
   instances to reach 80% power?

Run:  python -m evalprotocol.examples.published_audit
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Any, Dict, List

from evalprotocol import EvaluationProtocol, ProtocolConfig, audit_corpus
from evalprotocol.datasets import load_uji, uji_instance_factory, uji_splits
from evalprotocol.examples.acl_real import score
from evalprotocol.examples.multi_dataset import FP_ALGOS

OUTDIR = os.path.join("output", "evalprotocol_audit")


# ---------------------------------------------------------------------------
def reporting_practices() -> Dict[str, Any]:
    papers = audit_corpus.PAPERS
    n = len(papers)
    splits = sorted({p["split"] for p in papers})
    return {
        "n_papers": n,
        "n_values": len(audit_corpus.rows(include_subsets=True)),
        "papers_reporting_test": sum(p["reports_test"] for p in papers),
        "papers_reporting_dispersion": sum(p["reports_dispersion"] for p in papers),
        "papers_reporting_ci": 0,
        "distinct_partitions": splits,
        "n_distinct_partitions": len(splits),
        "papers_with_own_method": sum(1 for p in papers if p["own_method"]),
    }


# ---------------------------------------------------------------------------
def cross_paper_dispersion() -> Dict[str, Any]:
    rows = audit_corpus.rows(include_subsets=False)
    by_method: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if r["dimension"] != "2D":
            continue
        by_method.setdefault(r["method"], []).append(r)
    out = {}
    for method, rs in sorted(by_method.items()):
        if len({r["paper"] for r in rs}) < 2:
            continue
        vals = [r["value"] for r in rs]
        lo, hi = min(vals), max(vals)
        out[method] = {
            "n_papers": len({r["paper"] for r in rs}),
            "min": lo, "max": hi,
            "ratio": round(hi / lo, 2),
            "spread_pct_of_min": round((hi - lo) / lo * 100, 1),
            "values": [{"paper": r["paper"], "label": r["label"],
                        "value": r["value"], "table": r["table"]} for r in rs],
        }
    return out


# ---------------------------------------------------------------------------
def claim_vs_spread(dispersion: Dict[str, Any]) -> Dict[str, Any]:
    claims, excluded = [], []
    for p in audit_corpus.PAPERS:
        own = [r for r in p["rows"] if r["own"]]
        base = [r for r in p["rows"] if not r["own"]]
        if not own or not base:
            continue
        own_v = min(r["value"] for r in own)
        designated = [r for r in base if "baseline" in r["label"].lower()]
        ref = designated[0] if designated else min(base, key=lambda r: r["value"])
        best_base = min(r["value"] for r in base)
        impr = (best_base - own_v) / best_base * 100.0
        d = dispersion.get(ref["method"])
        rec = {
            "paper": p["id"],
            "own": own_v,
            "reference_baseline": ref["value"],
            "reference_label": ref["label"],
            "best_baseline_in_table": best_base,
            "beats_best_listed_baseline": bool(own_v < best_base),
            "claimed_improvement_pct": round(impr, 1),
            "baseline_cross_paper_ratio": d["ratio"] if d else None,
        }
        (excluded if p["subset"] else claims).append(rec)
    ratios = [c["baseline_cross_paper_ratio"] for c in claims
              if c["baseline_cross_paper_ratio"]]
    return {"claims": claims,
            "excluded_subsets": excluded,
            "median_claimed_improvement_pct":
                sorted(c["claimed_improvement_pct"] for c in claims)[len(claims) // 2],
            "median_baseline_ratio": sorted(ratios)[len(ratios) // 2] if ratios else None}


# ---------------------------------------------------------------------------
def ranking_reversals() -> Dict[str, Any]:
    """Pairs of methods reported by >= 2 papers whose relative order flips."""
    rows = [r for r in audit_corpus.rows(include_subsets=False)
            if r["dimension"] == "2D"]
    per_paper: Dict[str, Dict[str, float]] = {}
    for r in rows:
        per_paper.setdefault(r["paper"], {})[r["method"]] = r["value"]
    pairs = {}
    papers = sorted(per_paper)
    for i, a in enumerate(papers):
        for b in papers[i + 1:]:
            common = sorted(set(per_paper[a]) & set(per_paper[b]))
            for x in common:
                for y in common:
                    if x >= y:
                        continue
                    sa = per_paper[a][x] - per_paper[a][y]
                    sb = per_paper[b][x] - per_paper[b][y]
                    if sa * sb < 0:
                        key = f"{x} vs {y}"
                        pairs.setdefault(key, {
                            "comparisons": [], }).setdefault(
                                "comparisons", []).append(
                            {"papers": [a, b],
                             "values": {a: {x: per_paper[a][x], y: per_paper[a][y]},
                                        b: {x: per_paper[b][x], y: per_paper[b][y]}}})
    return {"n_reversed_pairs": len(pairs), "pairs": pairs}


# ---------------------------------------------------------------------------
def _power(sd: float, n: int, delta: float, reps: int = 400,
           seed: int = 0) -> float:
    from scipy.stats import wilcoxon

    rng = random.Random(seed)
    hits = 0
    for _ in range(reps):
        d = [rng.gauss(delta, sd) for _ in range(n)]
        try:
            _, p = wilcoxon(d, method="exact" if n <= 25 else "approx")
        except ValueError:
            p = 1.0
        hits += int(p < 0.05 and sum(d) / n > 0)
    return hits / reps


def _mde(sd: float, n: int) -> float:
    lo, hi = 0.0, 6.0 * sd / math.sqrt(n)
    while _power(sd, n, hi) < 0.8 and hi < 50 * sd:
        hi *= 2.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _power(sd, n, mid) >= 0.8:
            hi = mid
        else:
            lo = mid
    return hi


def noise_floor() -> Dict[str, Any]:
    """Paired-difference dispersion on UJIIndoorLoc under the protocol."""
    data = load_uji()
    keys, split_of = uji_splits(data)
    n = len(keys)
    cfg = ProtocolConfig(
        splits={"dev": [0, n // 3], "validation": [n // 3, n // 3],
                "test": [2 * (n // 3), n - 2 * (n // 3)]},
        restarts=1, budget=10000, budget_tolerance=1.05, alpha=0.05,
        metric="rmse", isolate=True, description="UJI noise floor")
    proto = EvaluationProtocol(cfg, uji_instance_factory(data, keys, split_of),
                               score)
    res = {name: proto.evaluate(name, fn, "test")
           for name, fn in FP_ALGOS.items()}

    def per_seed(r):
        return {s: sum(sc["rmse"] for sc in r.by_seed[s]) / len(r.by_seed[s])
                for s in r.by_seed}

    means = {name: sum(per_seed(r).values()) / len(per_seed(r))
             for name, r in res.items()}
    winner = min(means, key=means.get)
    w = per_seed(res[winner])
    out = {"n_test_instances": len(w), "winner": winner,
           "winner_mean": means[winner], "comparisons": {}}
    for name in res:
        if name == winner:
            continue
        b = per_seed(res[name])
        keys_ = sorted(set(w) & set(b))
        d = [w[s] - b[s] for s in keys_]
        sd = math.sqrt(sum((x - sum(d) / len(d)) ** 2 for x in d) / (len(d) - 1))
        out["comparisons"][name] = {
            "mean_diff": sum(d) / len(d),
            "sd_paired_diff": sd,
            "sd_over_mean": sd / means[winner],
            "mde_80_n7": _mde(sd, 7),
            "mde_80_n21": _mde(sd, 21),
            "mde_80_n65": _mde(sd, 65),
        }
    # pooled dispersion across baselines
    sds = [v["sd_paired_diff"] for v in out["comparisons"].values()]
    sd_pooled = math.sqrt(sum(s * s for s in sds) / len(sds))
    out["sd_pooled"] = sd_pooled
    out["relative_mde"] = {
        str(n_): _mde(sd_pooled, n_) / means[winner] * 100.0
        for n_ in (7, 14, 21, 42, 65)}
    # smallest n that supports a 20 % improvement at 80 % power
    target = 0.20 * means[winner]
    n_req = None
    for n_ in range(7, 400):
        if _mde(sd_pooled, n_) <= target:
            n_req = n_
            break
    out["n_required_for_20pct_improvement"] = n_req
    return out


# ---------------------------------------------------------------------------
def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    rep = reporting_practices()
    disp = cross_paper_dispersion()
    claims = claim_vs_spread(disp)
    rev = ranking_reversals()
    floor = noise_floor()
    out = {"corpus_query": audit_corpus.CORPUS_QUERY,
           "reporting": rep, "dispersion": disp, "claims": claims,
           "reversals": rev, "noise_floor": floor}
    with open(os.path.join(OUTDIR, "audit.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    print("== reporting ==")
    print(f"  papers={rep['n_papers']} values={rep['n_values']} "
          f"tests={rep['papers_reporting_test']} "
          f"dispersion={rep['papers_reporting_dispersion']} "
          f"partitions={rep['n_distinct_partitions']}")
    print("== cross-paper dispersion (same method, 2-D mean error) ==")
    for m, d in disp.items():
        print(f"  {m:10s} min={d['min']:.2f} max={d['max']:.2f} "
              f"ratio={d['ratio']} spread={d['spread_pct_of_min']}%")
    print("== claimed improvement vs baseline spread ==")
    for c in claims["claims"]:
        print(f"  {c['paper']:16s} best_baseline={c['best_baseline_in_table']:.2f} "
              f"-> own={c['own']:.2f} ({c['claimed_improvement_pct']}%) "
              f"beats_best={c['beats_best_listed_baseline']} "
              f"baseline_ratio={c['baseline_cross_paper_ratio']}")
    for c in claims["excluded_subsets"]:
        print(f"  (subset) {c['paper']:14s} {c['reference_label']} "
              f"{c['reference_baseline']:.2f} -> {c['own']:.2f} "
              f"({c['claimed_improvement_pct']}%)")
    print(f"  median claim={claims['median_claimed_improvement_pct']}% "
          f"median baseline ratio={claims['median_baseline_ratio']}")
    print("== ranking reversals ==")
    print(f"  reversed pairs: {rev['n_reversed_pairs']} -> "
          f"{list(rev['pairs'])}")
    print("== noise floor (protocol run on UJIIndoorLoc) ==")
    print(f"  n_test={floor['n_test_instances']} winner={floor['winner']} "
          f"mean={floor['winner_mean']:.3f} sd_pooled={floor['sd_pooled']:.3f}")
    print(f"  relative MDE (%) by n: {floor['relative_mde']}")
    print(f"  n for 20% improvement: {floor['n_required_for_20pct_improvement']}")
    print(f"artifacts: {OUTDIR}/audit.json")


if __name__ == "__main__":
    main()
