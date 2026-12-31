"""Cross-domain check: does the diagnostic survive outside indoor localisation?

UCI HAR (30 subjects, 2,947 test windows, 561 features, 6 activities) is a
classification benchmark, not a localisation one.  Its rows are windows and
its independent units are the 30 subjects.  Eight standard scikit-learn
classifiers are trained on the released training split and scored on the
released test split; the protocol's design-effect and resolution machinery is
then applied unchanged:

* per-row correctness (0/1) grouped by subject -> ICC(1), Kish DEFF, n_eff,
  SE inflation, iid-bootstrap coverage check;
* per-subject accuracy -> paired exact Wilcoxon + Holm against the best
  classifier, with the naive row-level Welch p beside it;
* leaderboard resolution on the eight classifiers across 30 subjects.

Run:  python -m evalprotocol.examples.cross_domain
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np

from evalprotocol import design_effect as de
from evalprotocol.datasets import har
from evalprotocol.diagnose import classify_claim
from evalprotocol.inference import holm_adjust, wilcoxon_signed_rank
from evalprotocol.power import mde_paired
from evalprotocol.ranking import resolution_report
from evalprotocol.theory import min_pairs

OUTDIR = os.path.join("output", "evalprotocol_design")
OUTFILE = os.path.join(OUTDIR, "cross_domain.json")


def _models() -> Dict[str, object]:
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    return {
        "LOGREG": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "LSVC": make_pipeline(StandardScaler(), LinearSVC(dual="auto", max_iter=5000)),
        "RF": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
        "ET": ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=-1),
        "HGB": HistGradientBoostingClassifier(max_iter=200, random_state=0),
        "KNN5": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "GNB": GaussianNB(),
        "CENTROID": make_pipeline(StandardScaler(), NearestCentroid()),
    }


def main() -> Dict:
    t0 = time.time()
    os.makedirs(OUTDIR, exist_ok=True)
    (Xtr, ytr, _), (Xte, yte, ste) = har.splits()
    subjects = sorted(set(int(s) for s in ste))
    n_units = len(subjects)
    n_rows = len(yte)

    rows: Dict[str, np.ndarray] = {}
    unit_acc: Dict[str, List[float]] = {}
    unit_corr: Dict[str, List[List[float]]] = {}
    for name, model in _models().items():
        t = time.time()
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        # the card is written for error metrics (lower is better): a row that
        # is classified correctly contributes error 0, a wrong one error 1
        err = 1.0 - (pred == yte).astype(float)
        rows[name] = err
        unit_corr[name] = [[float(x) for x in err[ste == s]] for s in subjects]
        unit_acc[name] = [float(err[ste == s].mean()) for s in subjects]   # per-subject error rate
        print(f"  {name:8s} acc={1.0 - err.mean():.4f}  ({time.time()-t:.1f}s)")

    winner = min(unit_acc, key=lambda a: float(np.mean(unit_acc[a])))
    algos: Dict[str, Dict] = {}
    for name in unit_acc:
        st = de.cluster_stats(unit_corr[name])
        bc = de.bootstrap_check(unit_corr[name], n_boot=1000, seed=0)
        algos[name] = {
            "accuracy": float(1.0 - rows[name].mean()),
            "error_rate": float(rows[name].mean()),
            "unit_accuracy_mean": float(np.mean(unit_acc[name])),
            "unit_accuracy_sd": float(np.std(unit_acc[name], ddof=1)),
            "cluster": st,
            "bootstrap": {k: bc.get(k) for k in (
                "sd_iid", "sd_cluster", "sd_ratio_iid_over_cluster", "theory_ratio",
                "deff", "coverage_iid", "coverage_cluster", "n_clusters", "n_rows")},
        }

    # paired comparisons: winner vs each baseline on the 30 subject accuracies
    baselines = [a for a in unit_acc if a != winner]
    m = len(baselines)
    raw = []
    for b in baselines:
        w = wilcoxon_signed_rank(unit_acc[winner], unit_acc[b])
        wtest = de.welch_row_test(rows[winner], rows[b])
        deff = max(algos[winner]["cluster"]["deff"], algos[b]["cluster"]["deff"])
        corr = de.welch_deff_corrected(rows[winner], rows[b], deff, n_units)
        diff = [x - y for x, y in zip(unit_acc[winner], unit_acc[b])]
        sd_diff = float(np.std(diff, ddof=1))
        mde = mde_paired(sd_diff, n_units, alpha=0.05 / m)
        raw.append({"baseline": b, "exact_p": float(w[1]),
                    "naive_row_p": float(wtest["p"]),
                    "corrected_p": float(corr["p_corrected"]),
                    "improvement_pct": float(wtest["improvement_pct"]),
                    "mean_diff": float(np.mean(diff)),
                    "sd_diff": sd_diff,
                    "mde_units": mde,
                    "mde_units_pct": 100.0 * mde / float(np.mean(unit_acc[b]))})
    adj = holm_adjust([r["exact_p"] for r in raw])
    for r, p in zip(raw, adj):
        r["holm_p"] = float(p)
        r["significant"] = bool(p < 0.05)
        r["label"] = classify_claim(r["naive_row_p"], r["corrected_p"], None,
                                    r["holm_p"])["label"]

    floor = int(min_pairs(0.05, m))
    scores = {a: unit_acc[a] for a in unit_acc}
    board = resolution_report(scores, n_boot=2000, seed=0)

    out = {
        "dataset": "uci_har",
        "n_units": n_units,
        "n_rows": n_rows,
        "n_features": int(Xte.shape[1]),
        "n_train": int(Xtr.shape[0]),
        "winner": winner,
        "algorithms": algos,
        "pairs": raw,
        "m_comparisons": m,
        "n_floor_at_m": floor,
        "units_above_floor": bool(n_units >= floor),
        "leaderboard": {k: board[k] for k in (
            "n_units", "n_algorithms", "n_pairs", "n_min_for_any_pair",
            "can_resolve_any_pair", "n_pairs_resolvable", "n_cliques",
            "n_adjacent_resolvable", "critical_difference", "mean_rank",
            "order", "cliques", "rank1_confidence", "stability", "friedman")},
        "seconds": round(time.time() - t0, 1),
    }
    with open(OUTFILE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"winner {winner}: acc {out['algorithms'][winner]['accuracy']:.4f}, "
          f"G={n_units}, rows={n_rows}, floor={floor}")
    for a, v in algos.items():
        c = v["cluster"]
        print(f"  {a:8s} acc={v['accuracy']:.4f} ICC={c['icc']:.3f} DEFF={c['deff']:6.1f} "
              f"n_eff={c['n_eff']:6.1f} SE x{c['se_inflation']:.1f} "
              f"cov_iid={v['bootstrap']['coverage_iid']:.2f}")
    for r in raw:
        print(f"  vs {r['baseline']:8s} err {r['mean_diff']*100:+6.2f} pp  "
              f"naive p={r['naive_row_p']:.2e}  corr p={r['corrected_p']:.2e}  "
              f"exact p={r['exact_p']:.4f}  holm={r['holm_p']:.4f}  "
              f"mde={r['mde_units_pct']:.1f}%  {'SIG' if r['significant'] else 'ns'}  {r['label']}")
    print(f"leaderboard: {board['n_pairs_resolvable']}/{board['n_pairs']} resolvable, "
          f"floor={board['n_min_for_any_pair']}, cliques={board['n_cliques']}, "
          f"rank1={board['rank1_confidence']:.2f}")
    return out


if __name__ == "__main__":
    main()
