"""Second, solver-independent counterexample to a single DEFF per data set.

RANSAC on ACL BLE shows that a processing chain can erase the spatial
correlation (ICC 0.015) that every other solver inherits.  That is one cell,
so this script builds a second chain from scratch: ordinary least squares,
then drop the single anchor with the largest residual and re-solve.  Same
rows, same positions, one surgical rejection rule -- if the design effect is
a property of the data set alone, ICC must not move.

Outputs ``output/evalprotocol_design/filter_effect.json``.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List

import numpy as np

from evalprotocol.datasets import load_acl, load_acl_ble
from evalprotocol.datasets.acl import acl_instance_factory
from evalprotocol.design_effect import cluster_stats

OUT = os.path.join("output", "evalprotocol_design", "filter_effect.json")
TEST_SEEDS = range(13, 20)          # the seven test positions of SPLIT_OF
SPLIT_OF = {**{s: "dev" for s in range(1, 7)},
            **{s: "validation" for s in range(7, 13)},
            **{s: "test" for s in range(13, 20)}}
FLAT_TOL = 1e-9


def _solve(anchors: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    from scipy.optimize import least_squares

    x0 = anchors.mean(axis=0)

    def resid(p):
        return np.hypot(p[0] - anchors[:, 0], p[1] - anchors[:, 1]) - ranges

    res = least_squares(resid, x0, method="trf", loss="linear", max_nfev=60)
    return res.x


def _run_one(name: str) -> Dict[str, Any]:
    data = load_acl() if name == "acl_uwb" else load_acl_ble()
    factory = acl_instance_factory(data, SPLIT_OF)
    groups = {"plain": {}, "drop_worst": {}}
    n_rows = 0
    for seed in TEST_SEEDS:
        inst = factory(seed, "test")
        pid = inst.meta["trajectory"]
        g_plain: List[float] = []
        g_drop: List[float] = []
        for (anchors, ranges), truth, ok in zip(inst.inputs["points"],
                                                inst.truth, inst.valid):
            if not ok:
                continue
            a = np.asarray(anchors, dtype=float)
            r = np.asarray(ranges, dtype=float)
            good = np.isfinite(r) & np.isfinite(a).all(axis=1)
            a, r = a[good], r[good]
            if len(a) < 4:
                continue
            p1 = _solve(a, r)
            e1 = float(math.hypot(p1[0] - truth[0], p1[1] - truth[1]))
            resid = np.abs(np.hypot(p1[0] - a[:, 0], p1[1] - a[:, 1]) - r)
            keep = np.ones(len(a), dtype=bool)
            keep[int(np.argmax(resid))] = False
            p2 = _solve(a[keep], r[keep])
            e2 = float(math.hypot(p2[0] - truth[0], p2[1] - truth[1]))
            g_plain.append(e1)
            g_drop.append(e2)
            n_rows += 1
        groups["plain"][pid] = g_plain
        groups["drop_worst"][pid] = g_drop

    out: Dict[str, Any] = {"dataset": name, "n_test_positions": len(TEST_SEEDS),
                           "n_rows": n_rows, "variants": {}}
    for tag, g in groups.items():
        st = cluster_stats([g[k] for k in sorted(g) if g[k]]) or {}
        allerr = [e for v in g.values() for e in v]
        out["variants"][tag] = {
            "icc": st.get("icc"), "deff": st.get("deff"),
            "n_eff": st.get("n_eff"), "se_inflation": st.get("se_inflation"),
            "mean_abs_error_m": float(np.mean(allerr)) if allerr else None,
            "median_abs_error_m": float(np.median(allerr)) if allerr else None,
        }
    return out


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    results = [_run_one(n) for n in ("acl_uwb", "acl_ble")]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"cases": results}, fh, indent=1)
        fh.write("\n")
    for r in results:
        p = r["variants"]["plain"]
        d = r["variants"]["drop_worst"]
        print(f"[{r['dataset']}] rows={r['n_rows']} "
              f"ICC plain={p['icc']:.3f} deff={p['deff']:.1f} "
              f"-> drop-worst ICC={d['icc']:.3f} deff={d['deff']:.1f} "
              f"(mean err {p['mean_abs_error_m']:.2f} -> "
              f"{d['mean_abs_error_m']:.2f} m)")


if __name__ == "__main__":
    main()
