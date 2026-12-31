"""Where does the design effect come from? Granularity ladder + variance components.

Three questions, one script:

1. *Ranging residual* (ACL UWB / BLE).  For every measurement row the dataset
   publishes the residual against each anchor (measured range minus true
   range).  Decomposing the residual matrix into row, anchor and interaction
   components shows whether correlation comes from the anchor or from the
   position.  A granularity ladder (anchor / trajectory / trajectory x anchor /
   spatial cell) shows how the design effect behaves under each unit choice.
2. *Position error* (all four datasets).  A simple reference solver produces
   one position error per test query; the same error vector is then clustered
   by every available hierarchy level (building / floor / space / position /
   trajectory / segment) to see which level absorbs the variance.
3. Nested variance shares quantify "why high": the share of total sum of
   squares carried by each level, sequentially from the coarsest.

Run:  python -m evalprotocol.examples.granularity_icc
"""
from __future__ import annotations

import ast
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from evalprotocol.datasets.acl import DEFAULT_DATA_DIR
from evalprotocol.examples.multi_dataset import case_specs
from evalprotocol.variance_components import (granularity_ladder,
                                              nested_variance_shares,
                                              two_way_variance_components)

OUTDIR = os.path.join("output", "evalprotocol_design")
N_BOOT = 200


def _parse_list(raw: str) -> List[float]:
    txt = raw.strip()
    if txt.startswith("["):
        body = txt[1:-1]
    else:
        body = txt
    out = []
    for tok in body.split(","):
        tok = tok.strip().strip("'\"")
        if not tok:
            continue
        if tok.lower() in ("inf", "+inf", "infinity"):
            out.append(float("inf"))
        elif tok.lower() in ("-inf", "-infinity"):
            out.append(float("-inf"))
        elif tok.lower() == "nan":
            out.append(float("nan"))
        else:
            out.append(float(tok))
    return out


def _parse_ids(raw: str) -> List[str]:
    try:
        vals = ast.literal_eval(raw)
        return [str(v) for v in vals]
    except (ValueError, SyntaxError):
        return [t.strip().strip("'\"") for t in raw.strip().strip("[]").split(",")]


# --------------------------------------------------------------------------
# 1. Ranging residual: row x anchor crossed decomposition
# --------------------------------------------------------------------------
def ranging_residual(tech: str, csv_name: str) -> Dict[str, Any]:
    root = Path(DEFAULT_DATA_DIR)
    rows: List[Dict[str, Any]] = []
    with open(root / csv_name, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ids = _parse_ids(r["anchors"])
            meas = _parse_list(r["measured_range"])
            true = _parse_list(r["true_range"])
            if len(ids) != len(meas) or len(meas) != len(true):
                continue
            resid = []
            for m, t in zip(meas, true):
                if math.isfinite(m) and math.isfinite(t):
                    resid.append(m - t)
                else:
                    resid.append(float("nan"))
            rows.append({"traj": r["mess_id"], "x": float(r["ref_x"]),
                         "y": float(r["ref_y"]), "ids": ids, "resid": resid})

    all_anchors = sorted({a for r in rows for a in r["ids"]})
    balanced = [r for r in rows
                if all(math.isfinite(v) for v in r["resid"])]
    # rows where the anchor set equals the full anchor list, in the same order
    bal = []
    for r in balanced:
        if set(r["ids"]) == set(all_anchors):
            order = [r["ids"].index(a) for a in all_anchors]
            bal.append([r["resid"][i] for i in order])
    two_way = two_way_variance_components(bal) if len(bal) >= 2 else {}

    # anchor bias over balanced rows
    anchor_bias = []
    if bal:
        arr = np.asarray(bal, dtype=float)
        for j, a in enumerate(all_anchors):
            col = arr[:, j]
            anchor_bias.append({
                "anchor": a, "n": int(len(col)),
                "mean_residual_m": float(col.mean()),
                "sd_residual_m": float(col.std(ddof=1)) if len(col) > 1 else 0.0,
                "mean_abs_residual_m": float(np.abs(col).mean()),
            })

    # long format for the granularity ladder on |residual|
    vals: List[float] = []
    defs: Dict[str, List[Any]] = {
        "anchor": [], "measurement_position": [],
        "position_x_anchor": [], "spatial_cell_0.5m": [],
        "position_0.1m": []}
    for r in rows:
        for a, v in zip(r["ids"], r["resid"]):
            if not math.isfinite(v):
                continue
            vals.append(abs(v))
            defs["anchor"].append(a)
            defs["measurement_position"].append(r["traj"])
            defs["position_x_anchor"].append((r["traj"], a))
            defs["spatial_cell_0.5m"].append(
                (round(r["x"] * 2) / 2, round(r["y"] * 2) / 2))
            defs["position_0.1m"].append((round(r["x"], 1), round(r["y"], 1)))
    ladder = granularity_ladder(vals, list(defs.items()), n_boot=N_BOOT)

    return {
        "technology": tech,
        "n_rows": len(rows),
        "n_rows_balanced": len(bal),
        "n_anchors": len(all_anchors),
        "n_positions": len({r["traj"] for r in rows}),
        "n_measurement_pairs": len(vals),
        "two_way": two_way,
        "anchor_bias": anchor_bias,
        "granularity": ladder,
    }


# --------------------------------------------------------------------------
# 2. Position error: reference solvers + granularity / nested decomposition
# --------------------------------------------------------------------------
def _solve_range_ls(anchors, ranges) -> Tuple[float, float]:
    from scipy.optimize import least_squares

    a = np.asarray(anchors, dtype=float)
    r = np.asarray(ranges, dtype=float)
    good = np.isfinite(r)
    if int(good.sum()) < 3:
        return float(a[:, 0].mean()), float(a[:, 1].mean())
    a, r = a[good], r[good]
    res = least_squares(
        lambda p: np.hypot(p[0] - a[:, 0], p[1] - a[:, 1]) - r,
        a.mean(axis=0), loss="linear", max_nfev=40)
    return float(res.x[0]), float(res.x[1])


def _knn_predict(library, queries, k: int = 5):
    L = np.asarray([r for r, _ in library], dtype=float)
    XY = np.asarray([xy for _, xy in library], dtype=float)
    Q = np.asarray(queries, dtype=float)
    d2 = ((Q[:, None, :] - L[None, :, :]) ** 2).sum(axis=2)
    kk = min(k, len(XY))
    idx = np.argsort(d2, axis=1)[:, :kk]
    return XY[idx].mean(axis=1)


def _instances_with_errors(name: str, cfg, factory) -> Dict[str, Any]:
    """One abs position error per valid query row, with hierarchy ids.

    ACL groups (``mess_id``) are static measurement positions measured
    repeatedly over time, so their within-group order is time order; a
    consecutive block of ten rows is a crude "time block" sub-unit.
    Fingerprinting sets nest building -> floor -> space -> position.
    """
    errs: List[float] = []
    ids: Dict[str, List[Any]] = {
        "position": [], "block10": [], "building": [], "floor": [],
        "space": [], "pos_fine": []}
    solver = "scipy.optimize.least_squares(loss='linear')" \
        if name.startswith("acl") else "k-nearest-neighbour regression (k=5)"
    for split, (start, count) in cfg.splits.items():
        for seed in range(start, start + count):
            inst = factory(seed, split)
            if name.startswith("acl"):
                pts = inst.inputs["points"]
                preds = [_solve_range_ls(a, r) for a, r in pts]
            else:
                preds = _knn_predict(inst.inputs["library"],
                                     inst.inputs["queries"], k=5)
            for i, (pred, truth) in enumerate(zip(preds, inst.truth)):
                if not inst.valid[i]:
                    continue
                ex = math.hypot(pred[0] - truth[0], pred[1] - truth[1])
                errs.append(ex)
                tx, ty = float(truth[0]), float(truth[1])
                ids["pos_fine"].append((round(tx, 1), round(ty, 1)))
                if name.startswith("acl"):
                    pid = inst.meta.get("trajectory", f"T{seed:02d}")
                    ids["position"].append(pid)
                    ids["block10"].append((pid, i // 10))
                elif name == "uji":
                    ids["building"].append(inst.meta.get("building"))
                    ids["floor"].append((inst.meta.get("building"),
                                         inst.meta.get("floor")))
                    ids["space"].append(inst.meta.get("group"))
                    ids["position"].append(inst.meta.get("group"))
                else:
                    ids["position"].append(inst.meta.get("group"))
    return {"errors": errs, "ids": ids, "solver": solver,
            "n_rows": len(errs)}


def position_error_block(name: str, cfg, factory) -> Dict[str, Any]:
    data = _instances_with_errors(name, cfg, factory)
    errs, ids = data["errors"], data["ids"]
    if name.startswith("acl"):
        ladder_defs = [("measurement_position", ids["position"]),
                       ("block10_within_position", ids["block10"])]
        nested = [("measurement_position", ids["position"]),
                  ("block10_within_position", ids["block10"])]
    elif name == "uji":
        ladder_defs = [("building", ids["building"]),
                       ("floor", ids["floor"]),
                       ("space", ids["space"]),
                       ("position_0.1m", ids["pos_fine"])]
        nested = [("building", ids["building"]),
                  ("floor", ids["floor"]),
                  ("space", ids["space"]),
                  ("position_within_space", ids["pos_fine"])]
    else:
        ladder_defs = [("zone", ids["position"]),
                       ("position_0.1m", ids["pos_fine"])]
        nested = [("zone", ids["position"]),
                  ("position_within_zone", ids["pos_fine"])]
    return {
        "dataset": name, "solver": data["solver"], "n_rows": data["n_rows"],
        "mean_abs_error_m": float(np.mean(errs)) if errs else None,
        "granularity": granularity_ladder(errs, ladder_defs, n_boot=N_BOOT,
                                          seed=1000 + len(errs)),
        "nested": nested_variance_shares(errs, nested),
    }


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    out: Dict[str, Any] = {"ranging_residual": {}, "position_error": {}}

    for tech, fname in (("uwb", "uwb.csv"), ("ble", "ble.csv")):
        blk = ranging_residual(tech, fname)
        out["ranging_residual"][tech] = blk
        tw = blk["two_way"]
        print(f"[ranging {tech}] rows={blk['n_rows']} balanced={blk['n_rows_balanced']} "
              f"anchors={blk['n_anchors']} "
              f"shares row={tw.get('share_row', 0):.2f} "
              f"anchor={tw.get('share_anchor', 0):.2f} "
              f"resid={tw.get('share_resid', 0):.2f}")
        for g in blk["granularity"]:
            ci = (f" [{g['icc_lo']:.2f},{g['icc_hi']:.2f}]"
                  if "icc_lo" in g else "")
            print(f"    unit={g['unit']:20s} k={g['n_clusters']:5d} "
                  f"icc={g['icc']:.3f}{ci} deff={g['deff']:6.1f} "
                  f"neff={g['n_eff']:7.1f}")

    for name, cfg, factory, _algos, _extra in case_specs():
        blk = position_error_block(name, cfg, factory)
        out["position_error"][name] = blk
        print(f"[position {name}] n={blk['n_rows']} mean_err={blk['mean_abs_error_m']:.3f} m")
        for g in blk["granularity"]:
            ci = (f" [{g['icc_lo']:.2f},{g['icc_hi']:.2f}]"
                  if "icc_lo" in g else "")
            print(f"    unit={g['unit']:24s} k={g['n_clusters']:5d} "
                  f"icc={g['icc']:.3f}{ci} deff={g['deff']:6.1f} "
                  f"neff={g['n_eff']:7.1f}")
        for lv in blk["nested"]["levels"]:
            print(f"    nested {lv['level']:32s} share={lv['share']:.3f}")
        print(f"    nested within-unit residual share={blk['nested']['residual_share']:.3f}")

    with open(os.path.join(OUTDIR, "granularity_icc.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=str)
    print("wrote", os.path.join(OUTDIR, "granularity_icc.json"))


if __name__ == "__main__":
    main()
