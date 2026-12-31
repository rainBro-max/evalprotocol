"""Attribute every claimed significance to a failure mode.

Reads the result JSON of the design-effect study (author track and public
track) and labels each winner-vs-baseline comparison as

    supported / pseudo_replicated / resolution_limited / unresolved

using :mod:`evalprotocol.diagnose`.  Writes the attribution with, per data set,
the number of independent units, the boundary ``min_pairs(alpha, m)`` and the
shortfall in units.

Run:  python -m evalprotocol.examples.claim_diagnosis
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from evalprotocol.diagnose import LABELS, diagnose_study

OUTDIR = os.path.join("output", "evalprotocol_design")
OUTDIR_PUBLIC = os.path.join("output", "evalprotocol_design_public")


def _show(title: str, res: Dict[str, Any]) -> None:
    print(f"== {title}: {res['n_pairs']} pairs ==")
    print("   counts:", {k: res["counts"][k] for k in LABELS})
    for ds, b in res["by_dataset"].items():
        print(f"   {ds:9s} units={b['n_units']:3d} pairs={b['n_pairs']} "
              f"min_units={b['min_units_for_resolution']:2d} "
              f"shortfall={b['units_shortfall']} "
              f"resolvability={b['resolvability_fraction']:.2f} "
              f"{b['counts']}")


def main() -> None:
    out: Dict[str, Any] = {}
    for track, path in (("author", os.path.join(OUTDIR, "design_effect.json")),
                        ("public", os.path.join(OUTDIR_PUBLIC, "design_effect.json"))):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            study = json.load(fh)
        res = diagnose_study(study)
        res["track"] = track
        out[track] = res
        _show(track, res)
        for case in res["cases"]:
            for p in case["pairs"]:
                if p["label"] != "unresolved":
                    imp = p.get("improvement_pct")
                    imp_s = f"{imp:5.1f}%" if isinstance(imp, (int, float)) else "  n/a"
                    print(f"      {case['dataset']:9s} {p['baseline']:9s} "
                          f"imp={imp_s} {p['label']:19s} "
                          f"naive={p['naive_p']:.2g} corr={p['corrected_p']:.3g} "
                          f"t_holm={p['paired_t_p_holm']:.3g} "
                          f"prot_holm={p['protocol_p_holm']:.3g}")

    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, "claim_diagnosis.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=str)
    print("wrote", path)


if __name__ == "__main__":
    main()
