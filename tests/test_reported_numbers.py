"""Guard against transcription slips between the stored JSON and the prose.

The claim "every number can be recomputed from the released results" fails
the moment a quoted range or point estimate drifts from the JSON, so this
file recomputes the headline quantities and checks that README, the figure
captions and the positioning draft say the same thing.  Four real slips
(n_eff upper bound ignoring the RANSAC cell, UJI building/floor ICC, the
public-track cell count, the abstract word count) are pinned here.
"""

import json
import os
import statistics as st

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGN = os.path.join(ROOT, "output", "evalprotocol_design", "design_effect.json")
PUBLIC = os.path.join(ROOT, "output", "evalprotocol_design_public", "design_effect.json")
GRAN = os.path.join(ROOT, "output", "evalprotocol_design", "granularity_icc.json")


def _read(*candidates):
    for rel in candidates:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                return fh.read()
    return None


def _load(path):
    if not os.path.exists(path):
        pytest.skip(f"{os.path.basename(path)} not generated in this checkout")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _cells(study):
    out = []
    for c in study["cases"]:
        for algo, v in c["algorithms"].items():
            ab = v.get("abs")
            if ab:
                out.append((c["dataset"], algo, ab["n_eff"], ab["icc"], ab["deff"]))
    return out


def _flat(text):
    """Collapse line wrapping so tokens split across lines still match."""
    return " ".join(text.split()) if text is not None else None


README = _flat(_read("evalprotocol-release/README.md", "README.md"))
CAPTIONS = _flat(_read("evalprotocol-release/docs/figures/README.md",
                       "docs/figures/README.md"))


def test_author_track_n_eff_range_includes_the_ransac_exception():
    study = _load(DESIGN)
    cells = _cells(study)
    lo = min(x[2] for x in cells)
    hi = max(x[2] for x in cells)
    assert len(cells) == 32
    # the maximum is an exception cell, not the UJI winner (86.3)
    assert hi == pytest.approx(414.5, abs=0.1)
    assert f"{lo:.1f}-{hi:.1f}" == "7.1-414.5"
    assert study["summary"]["n_eff_range"] == pytest.approx([lo, hi])
    outlier = max(cells, key=lambda x: x[2])
    assert outlier[0] == "acl_ble" and outlier[1] == "RANSAC"
    assert outlier[3] < 0.05  # ICC 0.015
    rest = [x[2] for x in cells if x is not outlier]
    assert f"{min(rest):.1f}-{max(rest):.1f}" == "7.1-86.3"

    if README is None:
        pytest.skip("no README in this checkout")
    assert "7.1-414.5 independent units" in README
    assert "7.1-86.3" in README
    assert "RANSAC on ACL BLE" in README
    # the old, fabricated upper bound must not survive anywhere
    assert "7.1-86.3 independent units" not in README
    if CAPTIONS is not None:
        assert "7.1-414.5" in CAPTIONS
        assert "RANSAC on ACL BLE" in CAPTIONS
        assert "7-86 independent" not in CAPTIONS


def test_public_track_cells_and_pairs():
    study = _load(PUBLIC)
    cells = _cells(study)
    assert len(cells) == 20           # 4 data sets x 5 reference implementations
    assert study["summary"]["n_pairs"] == 16
    ne = [x[2] for x in cells]
    assert f"{min(ne):.1f}-{max(ne):.1f}" == "8.9-86.3"
    if CAPTIONS is not None:
        assert "20 public-track cells" in CAPTIONS
        assert "16 public-track cells" not in CAPTIONS


def test_uji_building_and_floor_icc_match_json():
    gran = _load(GRAN)
    rungs = {g["unit"]: g for g in gran["position_error"]["uji"]["granularity"]}
    b, f = rungs["building"], rungs["floor"]
    assert b["icc"] == pytest.approx(0.166, abs=0.002)
    assert f["icc"] == pytest.approx(0.149, abs=0.002)
    assert b["n_clusters"] == 3 and f["n_clusters"] == 13
    token_b = f"building {b['icc']:.2f} [{b['icc_lo']:.2f}, {b['icc_hi']:.2f}]"
    token_f = f"floor {f['icc']:.2f} [{f['icc_lo']:.2f}, {f['icc_hi']:.2f}]"
    if README is not None:
        assert token_b in README
        assert token_f in README
        assert "building 0.09" not in README
        assert "floor 0.08" not in README
    if CAPTIONS is not None:
        assert "0.17 and 0.15" in CAPTIONS
        assert "0.09-0.17" not in CAPTIONS


def test_positioning_abstract_matches_its_word_count_and_n_eff():
    pos_raw = _read("output/tim_draft/positioning.md")
    if pos_raw is None:
        pytest.skip("positioning draft lives only in the main checkout")
    pos = _flat(pos_raw)
    lines = pos_raw.splitlines()
    i = next(i for i, l in enumerate(lines) if l.startswith("## Abstract"))
    j = next(j for j in range(i + 1, len(lines)) if lines[j].startswith("## "))
    words = len(" ".join(lines[i + 1:j]).split())
    assert f"{words} words" in lines[i], lines[i]
    assert "7.1-414.5" in pos
    assert "7-86 independent" not in pos


def test_quoted_ladders_match_the_claim_diagnosis_counts():
    diag = _load(os.path.join(ROOT, "output", "evalprotocol_design",
                              "claim_diagnosis.json"))
    assert diag["author"]["counts"] == {
        "supported": 0, "pseudo_replicated": 4,
        "resolution_limited": 8, "unresolved": 16}
    assert diag["public"]["counts"] == {
        "supported": 0, "pseudo_replicated": 5,
        "resolution_limited": 5, "unresolved": 6}
    if README is not None:
        assert "0 / 5 / 5 / 6" in README
        assert "0 supported, 4" in README


def test_headline_table_runs():
    from evalprotocol.examples import headline_numbers

    text = headline_numbers.format_table()
    assert "author track" in text and "public track" in text
    assert "414.5" in text and "20 cells" in text
