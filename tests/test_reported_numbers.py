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


def test_packaging_points_at_the_new_paper_not_the_superseded_one():
    if README is None:
        pytest.skip("no README in this checkout")
    assert "docs/positioning.md" in README
    assert "placeholder author" not in README.lower()
    assert "superseded" in README

    pos_raw = _read("evalprotocol-release/docs/positioning.md",
                    "docs/positioning.md",
                    "output/tim_draft/positioning.md")
    assert pos_raw is not None
    pos = _flat(pos_raw)
    assert "arXiv:2606.26422" in pos and "arXiv:2608.21262" in pos
    assert "to be re-checked" not in pos
    assert "Anglin" in pos and "Noonan" in pos

    yaml = pytest.importorskip("yaml")
    cff_path = next((os.path.join(ROOT, rel) for rel in
                     ("CITATION.cff", "evalprotocol-release/CITATION.cff")
                     if os.path.exists(os.path.join(ROOT, rel))), None)
    if cff_path is None:
        pytest.skip("CITATION.cff not in this checkout")
    with open(cff_path, encoding="utf-8") as fh:
        raw = fh.read()
    cff = yaml.safe_load(raw)
    assert cff["version"] == "0.5.0"
    assert "design-effect" in cff["title"].lower()
    assert "measurement science and technology" not in raw.lower()
    assert "under review" not in raw.lower()
    # working title in the positioning draft and the preferred citation agree
    lines = pos_raw.splitlines()
    start = next(i for i, line in enumerate(lines)
                 if line.strip().startswith("1. **Rows are not replicates"))
    joined = ""
    for line in lines[start:]:          # the working title may wrap
        joined += " " + line.strip()
        if joined.count("**") >= 2:
            break
    title = " ".join(joined.split("**")[1].split())
    assert cff["preferred-citation"]["title"] == title


def test_filter_effect_negative_control_keeps_icc_high():
    path = os.path.join(ROOT, "output", "evalprotocol_design", "filter_effect.json")
    if not os.path.exists(path):
        pytest.skip("filter_effect.json not generated in this checkout")
    with open(path, encoding="utf-8") as fh:
        cases = {c["dataset"]: c for c in json.load(fh)["cases"]}
    ble = cases["acl_ble"]["variants"]
    uwb = cases["acl_uwb"]["variants"]
    # dropping the worst-residual anchor does not reproduce the RANSAC collapse
    assert ble["drop_worst"]["icc"] > 0.5
    assert uwb["drop_worst"]["icc"] > 0.4
    assert ble["drop_worst"]["mean_abs_error_m"] < ble["plain"]["mean_abs_error_m"]


def test_design_equation_and_positive_control_match_json():
    eq_p = os.path.join(ROOT, "output", "evalprotocol_design",
                        "design_equation.json")
    pos_p = os.path.join(ROOT, "output", "evalprotocol_design",
                         "positive_case.json")
    if not (os.path.exists(eq_p) and os.path.exists(pos_p)):
        pytest.skip("design-equation outputs not generated in this checkout")
    with open(eq_p, encoding="utf-8") as fh:
        eq = json.load(fh)
    with open(pos_p, encoding="utf-8") as fh:
        pos = json.load(fh)

    # closed forms verified numerically
    assert eq["floor"]["level_is_zero_exactly_below_min_pairs"] is True
    assert eq["ceiling"]["never_exceeds_ceiling"] is True
    assert eq["ceiling"]["rows_formula_is_minimal"] is True

    ds = eq["application"]["datasets"]
    assert ds["uji"]["targets"]["10pct"]["n_power"] == 22
    assert ds["acl_uwb"]["targets"]["20pct"]["n_power"] == 25
    assert ds["acl_ble"]["targets"]["20pct"]["n_power"] == 39
    assert ds["uji"]["targets"]["20pct"]["bound_by"] == "resolution"
    for v in ds.values():
        assert 0.95 <= v["ceiling_utilisation"] <= 1.0 + 1e-9

    # positive control: supported at 65, blind at 8, boundary at 9
    assert pos["protocol_verdict"]["significant"] is True
    assert f"{pos['effect_pct']:.1f}%" == "92.1%"
    by_k = {c["k_units"]: c for c in pos["curve"]}
    assert by_k[5]["label"] == "unresolved"
    for k in (6, 7, 8):
        assert by_k[k]["label"] == "resolution_limited"
    for k in (9, 12, 65):
        assert by_k[k]["label"] == "supported"
    assert by_k[8]["naive_welch_row_p"] < 1e-10
    assert by_k[8]["holm_p_optimistic"] == pytest.approx(0.0625)

    if README is None:
        pytest.skip("no README in this checkout")
    assert "92.1%" in README
    assert "4.3e-19" in README
    assert "22 positions for a 10% improvement on UJIIndoorLoc" in README
    assert "25 / 39 on ACL UWB / BLE" in README
    assert "96-100% of `G / rho`" in README
    assert "illustrative sample" in README
    assert "every published ranking" not in README


def test_leaderboard_resolution_matches_json():
    rank_p = os.path.join(ROOT, "output", "evalprotocol_design", "ranking.json")
    if not os.path.exists(rank_p):
        pytest.skip("ranking output not generated in this checkout")
    with open(rank_p, encoding="utf-8") as fh:
        rank = json.load(fh)
    ds = rank["datasets"]
    assert set(ds) == {"acl_uwb", "acl_ble", "uji", "uci402"}
    # the pairwise floor for eight algorithms is 11 units
    for name, r in ds.items():
        assert r["n_algorithms"] == 8 and r["m_pairs"] == 28
        assert r["n_min_for_any_pair"] == 11
        assert r["n_pairs_resolvable"] == 0
        assert len(r["unit_scores"]) == 8
    assert ds["uji"]["n_units"] == 65 and ds["uji"]["n_cliques"] == 1
    assert ds["uji"]["critical_difference"] == pytest.approx(1.84, abs=0.01)
    assert ds["uji"]["friedman"]["p"] == pytest.approx(0.0177, abs=5e-4)
    assert ds["uji"]["rank1_confidence"] == pytest.approx(0.66, abs=0.02)
    assert ds["acl_ble"]["friedman"]["p"] < 1e-5
    # ACL BLE: a 40x error is still not resolvable at 7 units
    ble = ds["acl_ble"]
    ransac = ble["mean_error"]["RANSAC"] / ble["mean_error"]["LS"]
    assert 35.0 < ransac < 45.0
    assert ble["n_units"] < ble["n_min_for_any_pair"]

    total_res = sum(r["n_pairs_resolvable"] for r in ds.values())
    total_pairs = sum(r["n_pairs"] for r in ds.values())
    assert (total_res, total_pairs) == (0, 112)

    if README is None:
        pytest.skip("no README in this checkout")
    assert "0 of 112 pairwise differences resolvable" in README
    assert "11 for `k = 8`" in README
    assert "3,931%" in README
    assert "0.0156" in README and "0.0018" in README
    assert "1.84" in README and "0.018" in README
    assert "66%" in README
    assert "Nine vector figures" in README
    assert "fig7_leaderboard" in README and "fig8_nomogram" in README
    assert "0 of 64" not in README
    assert "0 of 40 in the public track" in README


def test_cross_domain_har_and_propositions_match_json():
    cross_p = os.path.join(ROOT, "output", "evalprotocol_design", "cross_domain.json")
    props_p = os.path.join(ROOT, "output", "evalprotocol_design", "propositions.json")
    if not (os.path.exists(cross_p) and os.path.exists(props_p)):
        pytest.skip("cross-domain / propositions outputs not generated in this checkout")
    with open(cross_p, encoding="utf-8") as fh:
        cross = json.load(fh)
    with open(props_p, encoding="utf-8") as fh:
        props = json.load(fh)

    assert cross["n_units"] == 9 and cross["n_rows"] == 2947
    assert cross["n_features"] == 561 and cross["n_train"] == 7352
    assert cross["winner"] == "LSVC"
    assert cross["algorithms"]["LSVC"]["accuracy"] == pytest.approx(0.9623, abs=5e-4)
    assert cross["algorithms"]["GNB"]["accuracy"] == pytest.approx(0.7703, abs=5e-4)
    assert cross["n_floor_at_m"] == 9 and cross["m_comparisons"] == 7

    icc = [v["cluster"]["icc"] for v in cross["algorithms"].values()]
    deff = [v["cluster"]["deff"] for v in cross["algorithms"].values()]
    neff = [v["cluster"]["n_eff"] for v in cross["algorithms"].values()]
    se = [v["cluster"]["se_inflation"] for v in cross["algorithms"].values()]
    cov = [v["bootstrap"]["coverage_iid"] for v in cross["algorithms"].values()]
    assert min(icc) == pytest.approx(0.009, abs=1e-3) and max(icc) == pytest.approx(0.064, abs=1e-3)
    assert min(deff) == pytest.approx(3.9, abs=0.1) and max(deff) == pytest.approx(21.9, abs=0.1)
    assert min(neff) == pytest.approx(135, abs=1.0) and max(neff) == pytest.approx(757, abs=1.0)
    assert min(se) == pytest.approx(2.0, abs=0.1) and max(se) == pytest.approx(4.7, abs=0.1)
    assert min(cov) == pytest.approx(0.35, abs=0.01) and max(cov) == pytest.approx(0.71, abs=0.01)

    by = {r["baseline"]: r for r in cross["pairs"]}
    labels = {b: r["label"] for b, r in by.items()}
    assert sorted(labels.values()) == ["pseudo_replicated"] * 3 + ["supported"] * 3 + ["unresolved"]
    assert set(b for b, l in labels.items() if l == "supported") == {"KNN5", "GNB", "CENTROID"}
    assert labels["LOGREG"] == "unresolved"
    assert by["RF"]["naive_row_p"] == pytest.approx(1.64e-9, rel=0.05)
    assert by["RF"]["holm_p"] == pytest.approx(0.0781, abs=1e-3)
    assert by["ET"]["holm_p"] == pytest.approx(0.25, abs=1e-3)
    assert by["HGB"]["holm_p"] == pytest.approx(0.1484, abs=1e-3)
    assert by["LOGREG"]["exact_p"] == pytest.approx(0.0391, abs=1e-3)
    assert by["LOGREG"]["naive_row_p"] > 0.1

    lb = cross["leaderboard"]
    assert lb["n_pairs"] == 28 and lb["n_pairs_resolvable"] == 0
    assert lb["n_min_for_any_pair"] == 11 and lb["n_cliques"] == 1
    assert lb["critical_difference"] == pytest.approx(4.95, abs=0.02)
    assert lb["friedman"]["p"] == pytest.approx(4.4e-6, rel=0.05)
    assert lb["rank1_confidence"] == pytest.approx(0.95, abs=0.02)
    assert lb["order"][0] == "LSVC"

    assert props["P6"]["verified"] and props["P7_simulated"]["verified"]
    assert props["P8"]["verified"] and props["corollary_leaderboard_floor"]["verified"]
    assert props["P6"]["max_abs_error"] < 0.03
    assert props["P7_real_cells"]["n_cells"] == 52

    if README is None:
        pytest.skip("no README in this checkout")
    assert "0 of 28 pairs are resolvable" in README
    assert "135-757" in README and "2.0-4.7" in README
    assert "1.6e-9" in README and "0.078" in README
    assert "4.4e-6" in README and "95%" in README
    assert "Nine vector figures" in README
    assert "fig9_cross_domain" in README
    assert "Benchmark card" in README
    assert "erfc(z / sqrt(2 DEFF))" in README
