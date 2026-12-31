import csv
import os
import random

import pytest

from evalprotocol import card as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _table(seed=0, units=12, rows=20):
    rng = random.Random(seed)
    table = {}
    for a, base in (("A", 1.0), ("B", 1.4), ("C", 1.42)):
        table[a] = {}
        for g in range(units):
            u = rng.gauss(0.0, 0.3)                 # unit effect
            table[a][f"u{g}"] = [base + u + rng.gauss(0, 0.2) for _ in range(rows)]
    return table


def test_card_reports_design_effect_and_resolution():
    t = _table()
    c = C.benchmark_card(t, n_boot=100)
    assert c["winner"] == "A"
    assert c["n_units"] == 12
    assert c["m_comparisons"] == 2
    assert c["n_floor_at_m"] == 7
    assert c["units_above_floor"] is True
    assert c["units_shortfall"] == 0
    for a, v in c["algorithms"].items():
        assert v["n_rows"] == 240
        assert 0.0 <= v["icc"] <= 1.0
        assert v["deff"] >= 1.0
        assert v["n_eff"] <= v["n_rows"]
        assert v["bootstrap"]["coverage_iid"] is not None
    labels = {r["baseline"]: r["label"] for r in c["pairs"]}
    assert labels == {"B": "supported", "C": "supported"}
    for r in c["pairs"]:
        assert r["naive_row_p"] < 1e-10
        assert r["holm_p"] < 0.05
        assert r["mde_units_pct"] is not None and r["mde_units_pct"] > 0
    assert c["leaderboard"]["k"] == 3
    assert c["leaderboard"]["pairwise_floor"] == 7
    assert c["leaderboard"]["n_pairs"] == 3


def test_card_flags_a_design_below_the_floor():
    t = _table(units=5)
    c = C.benchmark_card(t)
    assert c["n_floor_at_m"] == 7
    assert c["units_above_floor"] is False
    assert c["units_shortfall"] == 2
    for r in c["pairs"]:
        # no exact test can reject at five units with two comparisons
        assert r["holm_p"] > 0.05
        assert r["naive_row_p"] < 0.05
        assert r["holm_p"] > 0.05
        assert r["label"] in ("pseudo_replicated", "resolution_limited", "unresolved")


def test_card_csv_roundtrip_and_format(tmp_path):
    t = _table(units=8, rows=5)
    p = tmp_path / "res.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["algorithm", "unit", "value"])
        for a, units in t.items():
            for u, vs in units.items():
                for v in vs:
                    w.writerow([a, u, v])
    back = C.from_csv(str(p))
    assert set(back) == {"A", "B", "C"}
    assert len(back["A"]) == 8
    c = C.benchmark_card(back)
    text = C.format_card(c)
    assert "Benchmark card" in text
    assert "exact-test floor" in text
    assert "leaderboard" in text
    assert "winner: A" in text


def test_card_rejects_bad_input():
    with pytest.raises(ValueError):
        C.benchmark_card({})
    with pytest.raises(ValueError):
        C.benchmark_card({"A": {"u1": [1.0, 2.0]}})
    t = _table(units=4, rows=3)
    del t["B"]["u0"]
    with pytest.raises(ValueError):
        C.benchmark_card(t)
