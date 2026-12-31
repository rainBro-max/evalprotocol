"""Tests for leaderboard resolution (ranking.py)."""
import math

import pytest

from evalprotocol import ranking as R


def test_average_ranks_handles_ties():
    scores = {"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 4.0], "c": [2.0, 2.0, 5.0]}
    ranks = R.average_ranks(scores)
    # unit 0: a=b=1.5, c=3 ; unit 1: all tied at 2 ; unit 2: a=1, b=2, c=3
    assert ranks["a"] == pytest.approx((1.5 + 2.0 + 1.0) / 3)
    assert ranks["b"] == pytest.approx((1.5 + 2.0 + 2.0) / 3)
    assert ranks["c"] == pytest.approx((3.0 + 2.0 + 3.0) / 3)


def test_friedman_is_one_for_identical_columns():
    scores = {f"a{i}": [1.0, 2.0, 3.0, 4.0] for i in range(4)}
    fr = R.friedman(scores)
    assert fr["stat"] == pytest.approx(0.0, abs=1e-9)
    assert fr["p"] == pytest.approx(1.0, abs=1e-6)


def test_friedman_detects_a_clear_ordering():
    rng = list(range(12))
    scores = {f"a{i}": [x + 0.01 * i * x for x in rng] for i in range(5)}
    fr = R.friedman(scores)
    assert fr["p"] < 0.05
    assert fr["stat"] > 0


def test_critical_difference_matches_closed_form():
    cd = R.critical_difference(8, 65, alpha=0.05)
    from scipy.stats import studentized_range
    q = studentized_range.ppf(0.95, 8, float("inf"))
    assert cd == pytest.approx(q * math.sqrt(8 * 9 / (6 * 65)))
    # more units and fewer algorithms both shrink the CD
    assert R.critical_difference(8, 200) < cd
    assert R.critical_difference(4, 65) < cd
    assert math.isnan(R.critical_difference(1, 65))


def test_nemenyi_pvalue_is_one_at_zero_and_decreasing():
    assert R.nemenyi_pvalue(0.0, 8, 65) == pytest.approx(1.0)
    p1 = R.nemenyi_pvalue(1.0, 8, 65)
    p2 = R.nemenyi_pvalue(2.0, 8, 65)
    assert 0 < p2 < p1 <= 1


def test_cliques_merge_only_within_the_critical_difference():
    ranks = {"a": 1.0, "b": 1.6, "c": 5.0, "d": 5.9, "e": 8.0}
    cliques = R.nonsignificant_cliques(ranks, 1.0)
    as_sets = [set(c) for c in cliques]
    assert {"a", "b"} in as_sets
    assert {"c", "d"} in as_sets
    # e is alone in its own clique, not grouped with anyone
    assert all(not ({"e"} < s) for s in as_sets)
    assert {"e"} in as_sets
    # a larger CD merges the first two groups
    wide = R.nonsignificant_cliques(ranks, 5.0)
    assert any({"a", "b", "c", "d"} <= set(g) for g in wide)


def test_bootstrap_ranks_separates_and_ties():
    n = 40
    clear = {"good": [1.0] * n, "bad": [10.0] * n}
    st = R.bootstrap_ranks(clear, n_boot=200, seed=3)
    assert st["good"]["win_prob"] == 1.0
    assert st["bad"]["win_prob"] == 0.0
    assert st["good"]["rank_lo"] == 1.0 and st["good"]["rank_hi"] == 1.0

    tied = {"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 4.0]}
    st = R.bootstrap_ranks(tied, n_boot=300, seed=3)
    # identical algorithms are tied for first in every resample
    assert st["x"]["win_prob"] == 1.0 and st["y"]["win_prob"] == 1.0
    assert st["x"]["mean_rank"] == pytest.approx(1.5)


def test_adjacent_resolution_respects_gap_and_units():
    # two algorithms separated by 30% on 30 units: resolvable
    a = [10.0 + 0.1 * i for i in range(30)]
    b = [13.0 + 0.1 * i + (0.2 if i % 2 else -0.2) for i in range(30)]
    adj = R.adjacent_resolution({"a": a, "b": b})
    assert len(adj) == 1
    assert adj[0]["resolvable"] is True
    assert adj[0]["gap_pct"] == pytest.approx(
        100 * 3.0 / (sum(a) / len(a)), rel=1e-6)
    # a 1% gap on the same units is not resolvable
    c = [10.01 + 0.1 * i + (0.2 if i % 2 else -0.2) for i in range(30)]
    adj = R.adjacent_resolution({"a": a, "b": c})
    assert adj[0]["resolvable"] is False
    assert adj[0]["mde_pct"] > adj[0]["gap_pct"]


def test_resolution_report_is_internally_consistent():
    n = 25
    scores = {
        "a": [5.0 + 0.2 * i for i in range(n)],
        "b": [5.2 + 0.2 * i for i in range(n)],
        "c": [9.0 + 0.2 * i for i in range(n)],
    }
    rep = R.resolution_report(scores, alpha=0.05, n_boot=200, seed=5)
    assert rep["n_units"] == n and rep["n_algorithms"] == 3
    assert rep["order"][0] == "a" and rep["order"][-1] == "c"
    assert rep["n_pairs"] == 3
    assert rep["n_pairs_resolvable"] == sum(
        1 for p in rep["pairwise"] if p["significant"])
    assert rep["n_cliques"] >= 1
    assert 0.0 <= rep["rank1_confidence"] <= 1.0
    # a is clearly better than c, so at least one pair must be resolvable
    assert rep["n_pairs_resolvable"] >= 1
    assert rep["cliques"] and "c" not in rep["cliques"][0]


def test_pairwise_floor_matches_the_resolvability_boundary():
    # 8 algorithms -> 28 pairs; Holm threshold 0.05/28 needs n >= 11
    assert R.pairwise_floor(8) == 11
    assert R.pairwise_floor(7) == 10
    assert R.pairwise_floor(5) == 9
    assert R.pairwise_floor(4) == 8
    assert R.pairwise_floor(3) == 7
    assert R.pairwise_floor(2) == 6
    assert R.pairwise_floor(1) == 0
    # a leaderboard below the floor cannot resolve anything, by construction
    scores = {f"a{i}": [float(i) + 0.01 * j for j in range(9)] for i in range(4)}
    rep = R.resolution_report(scores, n_boot=100, seed=1)
    assert rep["n_min_for_any_pair"] == 8
    assert rep["can_resolve_any_pair"] is True


def test_resolution_report_flags_impossible_designs():
    scores = {f"a{i}": [float(i) + 0.01 * j for j in range(7)] for i in range(8)}
    rep = R.resolution_report(scores, n_boot=100, seed=1)
    assert rep["n_min_for_any_pair"] == 11
    assert rep["can_resolve_any_pair"] is False
    assert rep["n_pairs_resolvable"] == 0
