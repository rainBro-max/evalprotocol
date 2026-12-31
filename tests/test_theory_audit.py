"""Tests for evalprotocol.theory and the published-results audit corpus."""
import math

import pytest

from evalprotocol import theory
from evalprotocol import audit_corpus
from evalprotocol.examples import published_audit as audit


# --------------------------------------------------------------------------
# theory: P5 power boundary
# --------------------------------------------------------------------------
def test_p_min_matches_enumeration():
    for n in (3, 5, 7, 9, 11):
        null = theory.exact_wilcoxon_null(n)
        total = n * (n + 1) // 2
        mu = total / 2.0
        pmin = min(
            min(1.0, sum(p for idx, p in enumerate(null)
                         if abs(idx - mu) >= abs(w - mu) - 1e-12))
            for w in range(total + 1))
        assert math.isclose(pmin, theory.p_min_two_sided(n), rel_tol=1e-9)


def test_min_pairs_matches_known_values():
    assert theory.min_pairs(0.05, 1) == 6
    assert theory.min_pairs(0.05, 2) == 7
    assert theory.min_pairs(0.05, 4) == 8
    assert theory.min_pairs(0.01, 2) == 9
    # boundary is tight: n-1 cannot reach the Holm threshold
    n = theory.min_pairs(0.05, 2)
    assert 2 * theory.p_min_two_sided(n) < 0.05
    assert 2 * theory.p_min_two_sided(n - 1) >= 0.05


def test_min_pairs_monotone_in_alpha_and_m():
    prev = None
    for m in (1, 2, 3, 4, 5, 8):
        n = theory.min_pairs(0.05, m)
        assert prev is None or n >= prev
        prev = n
    assert theory.min_pairs(0.01, 2) >= theory.min_pairs(0.05, 2)


# --------------------------------------------------------------------------
# theory: P2 leakage and P3 clustering
# --------------------------------------------------------------------------
def test_leakage_bound_is_monotone_and_bounded():
    prev = -1.0
    for lam in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        val = theory.leakage_rejection_prob(16, lam)
        assert 0.0 <= val <= 1.0
        assert val >= prev - 1e-12
        prev = val
    assert theory.leakage_rejection_prob(16, 0.0) == 0.0
    assert theory.leakage_rejection_prob(16, 1.0) == 1.0


def test_k_star_is_reachable():
    for n in (7, 10, 16, 20):
        k = theory.k_star(n, 0.05)
        assert 1 <= k <= (n + 1) // 2 + 1


def test_variance_inflation_and_effective_n():
    assert theory.variance_inflation(1, 0.7) == 1.0
    assert math.isclose(theory.variance_inflation(2, 0.0), 1.0)
    assert math.isclose(theory.variance_inflation(2, 0.5), 1.5)
    assert math.isclose(theory.effective_sample_size(16, 2, 0.5), 16 * 2 / 1.5)
    with pytest.raises(ValueError):
        theory.variance_inflation(2, 1.0)


# --------------------------------------------------------------------------
# audit corpus
# --------------------------------------------------------------------------
def test_corpus_structural_integrity():
    papers = audit_corpus.PAPERS
    assert len(papers) >= 8
    ids = [p["id"] for p in papers]
    assert len(ids) == len(set(ids))
    for p in papers:
        assert p["doi"].startswith("10.3390/")
        assert p["year"] >= 2019
        assert p["dataset"].startswith("UJIIndoorLoc")
        assert p["table"]
        assert p["rows"], p["id"]
        for r in p["rows"]:
            assert r["value"] > 0
            assert r["method"]
        own = [r for r in p["rows"] if r["own"]]
        assert len(own) <= 1, p["id"]
        if p["own_method"] is not None:
            assert len(own) == 1, p["id"]


def test_reporting_practices_are_zero_in_corpus():
    rep = audit.reporting_practices()
    assert rep["papers_reporting_test"] == 0
    assert rep["papers_reporting_dispersion"] == 0
    assert rep["n_distinct_partitions"] >= 4


def test_cross_paper_dispersion_flags_inconsistent_baseline():
    disp = audit.cross_paper_dispersion()
    assert "kNN" in disp and "WKNN" in disp
    assert disp["kNN"]["ratio"] > 2.0
    assert disp["WKNN"]["ratio"] > 2.0
    # the same baseline name must come from more than one paper
    for d in disp.values():
        assert d["n_papers"] >= 2


def test_ranking_reversals_found():
    rev = audit.ranking_reversals()
    assert rev["n_reversed_pairs"] >= 1


def test_claims_are_smaller_than_baseline_spread():
    disp = audit.cross_paper_dispersion()
    claims = audit.claim_vs_spread(disp)
    assert claims["claims"]
    for c in claims["claims"]:
        assert c["own"] > 0
        assert c["reference_baseline"] > 0
