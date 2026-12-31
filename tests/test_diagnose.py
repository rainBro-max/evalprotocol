import pytest

from evalprotocol.diagnose import (LABELS, classify_claim, diagnose_case,
                                   diagnose_study, resolvability_fraction,
                                   units_shortfall)
from evalprotocol.theory import min_pairs, p_min_two_sided


def test_shortfall_agrees_with_theory_boundary():
    assert min_pairs(0.05, 7) == 9
    assert units_shortfall(7, 7) == 2
    assert units_shortfall(9, 7) == 0
    assert units_shortfall(65, 7) == 0
    # boundary is inclusive: at min_pairs the design is already resolvable
    assert resolvability_fraction(9, 7) >= 1.0
    assert resolvability_fraction(8, 7) < 1.0
    assert resolvability_fraction(7, 7) == pytest.approx(0.457, abs=0.01)
    assert p_min_two_sided(7) == pytest.approx(1 / 64)


def test_classification_priority():
    # supported wins over everything
    assert classify_claim(0.001, 0.001, 0.001, 0.001)["label"] == "supported"
    # unit-level evidence that the exact rank gate cannot resolve
    assert classify_claim(0.9, 0.6, 0.001, 1.0)["label"] == "resolution_limited"
    assert classify_claim(0.001, 0.7, 0.9, 1.0)["label"] == "pseudo_replicated"
    assert classify_claim(0.4, 0.7, 0.9, 1.0)["label"] == "unresolved"
    # DEFF-corrected significance alone is also resolution-limited
    assert classify_claim(0.9, 0.01, 0.9, 1.0)["label"] == "resolution_limited"
    for args in [(0.01, 0.2, 0.5, 0.5), (None, 0.5, None, 1.0)]:
        out = classify_claim(*args)
        assert out["label"] in LABELS and out["reason"]


def test_diagnose_case_counts_and_metadata():
    case = {
        "dataset": "toy", "n_units": 7, "pairs": [
            {"baseline": "a", "naive_p": 1e-5, "corrected_p": 0.5,
             "paired_t_p_holm": 0.9, "protocol_p_holm": 1.0,
             "naive_improvement_pct": 20.0, "deff": 10.0},
            {"baseline": "b", "naive_p": 1e-9, "corrected_p": 0.01,
             "paired_t_p_holm": 0.02, "protocol_p_holm": 0.109,
             "naive_improvement_pct": 70.0, "deff": 30.0},
            {"baseline": "c", "naive_p": 0.2, "corrected_p": 0.6,
             "paired_t_p_holm": 0.8, "protocol_p_holm": 0.9,
             "naive_improvement_pct": 3.0, "deff": 5.0},
        ]}
    d = diagnose_case(case)
    assert d["counts"] == {"supported": 0, "pseudo_replicated": 1,
                           "resolution_limited": 1, "unresolved": 1}
    assert d["n_pairs"] == 3 and d["n_units"] == 7
    assert d["min_units_for_resolution"] == min_pairs(0.05, 3)
    assert d["units_shortfall"] == max(0, min_pairs(0.05, 3) - 7)
    assert [r["label"] for r in d["pairs"]] == [
        "pseudo_replicated", "resolution_limited", "unresolved"]


def test_diagnose_study_sums_over_cases():
    study = {"summary": {"track": "toy"}, "cases": [
        {"dataset": "x", "n_units": 7, "pairs": []},
        {"dataset": "y", "n_units": 30, "pairs": [
            {"baseline": "a", "naive_p": 0.001, "corrected_p": 0.001,
             "paired_t_p_holm": 0.001, "protocol_p_holm": 0.001}]}]}
    out = diagnose_study(study)
    assert out["n_cases"] == 2 and out["n_pairs"] == 1
    assert out["counts"]["supported"] == 1
    assert out["by_dataset"]["y"]["units_shortfall"] == 0
