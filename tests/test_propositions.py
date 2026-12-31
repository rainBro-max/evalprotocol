import json
import os

import pytest

from evalprotocol import design
from evalprotocol import theory
from evalprotocol.ranking import pairwise_floor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROPS = os.path.join(ROOT, "output", "evalprotocol_design", "propositions.json")


def test_row_level_rejection_prob_is_alpha_at_deff_one_and_grows():
    assert theory.row_level_rejection_prob(1.0) == pytest.approx(0.05, abs=1e-12)
    assert theory.row_level_rejection_prob(1.0, 0.01) == pytest.approx(0.01, abs=1e-12)
    vals = [theory.row_level_rejection_prob(d) for d in (1, 2, 5, 10, 50)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert theory.row_level_rejection_prob(50) > 0.7
    assert theory.row_level_rejection_prob(1000) > 0.94
    with pytest.raises(ValueError):
        theory.row_level_rejection_prob(0.5)


def test_iid_bootstrap_coverage_is_level_at_deff_one_and_shrinks():
    assert theory.iid_bootstrap_coverage(1.0) == pytest.approx(0.95, abs=1e-12)
    assert theory.iid_bootstrap_coverage(1.0, 0.90) == pytest.approx(0.90, abs=1e-12)
    vals = [theory.iid_bootstrap_coverage(d) for d in (1, 2, 5, 10, 50)]
    assert all(b < a for a, b in zip(vals, vals[1:]))
    assert theory.iid_bootstrap_coverage(50) < 0.25
    assert theory.iid_bootstrap_coverage(1000) < 0.06
    with pytest.raises(ValueError):
        theory.iid_bootstrap_coverage(1.0, 1.5)


def test_leaderboard_floor_is_the_p5_corollary():
    for k in range(2, 13):
        m = k * (k - 1) // 2
        assert pairwise_floor(k) == int(theory.min_pairs(0.05, m))


def test_design_equation_propositions_hold():
    # ceiling: monotone in r and strictly below G / rho
    G, rho = 7, 0.5
    cap = design.neff_ceiling(G, rho)
    assert cap == pytest.approx(14.0)
    prev = 0.0
    for r in (1, 2, 5, 20, 200):
        ne = G * r / (1.0 + (r - 1) * rho)
        assert ne > prev and ne < cap
        prev = ne
    # rows frontier: closed form reaches the target and is minimal
    for T in (8.0, 10.0, 12.0):
        N = design.rows_for_effective_units(T, G, rho)
        r = N / G
        assert G * r / (1.0 + (r - 1) * rho) >= T - 1e-9
        r2 = (N - 1) / G
        assert G * r2 / (1.0 + (r2 - 1) * rho) < T
    # one row per unit is the global minimum at G = T
    assert design.rows_for_effective_units(9.0, 9, 0.5) == 9


def test_propositions_json_verifies():
    if not os.path.exists(PROPS):
        pytest.skip("propositions output not generated in this checkout")
    with open(PROPS, encoding="utf-8") as fh:
        out = json.load(fh)
    assert out["P6"]["verified"] is True
    assert out["P6"]["max_abs_error"] < 0.03
    assert all(abs(x["unit_level_rejection"] - 0.05) < 0.02 for x in out["P6"]["rows"])
    assert out["P7_simulated"]["verified"] is True
    assert out["P8"]["verified"] is True
    assert out["corollary_leaderboard_floor"]["verified"] is True
    real = out["P7_real_cells"]
    assert real["n_cells"] == 52
    assert real["mean_abs_error_measured_ratio"] < 0.03
    assert real["mean_abs_error_deff"] < 0.06
