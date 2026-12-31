"""Tests for the design equation: discrete level, ceiling, rows frontier."""

import math

import pytest

from evalprotocol import design as D
from evalprotocol.theory import min_pairs, p_min_two_sided


def _neff(G, r, rho):
    return G * r / (1.0 + (r - 1.0) * rho)


# ---------------------------------------------------------------------------
# floor: attainable p-values and the realised level
# ---------------------------------------------------------------------------
def test_attainable_p_values_have_the_right_minimum_and_span():
    for n in range(2, 12):
        ps = D.attainable_p_values(n)
        assert ps == sorted(set(ps))
        assert ps[0] == pytest.approx(p_min_two_sided(n), rel=1e-12)
        assert ps[-1] == 1.0
        assert all(0.0 < p <= 1.0 for p in ps)


def test_attainable_values_of_the_exact_wilcoxon_at_n7():
    ps = D.attainable_p_values(7)
    assert ps[:5] == pytest.approx([2 / 128, 4 / 128, 6 / 128, 10 / 128, 14 / 128])


def test_effective_level_is_zero_exactly_below_the_boundary():
    for alpha in (0.05, 0.01):
        for m in (1, 2, 4, 7, 12):
            bound = min_pairs(alpha, m)
            for n in range(2, 15):
                lvl = D.effective_level(n, alpha, m)
                if n < bound:
                    assert lvl == 0.0, (alpha, m, n)
                else:
                    assert lvl > 0.0, (alpha, m, n)
                    assert lvl <= alpha / m + 1e-15


def test_effective_level_is_the_p_min_at_the_boundary_for_m7():
    assert D.effective_level(7, 0.05, 7) == 0.0
    assert D.effective_level(9, 0.05, 7) == pytest.approx(2 ** (1 - 9))


def test_effective_level_rejects_bad_arguments():
    with pytest.raises(ValueError):
        D.effective_level(0)
    with pytest.raises(ValueError):
        D.effective_level(5, alpha=1.5)
    with pytest.raises(ValueError):
        D.effective_level(5, m=0)


# ---------------------------------------------------------------------------
# ceiling: positions cap the effective sample size
# ---------------------------------------------------------------------------
def test_ceiling_is_approached_from_below_and_never_exceeded():
    for rho in (0.25, 0.6, 0.9, 1.0):
        for G in (3, 7, 65):
            cap = D.neff_ceiling(G, rho)
            vals = [_neff(G, r, rho) for r in (1, 2, 5, 50, 10_000)]
            assert all(v <= cap + 1e-9 for v in vals)
            assert vals == sorted(vals)
            assert vals[-1] == pytest.approx(cap, rel=0.02)


def test_zero_icc_has_no_ceiling():
    assert math.isinf(D.neff_ceiling(7, 0.0))


def test_rows_formula_reaches_target_and_is_minimal():
    for rho in (0.3, 0.6, 0.95):
        for G in (5, 7, 20):
            cap = D.neff_ceiling(G, rho)
            for target in (G * 0.8, G * 1.05, cap * 0.97):
                if target <= 0 or target >= cap:
                    continue
                n = D.rows_for_effective_units(target, G, rho)
                assert n is not None
                assert _neff(G, n / G, rho) >= target - 1e-12
                if n > G:
                    assert _neff(G, (n - 1) / G, rho) < target
                else:
                    assert n == G


def test_rows_formula_returns_none_at_or_above_the_ceiling():
    assert D.rows_for_effective_units(7.0 / 0.5 + 0.1, 7, 0.5) is None
    assert D.rows_for_effective_units(7.0 + 0.01, 7, 1.0) is None
    assert D.rows_for_effective_units(7.0, 7, 1.0) == 7


def test_rows_formula_is_cheaper_in_positions_than_in_repeats():
    rho, target = 0.9, 20.0
    n_cheap = D.rows_for_effective_units(target, 20, rho)
    n_dear = D.rows_for_effective_units(target, 19, rho)  # near the ceiling 19/0.9
    assert n_cheap == 20
    if n_dear is not None:
        assert n_dear > n_cheap


def test_frontier_marks_unreachable_points():
    pts = D.rows_frontier(8.0, 0.6, [4, 5, 7, 8, 12])
    reach = {p["n_positions"]: p["reachable"] for p in pts}
    assert reach[4] is False      # ceiling 4/0.6 = 6.7 < 8
    assert reach[5] is True
    assert reach[8] is True
    assert next(p for p in pts if p["n_positions"] == 8)["rows"] == 8


# ---------------------------------------------------------------------------
# design equation
# ---------------------------------------------------------------------------
def test_design_units_returns_both_terms_and_the_binding_one():
    d = D.design_units(sd_diff=3.0, delta=0.6, m=7)
    assert d["n_floor"] == min_pairs(0.05, 7) == 9
    assert d["units"] == max(d["n_floor"], d["n_power"])
    assert d["rows"] == d["units"]
    assert d["bound_by"] in ("resolution", "power")

    # a huge effect needs no power; the floor binds
    big = D.design_units(sd_diff=1.0, delta=5.0, m=7)
    assert big["bound_by"] == "resolution"
    assert big["units"] == big["n_floor"]

    # a tiny effect is power-bound
    small = D.design_units(sd_diff=5.0, delta=0.05, m=7)
    assert small["bound_by"] == "power"
    assert small["units"] == small["n_power"]


def test_design_units_grows_with_m_and_shrinks_with_effect():
    a = D.design_units(3.0, 0.6, m=1)
    b = D.design_units(3.0, 0.6, m=12)
    assert b["n_floor"] >= a["n_floor"]
    c = D.design_units(3.0, 1.2, m=7)
    assert c["units"] <= D.design_units(3.0, 0.6, m=7)["units"]


def test_design_equation_covers_the_targets():
    eq = D.design_equation(3.0, 9.0, m=7, deltas=(0.10, 0.20))
    assert set(eq["targets"]) == {"10pct", "20pct"}
    t = eq["targets"]["20pct"]
    assert t["delta_abs"] == pytest.approx(1.8)
    assert t["units"] == max(t["n_floor"], t["n_power"])
