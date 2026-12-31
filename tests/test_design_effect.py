import math

import pytest

from evalprotocol import design_effect as de


def test_perfect_clustering_gives_unit_icc():
    groups = [[1.0, 1.0, 1.0, 1.0], [5.0, 5.0, 5.0, 5.0], [9.0, 9.0, 9.0, 9.0]]
    st = de.cluster_stats(groups)
    assert st["icc"] == pytest.approx(1.0)
    assert st["deff"] == pytest.approx(st["n0"])
    assert st["n_eff"] == pytest.approx(st["n_rows"] / st["n0"])
    # with four identical rows per cluster the effective n is the cluster count
    assert st["n_eff"] == pytest.approx(3.0)
    assert st["se_inflation"] == pytest.approx(math.sqrt(st["deff"]))


def test_independent_rows_give_near_zero_icc():
    groups = [[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0],
              [3.0, 4.0, 1.0, 2.0], [4.0, 3.0, 2.0, 1.0]]
    st = de.cluster_stats(groups)
    assert st["icc"] < 0.05
    assert st["deff"] == pytest.approx(1.0 + (st["n0"] - 1.0) * st["icc"])
    assert st["deff"] < 1.2


def test_icc_needs_at_least_two_clusters():
    assert de.icc_oneway([[1.0, 2.0, 3.0]]) is None
    assert de.cluster_stats([[1.0, 2.0, 3.0]]) is None


def test_icc_is_truncated_to_unit_interval():
    # MSB below MSW on a small sample would give a negative estimate
    st = de.cluster_stats([[0.0, 10.0], [0.0, 10.0]])
    assert 0.0 <= st["icc"] <= 1.0
    assert st["deff"] >= 1.0


def test_design_effect_correction_is_conservative():
    a = [1.0, 1.1, 0.9, 1.2, 1.0, 1.05] * 5
    b = [1.1, 1.2, 1.0, 1.3, 1.1, 1.15] * 5
    naive = de.welch_row_test(a, b)
    corr = de.welch_deff_corrected(a, b, deff=25.0, n_clusters=6)
    assert naive["p"] < corr["p_corrected"]
    assert corr["t_corrected"] == pytest.approx(naive["t"] / math.sqrt(25.0))
    assert corr["df_corrected"] == 5
    # a design effect of one leaves the statistic unchanged; only the
    # reference distribution is coarser (n_clusters - 1 df)
    same = de.welch_deff_corrected(a, b, deff=1.0, n_clusters=6)
    assert same["t_corrected"] == pytest.approx(naive["t"])
    assert same["p_corrected"] >= naive["p"]
