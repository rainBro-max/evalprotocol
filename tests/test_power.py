import math

import pytest
from scipy import stats

from evalprotocol import power as pw
from evalprotocol.design_effect import (bootstrap_check,
                                        bootstrap_cluster_ci, cluster_stats)


def test_mde_shrinks_with_units():
    a = pw.mde_paired(1.0, 8)
    b = pw.mde_paired(1.0, 32)
    assert a > b > 0
    assert b == pytest.approx(a / 2.0, rel=0.2)


def test_mde_achieves_requested_power():
    for n in (6, 12, 40):
        mde = pw.mde_paired(0.8, n, alpha=0.05, power=0.8)
        assert pw.power_at(mde, 0.8, n, alpha=0.05) == pytest.approx(0.8, abs=0.01)
        assert pw.power_at(0.5 * mde, 0.8, n, alpha=0.05) < 0.8


def test_required_units_is_the_inverse_of_mde():
    sd = 0.45
    n = pw.required_units(sd, 0.20)
    assert n is not None and n >= 3
    assert pw.mde_paired(sd, n) <= 0.20
    assert pw.mde_paired(sd, n - 1) > 0.20


def test_required_units_grows_when_effect_is_smaller():
    assert pw.required_units(0.4, 0.10) > pw.required_units(0.4, 0.20)


def test_degenerate_inputs_return_none():
    assert pw.mde_paired(0.0, 10) is None
    assert pw.mde_paired(1.0, 1) is None
    assert pw.required_units(0.0, 0.1) is None
    assert pw.required_units(0.5, 0.0) is None


def test_row_level_mde_uses_normal_quantiles():
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    assert pw.row_level_mde(0.02) == pytest.approx(z * 0.02)


def test_clustered_data_breaks_the_row_level_interval():
    # four trajectories, each internally almost constant
    units = [[1.0] * 50, [3.0] * 50, [3.1] * 50, [3.2] * 50]
    res = bootstrap_check(units, n_boot=400, seed=1)
    st = cluster_stats([[abs(e) for e in u] for u in units])
    assert res["sd_ratio_iid_over_cluster"] < 0.5
    assert res["sd_ratio_iid_over_cluster"] == pytest.approx(
        res["theory_ratio"], rel=0.5)
    assert res["coverage_iid"] < 0.7
    assert res["coverage_cluster"] == pytest.approx(0.95, abs=0.05)
    assert res["deff"] == pytest.approx(st["deff"])


def test_iid_data_keeps_the_row_level_interval_honest():
    import numpy as np

    rng = np.random.default_rng(7)
    units = [list(rng.normal(0.0, 1.0, 60)) for _ in range(40)]
    res = bootstrap_check(units, n_boot=400, seed=3)
    assert res["deff"] < 1.6
    assert res["sd_ratio_iid_over_cluster"] == pytest.approx(1.0, abs=0.2)
    assert res["coverage_iid"] >= 0.85
    assert math.isclose(res["rmse"], (sum(x * x for u in units for x in u) /
                                      sum(len(u) for u in units)) ** 0.5)


def test_icc_interval_widens_when_clusters_are_few():
    strong = [[10.0] * 30, [20.0] * 30, [30.0] * 30, [40.0] * 30]
    ci = bootstrap_cluster_ci(strong, n_boot=200, seed=5)
    assert ci is not None
    assert ci["icc_lo"] <= ci["icc_point"] <= ci["icc_hi"]
    assert ci["deff_hi"] >= ci["deff_lo"] >= 1.0
    assert ci["n_clusters"] == 4


def test_vectorised_cluster_bootstrap_matches_the_naive_loop():
    import numpy as np

    rng = np.random.default_rng(12)
    groups = [list(rng.normal(m, 0.5, 6 + i % 5)) for i, m in enumerate(
        [0.0, 1.0, 2.0, 4.0, 7.0, 7.2, 8.0, 8.1])]
    fast = bootstrap_cluster_ci(groups, n_boot=80, seed=4)
    # same draws, evaluated by calling icc_oneway on every resample
    r2 = np.random.default_rng(4)
    k = len(groups)
    iccs = []
    for _ in range(80):
        idx = r2.integers(0, k, size=k)
        st = cluster_stats([groups[i] for i in idx])
        if st:
            iccs.append(st["icc"])
    assert fast["n_boot"] == len(iccs)
    assert fast["icc_lo"] == pytest.approx(
        float(np.percentile(iccs, 2.5)), abs=1e-9)
    assert fast["icc_hi"] == pytest.approx(
        float(np.percentile(iccs, 97.5)), abs=1e-9)
