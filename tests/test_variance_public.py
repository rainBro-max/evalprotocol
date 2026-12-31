import math

import pytest

from evalprotocol import variance_components as vc
from evalprotocol.public_baselines import provenance


def test_nested_shares_add_up_to_one():
    values = [1.0, 1.2, 1.1, 5.0, 5.1, 5.2, 9.0, 9.1]
    levels = [("group", ["a", "a", "a", "b", "b", "b", "c", "c"]),
              ("position", ["a1", "a1", "a2", "b1", "b1", "b2", "c1", "c1"])]
    res = vc.nested_variance_shares(values, levels)
    shares = [lv["share"] for lv in res["levels"]]
    assert sum(shares) + res["residual_share"] == pytest.approx(1.0)
    assert res["levels"][0]["n_clusters"] == 3
    # the coarse group absorbs by far the largest share here
    assert res["levels"][0]["share"] > 0.8
    # sequential shares are non-negative by construction (nested SS is monotone)
    assert all(s >= -1e-12 for s in shares)


def test_nested_shares_degenerate_inputs():
    assert vc.nested_variance_shares([], [("a", [])]) == {}
    out = vc.nested_variance_shares([1.0, 1.0, 1.0], [("a", [0, 1, 2])])
    assert out["ss_total"] == 0.0
    assert out["residual_share"] == 0.0


def test_two_way_components_recover_known_anchor_bias():
    # two anchors with a +2 / -2 bias, tiny interaction noise
    rows = [[2.0, -2.0], [2.1, -1.9], [1.9, -2.1],
            [2.05, -2.05], [1.95, -1.95], [2.02, -2.02]]
    res = vc.two_way_variance_components(rows)
    assert res["n_rows"] == 6 and res["n_anchors"] == 2
    assert res["share_anchor"] > 0.9
    total = res["var_row"] + res["var_anchor"] + res["var_resid"]
    assert res["share_row"] + res["share_anchor"] + res["share_resid"] == pytest.approx(1.0)
    assert total == pytest.approx(res["var_anchor"] + res["var_row"] + res["var_resid"])


def test_two_way_rejects_unbalanced():
    assert vc.two_way_variance_components([[1.0, 2.0], [3.0]]) == {}
    assert vc.two_way_variance_components([]) == {}


def test_granularity_ladder_matches_design_effect():
    from evalprotocol.design_effect import cluster_stats

    values = [1.0, 1.1, 0.9, 5.0, 5.1, 4.9, 9.0, 9.1]
    ids = ["a", "a", "a", "b", "b", "b", "c", "c"]
    ladder = vc.granularity_ladder(values, [("group", ids)])
    st = cluster_stats([[1.0, 1.1, 0.9], [5.0, 5.1, 4.9], [9.0, 9.1]])
    assert ladder[0]["icc"] == pytest.approx(st["icc"])
    assert ladder[0]["deff"] == pytest.approx(st["deff"])
    assert ladder[0]["n_eff"] == pytest.approx(st["n_eff"])
    assert ladder == [] or math.isfinite(ladder[0]["deff"])


def test_public_baselines_declare_provenance():
    prov = provenance()
    assert set(k for k in prov if k.startswith("SK_")) == set(prov)
    for name, rec in prov.items():
        assert rec["library"].split()[0] in ("scipy", "scikit-learn")
        assert rec["call"]
    from evalprotocol.public_baselines import PUBLIC_FP_ALGOS, PUBLIC_RANGE_ALGOS

    assert set(PUBLIC_RANGE_ALGOS) == {"SK_LS", "SK_WLS", "SK_HUBER",
                                       "SK_SOFTL1", "SK_CAUCHY"}
    assert set(PUBLIC_FP_ALGOS) == {"SK_NN1", "SK_KNN5", "SK_WKNN",
                                    "SK_COS", "SK_RIDGE"}
    # every baseline must be importable by name (spawned worker processes)
    for fn in list(PUBLIC_RANGE_ALGOS.values()) + list(PUBLIC_FP_ALGOS.values()):
        assert callable(fn) and fn.__module__ == "evalprotocol.public_baselines"


def test_granularity_ladder_ci_brackets_point_estimate():
    values = [1.0, 1.1, 0.9, 1.05, 5.0, 5.1, 4.9, 5.05,
              9.0, 9.1, 8.95, 9.05, 13.0, 13.1, 12.95]
    ids = ["a"] * 4 + ["b"] * 4 + ["c"] * 4 + ["d"] * 3
    ladder = vc.granularity_ladder(values, [("group", ids)],
                                   n_boot=150, seed=11)
    row = ladder[0]
    assert {"icc_lo", "icc_hi", "deff_lo", "deff_hi"} <= set(row)
    assert row["icc_lo"] <= row["icc"] <= row["icc_hi"]
    assert 1.0 <= row["deff_lo"] <= row["deff"] <= row["deff_hi"]
