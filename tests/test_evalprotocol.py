"""Unit tests for the evalprotocol framework (no MATLAB needed)."""
import math

import pytest

from evalprotocol import (BudgetExceeded, BudgetMeter, Claim, Comparison,
                          CountedEvaluator, EvaluationProtocol, Instance,
                          ProtocolConfig, TruthIsolationError, verify_claims)
from evalprotocol.audit import audit_markdown
from evalprotocol.comparator import compare
from evalprotocol.inference import (cliffs_delta, friedman_test, holm_adjust,
                                    paired_diff_ci, wilcoxon_signed_rank)
from evalprotocol.isolation import scan_source
from evalprotocol.reporting import write_bundle
from evalprotocol.splits import SplitPlan
from evalprotocol.types import AlgorithmResult, Aggregate


def test_split_plan_rejects_overlap():
    with pytest.raises(ValueError):
        SplitPlan.from_ranges({"dev": [1, 5], "test": [3, 4]})


def test_split_plan_accepts_disjoint():
    plan = SplitPlan.from_ranges({"dev": [1, 5], "val": [101, 3], "test": [201, 10]})
    assert plan.validate() is None
    assert plan.seeds_of("test")[0] == 201


def test_guard_blocks_truth_read():
    with pytest.raises(TruthIsolationError):
        scan_source("def f(view, budget):\n    return view.truth\n")
    with pytest.raises(TruthIsolationError):
        scan_source("def f(view, budget):\n    import os\n")
    scan_source("def f(view, budget):\n    # truth is never used\n    return view.inputs\n")


def test_budget_hard_cap_and_evaluator():
    meter = BudgetMeter(10, 1.0)
    ev = CountedEvaluator(lambda xs: [x * 2 for x in xs], meter)
    assert ev([1, 2, 3]) == [2, 4, 6]
    assert meter.used == 3
    with pytest.raises(BudgetExceeded):
        ev(list(range(20)))


def test_wilcoxon_and_holm():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 3.1, 4.2, 5.3, 6.4]
    stat, p = wilcoxon_signed_rank(x, y)
    assert 0 <= p <= 1
    # Holm step-down: sorted [0.01, 0.03, 0.04] -> [0.03, 0.06, 0.04],
    # then running maximum enforces monotonicity -> [0.03, 0.06, 0.06].
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)


def test_effect_and_ci():
    assert cliffs_delta([1, 2, 3], [4, 5, 6]) == pytest.approx(-1.0)
    diff, lo, hi = paired_diff_ci([1, 2, 3], [2, 3, 4], n_boot=200)
    assert diff == pytest.approx(-1.0)
    assert lo <= diff <= hi


def test_friedman_needs_three_algorithms():
    maps = {"a": {1: 1.0, 2: 2.0, 3: 3.0}, "b": {1: 2.0, 2: 3.0, 3: 4.0}}
    res = friedman_test(maps)
    assert math.isnan(res["stat"])
    maps["c"] = {1: 3.0, 2: 4.0, 3: 5.0}
    res = friedman_test(maps)
    assert not math.isnan(res["stat"])


def _result(name, values, split="test"):
    r = AlgorithmResult(name=name, split=split)
    r.by_seed = {s: [{"rmse": v}] for s, v in values.items()}
    return r


def test_compare_and_claim_audit():
    winner = _result("P", {1: 1.0, 2: 1.1, 3: 0.9, 4: 1.2, 5: 1.0})
    base = _result("B", {1: 2.0, 2: 2.2, 3: 1.9, 4: 2.3, 5: 2.1})
    comp = compare(winner, {"B": base})
    agg = winner.aggregate("rmse")
    assert comp.pairs["B"].improvement_pct > 0
    claim = Claim("C1", "P improves RMSE", "test", "rmse", agg.mean, "B",
                  comp.pairs["B"].baseline_mean, comp.pairs["B"].p_holm,
                  comp.pairs["B"].delta,
                  (comp.pairs["B"].ci_low, comp.pairs["B"].ci_high))
    # n=5 with exact Wilcoxon cannot reach p<0.05: claiming significance is
    # correctly rejected even though all point estimates favour the winner.
    checks = verify_claims([claim], comp, agg)
    assert not checks[0].ok
    assert any("significance" in r for r in checks[0].reasons)

    # Same claim without the significance assertion is admitted.
    factual = Claim("C1b", "P has lower mean RMSE", "test", "rmse", agg.mean,
                    "B", comp.pairs["B"].baseline_mean, comp.pairs["B"].p_holm,
                    comp.pairs["B"].delta,
                    (comp.pairs["B"].ci_low, comp.pairs["B"].ci_high),
                    asserts_significance=False)
    assert verify_claims([factual], comp, agg)[0].ok

    bad = Claim("C2", "exaggerated", "dev", "rmse", 0.5, "B", 0.9, 0.01, -0.9,
                (-1.0, -0.5))
    assert not verify_claims([bad], comp, agg)[0].ok


def test_end_to_end_protocol_in_process(tmp_path):
    def make_inst(seed, split):
        return Instance(seed, split, {"x": seed}, (seed * 2,), (True,))

    def algo(view, budget):
        budget.consume(2)
        return [view.inputs["x"] + 2]

    def score(inst, pred):
        return {"rmse": abs(pred[0] - inst.truth[0]),
                "mean_all": abs(pred[0] - inst.truth[0]), "coverage": 1.0}

    cfg = ProtocolConfig(splits={"dev": [1, 4], "validation": [11, 3], "test": [21, 4]},
                         restarts=1, budget=10, isolate=False)
    protocol = EvaluationProtocol(cfg, make_inst, score)
    study = protocol.study({"A": algo, "B": algo})
    assert study.selected in ("A", "B")
    assert study.comparison is not None
    checks = verify_claims([], study.comparison,
                           study.test[study.selected].aggregate("rmse"))
    paths = write_bundle(study, checks, str(tmp_path))
    assert len(paths) == 6
    assert all(__import__("os").path.exists(p) for p in paths)
