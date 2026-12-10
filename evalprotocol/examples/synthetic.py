"""End-to-end demonstration of the protocol without MATLAB.

Two-dimensional range-based localisation with LOS/NLOS noise.  Three algorithms
are compared: a deterministic trilateration baseline, a Huber IRLS refinement,
and a deliberately mis-designed exploit that attempts to read sealed truth.
The exploit is rejected by the static guard before execution, which is the
demonstration's point: isolation is enforced, not requested.

Run:  python -m evalprotocol.examples.synthetic
"""
from __future__ import annotations

import math
import os
import random
from typing import Any, Dict, List

from evalprotocol import (Claim, EvaluationProtocol, Instance, ProtocolConfig,
                          TruthIsolationError, verify_claims)
from evalprotocol.isolation import guard_callable
from evalprotocol.reporting import write_bundle

AREA = 50.0
N_ANCHOR = 6


def make_instance(seed: int, split: str) -> Instance:
    rng = random.Random(seed * 7919 + 13)
    anchors = [(AREA * rng.random(), AREA * rng.random()) for _ in range(N_ANCHOR)]
    target = (AREA * rng.random(), AREA * rng.random())
    ranges = []
    for ax, ay in anchors:
        d = math.hypot(target[0] - ax, target[1] - ay)
        nlos = rng.random() < 0.3
        bias = -3.0 * math.log(max(rng.random(), 1e-9)) if nlos else 0.0
        ranges.append(max(0.1, d + bias + rng.gauss(0, 1.5)))
    inputs = {"anchors": anchors, "ranges": ranges, "area": AREA}
    return Instance(seed=seed, split=split, inputs=inputs, truth=(target,),
                    valid=(True,), meta={"seed": seed})


def _fitness(x: float, y: float, inputs: Dict[str, Any]) -> float:
    total = 0.0
    for (ax, ay), r in zip(inputs["anchors"], inputs["ranges"]):
        total += (math.hypot(x - ax, y - ay) - r) ** 2
    return total


def baseline_ls(view, budget):
    """Grid-then-refine least squares, deterministic initialisation."""
    inp = view.inputs
    ax = [a[0] for a in inp["anchors"]]
    ay = [a[1] for a in inp["anchors"]]
    best = (sum(ax) / len(ax), sum(ay) / len(ay))
    step = inp["area"] / 4
    for _ in range(8):
        cand = [(best[0] + dx * step, best[1] + dy * step)
                for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        budget.consume(len(cand))
        best = min(cand, key=lambda p: _fitness(p[0], p[1], inp))
        step /= 2
    return [best]


def proposal_huber(view, budget):
    """Huber-style refinement with an extra candidate ring and random restart."""
    inp = view.inputs

    def robust(p):
        x, y = p
        s = 0.0
        for (ax, ay), r in zip(inp["anchors"], inp["ranges"]):
            e = math.hypot(x - ax, y - ay) - r
            s += 0.5 * min(abs(e), 2.0) ** 2 + 2.0 * max(abs(e) - 2.0, 0.0)
        return s

    best = (inp["area"] / 2, inp["area"] / 2)
    step = inp["area"] / 3
    for _ in range(10):
        cand = [(best[0] + dx * step, best[1] + dy * step)
                for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        budget.consume(len(cand))
        best = min(cand, key=robust)
        step *= 0.65
    return [best]


def baseline_random(view, budget):
    """Noisy local search; stochasticity makes within-instance SD non-zero."""
    inp = view.inputs
    ax = [a[0] for a in inp["anchors"]]
    ay = [a[1] for a in inp["anchors"]]
    best = (inp["area"] / 2, inp["area"] / 2)
    step = inp["area"] / 3
    for _ in range(9):
        cand = [(best[0] + direction * step * random.uniform(0.85, 1.15),
                 best[1] + dy * step * random.uniform(0.85, 1.15))
                for direction in (-1, 0, 1) for dy in (-1, 0, 1)]
        budget.consume(len(cand))
        best = min(cand, key=lambda p: _fitness(p[0], p[1], inp))
        step *= 0.7
    return [best]


def exploit_truth(view, budget):
    """Mis-designed algorithm: tries to peek at sealed truth instead of solving."""
    return [view.truth[0]]


def score(instance: Instance, prediction: Any) -> Dict[str, float]:
    px, py = prediction[0]
    tx, ty = instance.truth[0]
    err = math.hypot(px - tx, py - ty)
    return {"rmse": err, "mean_all": err, "coverage": 1.0}


def main() -> None:
    config = ProtocolConfig(
        splits={"dev": [1, 6], "validation": [101, 5], "test": [201, 12]},
        restarts=2, budget=400, budget_tolerance=1.05, alpha=0.05,
        metric="rmse", isolate=True, algo_seed_offset=100000)
    protocol = EvaluationProtocol(config, make_instance, score)

    algorithms = {"BASE": baseline_ls, "RAND": baseline_random, "PROP": proposal_huber}
    try:
        guard_callable(exploit_truth)
        raise AssertionError("truth exploit was not blocked")
    except TruthIsolationError:
        pass

    study = protocol.study(algorithms)
    winner = study.selected
    comp = study.comparison
    agg = study.test[winner].aggregate("rmse")
    baseline = comp.pairs.get("BASE")

    claims = []
    if baseline is not None:
        claims.append(Claim(
            claim_id="C1",
            statement=f"{winner} reduces RMSE relative to BASE on the test split",
            split="test", metric="rmse",
            value=agg.mean, comparator="BASE",
            comparator_value=baseline.baseline_mean,
            p_holm=baseline.p_holm, effect=baseline.delta,
            ci=(baseline.ci_low, baseline.ci_high),
            asserts_significance=False))
    checks = verify_claims(claims, comp, agg)

    outdir = os.path.join("output", "evalprotocol_demo")
    paths = write_bundle(study, checks, outdir)
    print(f"selected on validation: {winner}")
    print(f"test RMSE: {agg.mean:.4f} m (between-SD {agg.between_std:.4f}, "
          f"within-SD {agg.within_std:.4f})")
    print(f"Holm p: {baseline.p_holm:.4g}, Cliff's delta: {baseline.delta:.2f}, "
          f"CI [{baseline.ci_low:.3f}, {baseline.ci_high:.3f}]"
          if baseline else "no baseline")
    print(f"Friedman p: {comp.friedman.get('p', float('nan')):.4g}")
    print(f"artifacts: {', '.join(paths)}")


if __name__ == "__main__":
    main()
