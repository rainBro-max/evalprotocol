"""Adapter for the existing MATLAB WSN/NLOS localization testbed.

The adapter does not reimplement the simulator.  It maps the project's
``config.yaml`` seed ranges onto :class:`ProtocolConfig` and converts MATLAB
batch output into per-instance score maps, so the same audit and inference
machinery applies to the real WSN study.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from ..runner import ProtocolConfig
from ..types import Instance


def protocol_config_from_yaml(cfg: Mapping[str, Any]) -> ProtocolConfig:
    """Map the project's dev/validation/test seed ranges into a protocol config."""
    sim = cfg.get("simulation", {}) or {}
    ev = cfg.get("evaluation", {}) or {}
    splits = {
        "dev": [sim.get("base_seed", 1), sim.get("repeat_times", 10)],
        "test": [ev.get("test_base_seed", 1001), ev.get("test_repeat_times", 50)],
    }
    val_repeat = int(ev.get("validation_repeat_times", 0))
    if val_repeat > 0:
        splits["validation"] = [ev.get("validation_base_seed", 2001), val_repeat]
    return ProtocolConfig(
        splits=splits,
        restarts=int(sim.get("restarts", 1)),
        budget=int(sim.get("nfe_budget", 9000)),
        budget_tolerance=float(sim.get("nfe_tolerance", 1.05)),
        metric="rmse",
        isolate=False,  # MATLAB batch runs in its own process already
        algo_seed_offset=int(sim.get("algo_seed_offset", 100000)),
    )


def matlab_batch_scores(res: Mapping[str, Any]) -> Dict[int, List[Dict[str, float]]]:
    """Convert ``run_simulation_repeat`` output to per-seed restart score maps.

    ``res['rows_by_seed']`` stores restart-averaged metrics per seed.  When
    per-restart rows are available in ``per_restart`` they are used verbatim;
    otherwise one restart-averaged score is emitted, which is conservative for
    paired inference.
    """
    by_seed: Dict[int, List[Dict[str, float]]] = {}
    per_restart = res.get("per_restart") or {}
    if per_restart:
        for seed, rows in per_restart.items():
            by_seed[int(seed)] = [{k: float(v) for k, v in r.items() if k != "seed"}
                                  for r in rows]
        return by_seed
    for seed, row in sorted(res.get("rows_by_seed", {}).items()):
        score = {}
        for key in ("rmse", "rmse_all", "runtime", "coverage"):
            try:
                score[key] = float(row[key])
            except (KeyError, TypeError, ValueError):
                continue
        if score:
            by_seed[int(seed)] = [score]
    return by_seed


def wsn_score(instance: Instance, prediction: Any) -> Dict[str, float]:
    """Score a WSN prediction with truth and validity held by the protocol.

    Mirrors ``log_result.m``: conditional RMSE over locally identifiable nodes,
    plus an all-node RMSE and the instance coverage.
    """
    import numpy as np

    pred = np.asarray(prediction, dtype=float)
    truth = np.asarray(instance.truth, dtype=float)
    if pred.shape != truth.shape:
        raise ValueError(f"prediction {pred.shape} != truth {truth.shape}")
    err = np.sqrt(np.sum((pred - truth) ** 2, axis=1))
    valid = np.asarray(instance.valid, dtype=bool)
    if valid.shape[0] != err.shape[0]:
        raise ValueError("validity mask length mismatch")
    if not np.any(valid):
        raise ValueError("no locally identifiable node in this instance")
    return {
        "rmse": float(np.sqrt(np.mean(err[valid] ** 2))),
        "mean_all": float(np.sqrt(np.mean(err ** 2))),
        "coverage": float(np.mean(valid.astype(float))),
    }


def wsn_instance_factory(seed: int, split: str) -> Instance:
    """Build a paired WSN instance for a seed without MATLAB.

    The public inputs are anchor coordinates and noisy ranges; the sealed truth
    is the unknown-node coordinate matrix.  Mirrors ``scene_params.m``.
    """
    import numpy as np

    rng = np.random.default_rng((seed, split).__hash__() % (2 ** 32))
    area = 100.0
    anchors = area * rng.random((15, 2))
    unknown = area * rng.random((85, 2))
    truth_anchors = anchors.copy()
    anchors = np.clip(anchors + 0.3 * rng.standard_normal(anchors.shape), 0, area)
    dist_true = np.linalg.norm(unknown[:, None, :] - truth_anchors[None, :, :], axis=2)
    p_nlos = np.minimum(0.95, 0.10 + 0.0025 * dist_true)
    is_nlos = rng.random(dist_true.shape) < p_nlos
    bias = -3.0 * np.log(np.maximum(rng.random(dist_true.shape), 1e-12))
    neg = rng.random(dist_true.shape) < 0.25
    bias = np.where(neg, -bias, bias)
    sigma = np.where(is_nlos, 4.0, 2.0)
    noisy = dist_true + np.where(is_nlos, bias, 0.0) + sigma * rng.standard_normal(dist_true.shape)
    noisy = np.maximum(noisy, 0.1)
    noisy[dist_true > 50] = np.inf
    valid = np.sum(np.isfinite(noisy), axis=1) >= 3
    return Instance(seed=seed, split=split,
                    inputs={"anchor_pos": anchors, "dist_noisy": noisy, "area_len": area,
                            "unknown_num": unknown.shape[0], "anchor_num": anchors.shape[0]},
                    truth=unknown, valid=valid.tolist(),
                    meta={"generator": "wsn_adapter/1"})
