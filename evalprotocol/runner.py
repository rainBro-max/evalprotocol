"""Protocol orchestrator: dev design -> validation selection -> test reporting.

The split roles are hard-coded in the execution order.  A user cannot
accidentally report the dev split: ``report()`` requires the test split.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .audit import build_manifest
from .comparator import Comparison, compare
from .inference import align_paired
from .isolation import InProcessExecutor, IsolatedExecutor, guard_callable
from .splits import SplitPlan
from .types import (Aggregate, AlgorithmResult, Instance, ProblemView,
                    TrialResult, TruthIsolationError)


@dataclass
class ProtocolConfig:
    """All knobs that affect a comparison; frozen into the manifest."""

    splits: Mapping[str, Sequence[int]]
    restarts: int = 1
    budget: int = 9000
    budget_tolerance: float = 1.05
    alpha: float = 0.05
    metric: str = "rmse"
    isolate: bool = True
    algo_seed_offset: int = 100000
    restart_stride: int = 7919
    min_success_ratio: float = 0.7
    description: str = ""

    def __post_init__(self):
        if self.restarts < 1:
            raise ValueError("restarts must be >= 1")
        if self.budget < 1:
            raise ValueError("budget must be >= 1")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0,1)")


@dataclass
class StudyResult:
    """Everything needed to reproduce and audit one study."""

    plan: SplitPlan
    config: ProtocolConfig
    dev: Dict[str, AlgorithmResult] = field(default_factory=dict)
    validation: Dict[str, AlgorithmResult] = field(default_factory=dict)
    test: Dict[str, AlgorithmResult] = field(default_factory=dict)
    selected: str = ""
    comparison: Optional[Comparison] = None
    sources: Dict[str, str] = field(default_factory=dict)

    @property
    def aggregates(self) -> Dict[str, Dict[str, Aggregate]]:
        return {
            split_name: {name: r.aggregate(self.config.metric) for name, r in split.items()}
            for split_name, split in (("dev", self.dev), ("validation", self.validation),
                                      ("test", self.test)) if split}

    def manifest(self, extra: Mapping[str, Any] | None = None) -> Dict[str, Any]:
        return build_manifest(self.plan, self.config.__dict__, self.sources,
                              self.aggregates, extra)


class EvaluationProtocol:
    """Execute algorithms through a truth-isolated, paired evaluation protocol."""

    def __init__(self, config: ProtocolConfig,
                 instance_factory: Callable[[int, str], Instance],
                 scorer: Callable[[Instance, Any], Dict[str, float]]):
        self.config = config
        self.plan = SplitPlan.from_ranges(config.splits)
        self.scorer = scorer
        self._instances: Dict[str, Dict[int, Instance]] = {}
        for split_name, spec in self.plan.splits.items():
            instances = {}
            for seed in spec.seeds:
                inst = instance_factory(seed, split_name)
                if inst.seed != seed or inst.split != split_name:
                    raise ValueError("instance_factory must echo seed and split")
                instances[seed] = inst
            self._instances[split_name] = instances

    def instances(self, split: str) -> Dict[int, Instance]:
        return self._instances[split]

    def evaluate(self, name: str, algorithm: Callable, split: str,
                 isolate: Optional[bool] = None) -> AlgorithmResult:
        """Run one algorithm on one split with restarts; truth stays in the parent."""
        if split not in self._instances:
            raise KeyError(f"unknown split: {split}")
        source = guard_callable(algorithm)
        use_isolation = self.config.isolate if isolate is None else isolate
        instances = self._instances[split]
        tasks: List[tuple] = []
        task_ids: Dict[Any, tuple] = {}
        for seed, inst in sorted(instances.items()):
            for rep in range(self.config.restarts):
                rng_seed = (seed + self.config.algo_seed_offset
                            + rep * self.config.restart_stride)
                tid = (seed, rep)
                task_ids[tid] = (seed, rep)
                tasks.append((tid, ProblemView(copy.deepcopy(inst.inputs)), rng_seed))
        executor_cls = IsolatedExecutor if use_isolation else InProcessExecutor
        with executor_cls() as executor:
            outcomes = executor.run(algorithm, tasks, self.config.budget,
                                    self.config.budget_tolerance)
        if "__executor__" in outcomes:
            raise RuntimeError(outcomes["__executor__"].error)

        result = AlgorithmResult(name=name, split=split)
        for seed in sorted(instances):
            inst = instances[seed]
            per_restart: List[Dict[str, float]] = []
            for rep in range(self.config.restarts):
                trial: TrialResult = outcomes[(seed, rep)]
                if not trial.ok or trial.score is None or "prediction" not in trial.score:
                    result.error_by_seed[seed] = trial.error
                    continue
                # Scoring happens in the parent, with sealed truth and the
                # instance-level validity mask.  Algorithms never see either.
                score = self.scorer(inst, trial.score["prediction"])
                per_restart.append(score)
            if per_restart:
                result.by_seed[seed] = per_restart
                nfe = [outcomes[(seed, r)].nfe for r in range(self.config.restarts)
                       if outcomes[(seed, r)].ok]
                rt = [outcomes[(seed, r)].runtime for r in range(self.config.restarts)
                      if outcomes[(seed, r)].ok]
                if nfe:
                    result.nfe_by_seed[seed] = sum(nfe) / len(nfe)
                if rt:
                    result.runtime_by_seed[seed] = sum(rt) / len(rt)
            else:
                result.failed_seeds.append(seed)
        total = len(instances)
        if len(result.by_seed) / max(1, total) < self.config.min_success_ratio:
            raise RuntimeError(
                f"{name}: only {len(result.by_seed)}/{total} instances succeeded "
                f"(minimum {self.config.min_success_ratio:.0%})")
        return result

    def evaluate_batch(self, name: str, split: str,
                       by_seed: Mapping[int, List[Dict[str, float]]],
                       nfe_by_seed: Optional[Mapping[int, float]] = None,
                       runtime_by_seed: Optional[Mapping[int, float]] = None,
                       source_label: str = "<batch adapter>") -> AlgorithmResult:
        """Ingest externally produced scores (e.g. a MATLAB batch runner).

        The adapter must guarantee the same isolation, split and budget rules;
        the protocol cannot re-inspect a black-box batch at runtime.
        """
        result = AlgorithmResult(name=name, split=split,
                                 meta={"source": source_label})
        for seed, scores in by_seed.items():
            if scores:
                result.by_seed[int(seed)] = [dict(s) for s in scores]
        for seed in self.plan.seeds_of(split):
            if int(seed) not in result.by_seed:
                result.failed_seeds.append(int(seed))
        if nfe_by_seed:
            result.nfe_by_seed = {int(k): float(v) for k, v in nfe_by_seed.items()}
        if runtime_by_seed:
            result.runtime_by_seed = {int(k): float(v) for k, v in runtime_by_seed.items()}
        total = len(self._instances[split])
        if len(result.by_seed) / max(1, total) < self.config.min_success_ratio:
            raise RuntimeError(f"{name}: batch success ratio below minimum")
        self.sources[name] = source_label
        return result

    def study(self, algorithms: Mapping[str, Callable],
              selection: str = "dev",
              top_k: int = 1) -> StudyResult:
        """Full dev -> validation -> test flow with selection/report separation."""
        study = StudyResult(self.plan, self.config)
        for name, algo in algorithms.items():
            study.sources[name] = guard_callable(algo)
            study.dev[name] = self.evaluate(name, algo, "dev")
        metric = self.config.metric
        ranked = sorted(study.dev, key=lambda n: study.dev[n].aggregate(metric).mean)
        pool = ranked[:max(1, top_k)]
        study.validation = {n: self.evaluate(n, algorithms[n], "validation") for n in pool}
        study.selected = min(
            study.validation,
            key=lambda n: study.validation[n].aggregate(metric).mean)
        for name, algo in algorithms.items():
            study.test[name] = self.evaluate(name, algo, "test")
        study.comparison = compare(
            study.test[study.selected],
            {n: r for n, r in study.test.items() if n != study.selected},
            metric=metric, alpha=0.05)
        return study
