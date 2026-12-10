"""Core value types shared by every module.

Design rule: the truth is a private field of :class:`Instance` and is never
inside :class:`ProblemView`, the only object handed to an algorithm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ScoreMap = Dict[str, float]


@dataclass(frozen=True)
class ProblemView:
    """Everything an algorithm is allowed to observe.

    Deliberately has no ``__dict__`` of its own for truth: ``inputs`` is the
    sole payload.  A deep copy is made for every trial so an algorithm cannot
    mutate shared state that the scorer later reads.
    """

    inputs: Any

    def __repr__(self) -> str:  # avoid accidentally printing secrets
        return f"ProblemView(inputs=<{type(self.inputs).__name__}>)"


@dataclass(frozen=True)
class Instance:
    """One paired problem instance.

    ``valid`` marks targets that are locally identifiable from the public
    inputs (e.g. a node with at least three usable links).  Coverage is a
    property of the instance, not of the algorithm: every algorithm sees the
    same mask, so differences in ``mean(valid)`` cannot be credited to an
    algorithm.
    """

    seed: int
    split: str
    inputs: Any
    truth: Any
    valid: Sequence[bool] = field(default_factory=lambda: (True,))
    meta: Mapping[str, Any] = field(default_factory=dict)


class BudgetExceeded(RuntimeError):
    """Raised when an algorithm consumes more function evaluations than allowed."""


class TruthIsolationError(RuntimeError):
    """Raised by the static guard when an algorithm may access sealed state."""


@dataclass
class BudgetMeter:
    """Runtime function-evaluation counter with a hard cap.

    Every evaluation of a shared objective must pass through ``consume``.
    ``limit = cap * tolerance`` leaves room for structurally necessary extra
    evaluations (initialisation, elite replacement) without weakening the cap.
    """

    cap: int
    tolerance: float = 1.0
    used: float = 0.0

    @property
    def limit(self) -> float:
        return self.cap * self.tolerance

    def consume(self, n: float = 1.0) -> float:
        self.used += float(n)
        if self.used > self.limit:
            raise BudgetExceeded(
                f"budget exceeded: {self.used:.0f} > {self.limit:.0f} "
                f"(cap {self.cap}, tolerance {self.tolerance})")
        return self.used


@dataclass
class CountedEvaluator:
    """Wrap an objective so each call is charged to the budget.

    A row of ``n`` candidate points is charged ``n`` evaluations, matching the
    convention used by population and local search algorithms alike.
    """

    fn: Any
    budget: BudgetMeter

    def __call__(self, candidates: Any) -> Any:
        try:
            n = len(candidates)
        except TypeError:
            n = 1
        self.budget.consume(max(1, n))
        return self.fn(candidates)


@dataclass
class TrialResult:
    """Outcome of one (instance, restart) execution."""

    ok: bool
    score: Optional[ScoreMap] = None
    nfe: float = 0.0
    runtime: float = 0.0
    error: str = ""


@dataclass
class Aggregate:
    """Aggregated statistics for one algorithm on one split.

    ``between_std`` is the sample std of per-instance means and reflects
    instance difficulty.  ``within_std`` is the mean of per-instance restart
    stds and reflects the algorithm's own stochasticity.  Confusing the two
    is a common flaw in simulation studies; the protocol keeps them separate.
    """

    mean: float
    between_std: float
    within_std: float
    mean_all: float
    coverage: float
    nfe: float
    runtime: float
    n_instances: int
    n_restarts: int
    failed_instances: int
    metric: str

    def as_row(self) -> Dict[str, Any]:
        return {
            "mean": self.mean, "between_std": self.between_std,
            "within_std": self.within_std, "mean_all": self.mean_all,
            "coverage": self.coverage, "nfe": self.nfe,
            "runtime": self.runtime, "n": self.n_instances,
            "restarts": self.n_restarts, "failed": self.failed_instances,
        }


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _pstd(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _sstd(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def aggregate_trials(by_seed: Mapping[int, List[ScoreMap]],
                     metric: str,
                     n_restarts: int,
                     nfe_by_seed: Optional[Mapping[int, float]] = None,
                     runtime_by_seed: Optional[Mapping[int, float]] = None,
                     failed_seeds: Optional[Sequence[int]] = None) -> Aggregate:
    """Collapse per-instance/restart score maps into one :class:`Aggregate`."""
    per_seed, per_seed_all, cov, within = [], [], [], []
    for seed in sorted(by_seed):
        trials = by_seed[seed]
        if not trials:
            continue
        per_seed.append(_mean([float(t[metric]) for t in trials if metric in t]))
        if "mean_all" in trials[0]:
            per_seed_all.append(_mean([float(t.get("mean_all", t[metric]))
                                       for t in trials]))
        if "coverage" in trials[0]:
            cov.append(_mean([float(t["coverage"]) for t in trials]))
        within.append(_pstd([float(t[metric]) for t in trials if metric in t]))
    nfe_vals = [float(v) for v in (nfe_by_seed or {}).values()]
    rt_vals = [float(v) for v in (runtime_by_seed or {}).values()]
    return Aggregate(
        mean=_mean(per_seed), between_std=_sstd(per_seed),
        within_std=_mean(within), mean_all=_mean(per_seed_all) if per_seed_all else float("nan"),
        coverage=_mean(cov) if cov else float("nan"),
        nfe=_mean(nfe_vals) if nfe_vals else float("nan"),
        runtime=_mean(rt_vals) if rt_vals else float("nan"),
        n_instances=len(per_seed), n_restarts=n_restarts,
        failed_instances=len(failed_seeds or ()), metric=metric)


@dataclass
class AlgorithmResult:
    """Raw, per-instance results: the audit unit of the protocol."""

    name: str
    split: str
    by_seed: Dict[int, List[ScoreMap]] = field(default_factory=dict)
    nfe_by_seed: Dict[int, float] = field(default_factory=dict)
    runtime_by_seed: Dict[int, float] = field(default_factory=dict)
    failed_seeds: List[int] = field(default_factory=list)
    error_by_seed: Dict[int, str] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def primary_map(self, metric: str = "rmse") -> Dict[int, float]:
        """Per-instance mean over restarts, used for paired inference."""
        out = {}
        for seed, trials in self.by_seed.items():
            vals = [float(t[metric]) for t in trials if metric in t]
            if vals:
                out[seed] = _mean(vals)
        return out

    def aggregate(self, metric: str = "rmse") -> Aggregate:
        n_restarts = max((len(v) for v in self.by_seed.values()), default=1)
        return aggregate_trials(self.by_seed, metric, n_restarts,
                                self.nfe_by_seed, self.runtime_by_seed,
                                self.failed_seeds)


@dataclass
class PairwiseResult:
    """One winner-vs-baseline comparison with effect size and interval."""

    baseline: str
    winner_mean: float
    baseline_mean: float
    improvement_pct: float
    stat: float
    p_raw: float
    p_holm: float
    significant: bool
    delta: float
    magnitude: str
    diff: float
    ci_low: float
    ci_high: float
    n: int
