"""EvalProtocol: an executable, truth-isolated evaluation protocol for stochastic algorithms.

The package is intentionally independent of MATLAB and of any particular domain.
It provides primitives, not opinions: problems supply instances and a scorer,
algorithms supply a ``solve(view, budget)`` callable, and the protocol enforces
truth isolation, paired splits, budget accounting, conditional metrics,
multiple-comparison-corrected inference, and claim auditing.

Version 0.1.0 — research prototype.
"""

__version__ = "0.1.0"

from .types import (Aggregate, AlgorithmResult, BudgetExceeded, BudgetMeter,
                    CountedEvaluator, Instance, PairwiseResult, ProblemView,
                    ScoreMap, TrialResult, TruthIsolationError)
from .splits import SplitPlan, SplitSpec
from .runner import EvaluationProtocol, ProtocolConfig, StudyResult
from .audit import Claim, ClaimCheck, build_manifest, verify_claims
from .comparator import Comparison, compare

__all__ = [
    "Aggregate", "AlgorithmResult", "BudgetExceeded", "BudgetMeter",
    "CountedEvaluator", "Instance", "PairwiseResult", "ProblemView",
    "ScoreMap", "TrialResult", "TruthIsolationError", "SplitPlan", "SplitSpec",
    "EvaluationProtocol", "ProtocolConfig", "StudyResult", "Claim",
    "ClaimCheck", "build_manifest", "verify_claims", "Comparison", "compare",
]
