"""Reproducibility manifest and claim ledger.

A claim is admitted only when its numbers resolve to a computed measurement in
the held-out comparison.  This closes the gap between "the code produced a
result" and "the manuscript says something the code did not measure".
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from . import __version__
from .comparator import Comparison
from .splits import SplitPlan
from .types import Aggregate

_TOL = 1e-6


def _close(a: float, b: float, tol: float = _TOL) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    except (TypeError, ValueError):
        return False


@dataclass
class Claim:
    """A quantitative statement that must be backed by a test-set measurement."""

    claim_id: str
    statement: str
    split: str
    metric: str
    value: float
    comparator: str
    comparator_value: float
    p_holm: float
    effect: float
    ci: Tuple[float, float]
    asserts_significance: bool = True


@dataclass
class ClaimCheck:
    claim_id: str
    ok: bool
    reasons: List[str]


def verify_claims(claims: Sequence[Claim], comparison: Comparison,
                  winner_aggregate: Aggregate) -> List[ClaimCheck]:
    """Check that every claim is numerically consistent with the comparison."""
    checks = []
    for c in claims:
        reasons = []
        if c.split != comparison.split:
            reasons.append(f"split {c.split} != reported split {comparison.split}")
        if c.metric != comparison.metric:
            reasons.append(f"metric {c.metric} != reported metric {comparison.metric}")
        if not _close(c.value, winner_aggregate.mean):
            reasons.append(f"value {c.value} != measured mean {winner_aggregate.mean}")
        pair = comparison.pairs.get(c.comparator)
        if pair is None:
            reasons.append(f"comparator {c.comparator} absent from comparison")
        else:
            if not _close(c.comparator_value, pair.baseline_mean):
                reasons.append("comparator value != measured baseline mean")
            if not _close(c.p_holm, pair.p_holm):
                reasons.append("p_holm != corrected p-value")
            if not _close(c.effect, pair.delta):
                reasons.append("effect size != measured Cliff's delta")
            if c.ci != pair.ci_low and not (_close(c.ci[0], pair.ci_low)
                                            and _close(c.ci[1], pair.ci_high)):
                reasons.append("CI != measured bootstrap CI")
            if c.asserts_significance:
                if not pair.significant:
                    reasons.append("claims significance but Holm-corrected p is not significant")
                if not (pair.diff < 0 and pair.ci_high < 0):
                    reasons.append("claims improvement but paired CI includes no improvement")
        checks.append(ClaimCheck(c.claim_id, not reasons, reasons))
    return checks


def _sha(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_manifest(plan: SplitPlan, config: Mapping[str, Any],
                   sources: Mapping[str, str],
                   results: Mapping[str, Mapping[str, Aggregate]],
                   extra: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    """Freeze configuration, code hashes, environment and measured aggregates."""
    manifest = {
        "schema": "evalprotocol/manifest/1",
        "version": __version__,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "splits": {name: [spec.seeds[0], spec.seeds[-1], len(spec.seeds)]
                   for name, spec in plan.splits.items()},
        "config": dict(config),
        "algorithm_source_sha256": {
            name: hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
            for name, src in sources.items()},
        "results": {
            alg: {split: agg.as_row() for split, agg in splits.items()}
            for alg, splits in results.items()},
        "config_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16],
    }
    if extra:
        manifest["extra"] = dict(extra)
    return manifest


def audit_markdown(checks: Sequence[ClaimCheck], manifest: Mapping[str, Any]) -> str:
    """Render an audit report that a reviewer can read without running code."""
    lines = ["# Claim audit report", "",
             f"Generated: {manifest.get('timestamp', 'unknown')}", "",
             f"Protocol version: {__version__}", "",
             "| Claim | Status | Reason |", "|---|---|---|"]
    for c in checks:
        reasons = "; ".join(c.reasons) if c.reasons else "all checks passed"
        lines.append(f"| {c.claim_id} | {'PASS' if c.ok else 'REJECT'} | {reasons} |")
    lines += ["", "## Manifest", "", "```json",
              json.dumps(manifest, ensure_ascii=False, indent=2), "```"]
    return "\n".join(lines) + "\n"
