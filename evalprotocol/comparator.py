"""Winner-versus-baseline comparison on a held-out split."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping

from .inference import (align_paired, cliffs_delta, effect_magnitude, friedman_test,
                        holm_adjust, paired_diff_ci, wilcoxon_signed_rank)
from .types import AlgorithmResult, PairwiseResult


@dataclass
class Comparison:
    winner: str
    split: str
    metric: str
    alpha: float
    pairs: Dict[str, PairwiseResult] = field(default_factory=dict)
    friedman: Dict = field(default_factory=dict)

    def significant_wins(self) -> list:
        return [name for name, p in self.pairs.items()
                if p.significant and p.diff < 0]

    def as_rows(self) -> list:
        rows = []
        for name, p in self.pairs.items():
            rows.append([
                name, f"{p.baseline_mean:.4f}", f"{p.improvement_pct:.1f}",
                f"{p.p_raw:.4g}", f"{p.p_holm:.4g}",
                f"{p.delta:.2f} ({p.magnitude})",
                f"[{p.ci_low:.3f}, {p.ci_high:.3f}]",
                "yes" if p.significant else "no", str(p.n)])
        return rows


def compare(winner: AlgorithmResult,
            baselines: Mapping[str, AlgorithmResult],
            metric: str = "rmse", alpha: float = 0.05,
            n_boot: int = 2000) -> Comparison:
    """Paired Wilcoxon + Holm correction, Cliff's delta and paired bootstrap CI.

    All inputs must come from the same (held-out) split.  Pairing is by seed:
    instances are identical across algorithms, so scenario difficulty is a
    shared nuisance factor that paired inference removes.
    """
    wm = winner.primary_map(metric)
    out = Comparison(winner.name, winner.split, metric, alpha)
    names, raw_ps = [], []
    for name, base in baselines.items():
        bm = base.primary_map(metric)
        x, y, seeds = align_paired(wm, bm)
        if len(seeds) < 3:
            continue
        stat, p = wilcoxon_signed_rank(x, y)
        names.append(name)
        raw_ps.append(p)
        diff, lo, hi = paired_diff_ci(x, y, n_boot=n_boot)
        delta = cliffs_delta(x, y)
        out.pairs[name] = PairwiseResult(
            baseline=name, winner_mean=sum(x) / len(x),
            baseline_mean=sum(y) / len(y),
            improvement_pct=(sum(y) / len(y) - sum(x) / len(x)) / (sum(y) / len(y)) * 100,
            stat=stat, p_raw=p, p_holm=p, significant=False,
            delta=delta, magnitude=effect_magnitude(delta),
            diff=diff, ci_low=lo, ci_high=hi, n=len(seeds))
    for name, p_adj in zip(names, holm_adjust(raw_ps)):
        out.pairs[name].p_holm = p_adj
        out.pairs[name].significant = bool(p_adj == p_adj and p_adj < alpha)
    all_maps = {winner.name: wm}
    all_maps.update({n: b.primary_map(metric) for n, b in baselines.items()})
    out.friedman = friedman_test(all_maps)
    return out
