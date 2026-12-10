"""Render protocol-compliant tables and a methods section for a manuscript."""
from __future__ import annotations

from typing import Any, Mapping

from .audit import ClaimCheck, audit_markdown
from .comparator import Comparison
from .runner import StudyResult


def _fmt(v: float, d: int = 3) -> str:
    return "n/a" if v != v else f"{v:.{d}f}"


def main_table(study: StudyResult, split: str = "test") -> str:
    """Booktabs-style LaTeX table: means, two stds, cost, coverage."""
    results = getattr(study, split)
    metric = study.config.metric
    lines = [
        "\\begin{table}[t]", "\\centering",
        f"\\caption{{Results on the {split} split (paired instances, "
        f"{study.config.restarts} restarts).}}",
        "\\label{tab:main}}",
        "\\begin{tabular}{lrrrrrr}", "\\toprule",
        "Algorithm & Mean & Between-SD & Within-SD & NFE & Coverage & Runtime \\\\",
        "\\midrule",
    ]
    for name in sorted(results, key=lambda n: results[n].aggregate(metric).mean):
        a = results[name].aggregate(metric)
        lines.append(
            f"{name} & {_fmt(a.mean)} & {_fmt(a.between_std)} & {_fmt(a.within_std)} "
            f"& {_fmt(a.nfe, 0)} & {_fmt(a.coverage)} & {_fmt(a.runtime)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def stats_table(comparison: Comparison) -> str:
    """LaTeX table with corrected p-values, effect sizes and paired CIs."""
    lines = [
        "\\begin{table}[t]", "\\centering",
        "\\caption{Paired inference on the test split (Wilcoxon, Holm-adjusted).}",
        "\\label{tab:stats}}",
        "\\begin{tabular}{lrrrrrr}", "\\toprule",
        "Baseline & Improv.\\ \\% & $p$ & $p_{\\mathrm{Holm}}$ & Cliff's $\\delta$ "
        "& 95\\% CI of $\\Delta$ & Sig. \\\\", "\\midrule",
    ]
    for name, p in comparison.pairs.items():
        lines.append(
            f"{name} & {_fmt(p.improvement_pct, 1)} & {_fmt(p.p_raw, 4)} "
            f"& {_fmt(p.p_holm, 4)} & {_fmt(p.delta, 2)} "
            f"& [{_fmt(p.ci_low)}, {_fmt(p.ci_high)}] "
            f"& {'yes' if p.significant else 'no'} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def methods_section(study: StudyResult) -> str:
    """Auto-generate a methods paragraph directly from the executed config."""
    cfg = study.config
    f = study.comparison.friedman if study.comparison else {}
    parts = [
        "All algorithms were evaluated through an executable protocol that keeps "
        "ground truth sealed from the algorithm. Each algorithm received only a "
        "view of public inputs; scoring was performed in the parent process "
        f"{'or a child process with no access to sealed state ' if cfg.isolate else ''}"
        "using the instance-level validity mask.",
        f"Instances were paired across algorithms and partitioned into disjoint "
        f"splits ({study.plan.describe()}). Algorithms were selected on the "
        "development split, confirmed on an independent validation split, and "
        "reported once on a held-out test split.",
        f"Each instance was repeated {cfg.restarts} time(s) with independent random "
        f"streams; the between-instance standard deviation quantifies scenario "
        "difficulty, whereas the within-instance standard deviation quantifies "
        "algorithm stochasticity.",
        f"Every objective evaluation was charged to a hard budget of "
        f"{cfg.budget} evaluations per instance (tolerance {cfg.budget_tolerance}).",
        f"Coverage was computed from the validity mask and is a property of the "
        f"instance set, identical for all algorithms; the primary metric "
        f"'{cfg.metric}' was conditional on valid targets.",
        f"Pairwise comparisons used the two-sided Wilcoxon signed-rank test on "
        f"paired seeds, Holm correction across {len(study.comparison.pairs) if study.comparison else 0} "
        "baselines, Cliff's delta, and a paired bootstrap 95% interval with a "
        "fixed seed; a Friedman test assessed overall rank differences"
        + (f" (statistic {_fmt(f.get('stat', float('nan')), 2)}, "
           f"p {_fmt(f.get('p', float('nan')), 4)})" if f else "")
        + ".",
    ]
    return "\n\n".join(parts)


def write_bundle(study: StudyResult, checks: list, outdir: str) -> list:
    """Persist tables, audit and manifest in one reproducible directory."""
    import json
    import os

    os.makedirs(outdir, exist_ok=True)
    paths = []
    manifest = study.manifest()
    artifacts = {
        "table_main.tex": main_table(study, "test"),
        "table_stats.tex": stats_table(study.comparison) if study.comparison else "",
        "methods.md": methods_section(study),
        "audit.md": audit_markdown(checks, manifest),
        "manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    }
    for name, text in artifacts.items():
        path = os.path.join(outdir, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        paths.append(path)
    # Per-instance raw data: the audit unit.
    raw_path = os.path.join(outdir, "raw_results.csv")
    with open(raw_path, "w", encoding="utf-8") as fh:
        fh.write("split,algorithm,seed,restart,metric,nfe,runtime\n")
        for split_name in ("dev", "validation", "test"):
            split = getattr(study, split_name)
            for name, res in split.items():
                for seed in sorted(res.by_seed):
                    for rep, score in enumerate(res.by_seed[seed]):
                        fh.write(f"{split_name},{name},{seed},{rep},"
                                 f"{score.get(study.config.metric, '')},"
                                 f"{res.nfe_by_seed.get(seed, '')},"
                                 f"{res.runtime_by_seed.get(seed, '')}\n")
    paths.append(raw_path)
    return paths
