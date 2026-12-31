"""Paper figures for the design-effect / resolvability study.

Produces five vector figures (PDF + 300-dpi PNG) in ``output/figures`` from the
result JSON written by the study scripts:

    fig1_design_effect   cell-level DEFF and n_eff vs rows (both tracks)
    fig2_granularity     ICC ladder with cluster-bootstrap intervals
    fig3_bootstrap       iid-bootstrap coverage and sd-ratio vs theory
    fig4_resolvability   region where the exact paired test can reject at all
    fig5_mde             smallest detectable improvement against units
    fig6_design_equation rows frontier and the positive control across k units
    fig7_leaderboard      critical-difference diagram and rank stability
    fig8_nomogram         design nomogram: units vs detectable improvement
    fig9_cross_domain     UCI HAR: n_eff per classifier and the p-value ladder

Run:  python -m evalprotocol.examples.make_figures
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from evalprotocol.power import mde_paired  # noqa: E402
from evalprotocol.theory import min_pairs  # noqa: E402

OUTDIR = os.path.join("output", "figures")
DESIGN = os.path.join("output", "evalprotocol_design", "design_effect.json")
DESIGN_PUBLIC = os.path.join("output", "evalprotocol_design_public", "design_effect.json")
GRAN = os.path.join("output", "evalprotocol_design", "granularity_icc.json")
DESIGN_EQ = os.path.join("output", "evalprotocol_design", "design_equation.json")
POSITIVE = os.path.join("output", "evalprotocol_design", "positive_case.json")
RANK = os.path.join("output", "evalprotocol_design", "ranking.json")
CROSS = os.path.join("output", "evalprotocol_design", "cross_domain.json")

DS_ORDER = ["acl_uwb", "acl_ble", "uji", "uci402"]
DS_LABEL = {"acl_uwb": "ACL UWB", "acl_ble": "ACL BLE",
            "uji": "UJIIndoorLoc", "uci402": "UCI-402"}
SHADE = ["#3b6ea5", "#c46a3f", "#4c8a5a", "#7a5ea8"]
INK = "#222222"
GRID = "#cccccc"

RC = {
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 120, "savefig.bbox": "tight",
}


def _load(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _save(fig, stem: str, outdir: str) -> List[str]:
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, f"{stem}.{ext}")
        fig.savefig(p, dpi=300)
        paths.append(p)
    plt.close(fig)
    return paths


def _cells(study: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for c in study["cases"]:
        for algo, v in c["algorithms"].items():
            ab = v.get("abs")
            if not ab:
                continue
            rows.append({
                "dataset": c["dataset"], "algo": algo,
                "deff": ab["deff"], "n_eff": ab["n_eff"],
                "n_rows": ab["n_rows"], "icc": ab["icc"],
                "se_inflation": ab["se_inflation"],
                "coverage_iid": v["bootstrap"]["coverage_iid"],
                "sd_ratio": v["bootstrap"]["sd_ratio_iid_over_cluster"],
                "theory_ratio": v["bootstrap"]["theory_ratio"],
            })
    return rows


# --------------------------------------------------------------------------
# Figure 1: cell-level design effect (author track + public track overlay)
# --------------------------------------------------------------------------
def fig_design_effect(author, public, outdir):
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))

    ax = axes[0]
    cells = _cells(author)
    pub = _cells(public) if public else []
    medians = []
    for i, ds in enumerate(DS_ORDER):
        ys = [c["deff"] for c in cells if c["dataset"] == ds]
        xs = [i + (j % 7 - 3) * 0.055 - 0.10 for j in range(len(ys))]
        ax.scatter(xs, ys, s=14, color=SHADE[i], alpha=0.85, linewidths=0,
                   label="_nolegend_")
        if ys:
            m = sorted(ys)[len(ys) // 2]
            medians.append(m)
            ax.hlines(m, i - 0.28 - 0.10, i + 0.28 - 0.10, color=INK, lw=1.2)
        py = [c["deff"] for c in pub if c["dataset"] == ds]
        px = [i + (j % 5 - 2) * 0.05 + 0.10 for j in range(len(py))]
        ax.scatter(px, py, s=16, facecolors="none", edgecolors=SHADE[i],
                   linewidths=0.9, marker="D")
    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels([DS_LABEL[d] for d in DS_ORDER])
    ax.set_ylabel("design effect DEFF  (log scale)")
    ax.axhline(1.0, color=GRID, lw=0.8, ls=":")
    ax.set_title("(a) Every cell's design effect")
    ax.grid(axis="y", color=GRID, lw=0.4, alpha=0.6)
    for i, m in enumerate(medians):
        ax.annotate(f"{m:.0f}", xy=(i + 0.22, m), xytext=(2, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=6.5)
    ax.set_xlim(-0.45, 3.62)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="none", color=INK, ms=4,
                                  label="author track"),
                       plt.Line2D([], [], marker="D", ls="none", mfc="none",
                                  mec=INK, ms=4, label="public track")],
              loc="upper right", frameon=False, handletextpad=0.4)

    ax = axes[1]
    for c in cells:
        i = DS_ORDER.index(c["dataset"])
        ax.scatter(c["n_rows"], c["n_eff"], s=14, color=SHADE[i], alpha=0.85,
                   linewidths=0, label=DS_LABEL[c["dataset"]] if False else "_nolegend_")
    # The one cell whose n_eff sits orders of magnitude above the rest: RANSAC
    # on ACL BLE, where per-row inlier rejection removes the spatial correlation.
    # Label it, otherwise the text and the picture disagree.
    by_ne = sorted(cells, key=lambda c: c["n_eff"], reverse=True)
    if len(by_ne) > 1 and by_ne[0]["n_eff"] > 3.0 * by_ne[1]["n_eff"]:
        exc = by_ne[0]
        ax.annotate(f"{exc['algo']} on {DS_LABEL[exc['dataset']]}\n"
                    f"ICC {exc['icc']:.3f}, n_eff {exc['n_eff']:.0f}",
                    xy=(exc["n_rows"], exc["n_eff"]),
                    xytext=(0.97, 0.80), textcoords="axes fraction",
                    ha="right", va="top", fontsize=6.2, color="#444444",
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#777777"))
    xs = [c["n_rows"] for c in cells]
    lo, hi = min(xs) * 0.8, max(xs) * 1.3
    ax.plot([lo, hi], [lo, hi], color=GRID, lw=0.9, ls="--")
    ax.annotate("n_eff = rows", xy=(hi * 0.42, hi * 0.42), rotation=30,
                fontsize=6.5, color="#777777", ha="center", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([300, 1000, 3000])
    ax.set_xticklabels(["300", "1,000", "3,000"])
    ax.set_yticks([10, 30, 100, 300])
    ax.set_yticklabels(["10", "30", "100", "300"])
    ax.minorticks_off()
    ax.set_xlabel("test rows")
    ax.set_ylabel("effective sample size  n_eff")
    ax.set_title("(b) Rows are not independent units")
    ax.grid(color=GRID, lw=0.4, alpha=0.5)
    handles = [Patch(facecolor=SHADE[i], label=DS_LABEL[d])
               for i, d in enumerate(DS_ORDER)]
    ax.legend(handles=handles, loc="upper left", frameon=False,
              handlelength=0.9, borderaxespad=0.2)
    fig.tight_layout()
    return _save(fig, "fig1_design_effect", outdir)


# --------------------------------------------------------------------------
# Figure 2: granularity ladder with cluster-bootstrap intervals
# --------------------------------------------------------------------------
def fig_granularity(gran, outdir):
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 5.6))
    panels = []
    for tech in ("uwb", "ble"):
        panels.append((f"ranging {tech.upper()}: |residual|", gran["ranging_residual"][tech]))
    for ds in DS_ORDER:
        panels.append((f"{DS_LABEL[ds]}: position error", gran["position_error"][ds]))

    for ax, (title, blk) in zip(axes.ravel(), panels):
        ladder = blk["granularity"]
        names, ys, lo, hi = [], [], [], []
        for g in ladder:
            names.append(f"{g['unit'].replace('_', ' ')}  k={g['n_clusters']}")
            ys.append(g["icc"]); lo.append(g.get("icc_lo", g["icc"]))
            hi.append(g.get("icc_hi", g["icc"]))
        ys_i = list(range(len(ys)))
        err = [[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]]
        ax.errorbar(ys, ys_i, xerr=err, fmt="o", ms=3.2, color=INK,
                    ecolor="#555555", elinewidth=0.8, capsize=2)
        ax.set_yticks(ys_i)
        ax.set_yticklabels(names, fontsize=6.3)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("ICC(1)")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.4, alpha=0.6)
        ax.invert_yaxis()
    fig.tight_layout()
    return _save(fig, "fig2_granularity", outdir)


# --------------------------------------------------------------------------
# Figure 3: bootstrap coverage of a row-level CI, and sd-ratio vs theory
# --------------------------------------------------------------------------
def fig_bootstrap(author, public, outdir):
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))

    ax = axes[0]
    for j, (study, marker, alpha, ls) in enumerate([(author, "o", 0.85, "-"),
                                                     (public, "D", 0.5, "")]):
        if not study:
            continue
        cs = _cells(study)
        cs.sort(key=lambda c: c["coverage_iid"])
        xs = list(range(1, len(cs) + 1))
        ax.plot(xs, [c["coverage_iid"] for c in cs], marker=marker, ls=ls,
                lw=0.9, ms=3.0, color=INK, alpha=alpha, mfc="none" if marker == "D" else INK)
    ax.axhline(0.95, color="#8a1f1f", lw=1.0, ls="--")
    ax.annotate("nominal 0.95", xy=(1, 0.95), xytext=(0, 2),
                textcoords="offset points", fontsize=6.5, color="#8a1f1f")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("cell (sorted by coverage)")
    ax.set_ylabel("coverage of row-level 95% CI")
    ax.set_title("(a) A row-level interval covers too little")
    ax.grid(axis="y", color=GRID, lw=0.4, alpha=0.6)

    ax = axes[1]
    for i, ds in enumerate(DS_ORDER):
        cs = [c for c in _cells(author) if c["dataset"] == ds]
        ax.scatter([c["theory_ratio"] for c in cs],
                   [c["sd_ratio"] for c in cs], s=16, color=SHADE[i],
                   alpha=0.85, linewidths=0)
    ax.plot([0, 1.0], [0, 1.0], color=GRID, lw=0.9, ls="--")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0)
    ax.set_xlabel("theory  1/sqrt(DEFF)")
    ax.set_ylabel("observed  sd(iid)/sd(cluster)")
    ax.set_title("(b) The formula reproduces on real data")
    ax.grid(color=GRID, lw=0.4, alpha=0.5)
    fig.tight_layout()
    return _save(fig, "fig3_bootstrap", outdir)


# --------------------------------------------------------------------------
# Figure 4: where the exact paired test can reject at all
# --------------------------------------------------------------------------
def fig_resolvability(outdir):
    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    alpha = 0.05
    ns = list(range(3, 21))
    by_m: Dict[int, int] = {m: min_pairs(alpha, m) for m in range(1, 13)}
    # for each n, the largest m at which rejection is still possible
    max_m = [max([m for m in range(1, 13) if by_m[m] <= n] or [0]) for n in ns]
    ax.fill_between(ns, [m + 0.5 for m in max_m], 12.5,
                    color="#f2dcdc", lw=0, step="mid")
    ax.step([by_m[m] for m in range(1, 13)], list(range(1, 13)),
            where="post", color="#8a1f1f", lw=1.3)
    ax.plot([7], [7], marker="o", ms=5, color=INK, mfc=INK)
    ax.annotate("ACL UWB/BLE,\nUCI-402  (7 units, 7 pairs)", xy=(7, 7),
                xytext=(8.2, 9.6), fontsize=6.3,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=INK))
    ax.plot([7], [4], marker="D", ms=4.2, mfc="none", mec=INK)
    ax.annotate("public track (7, 4)", xy=(7, 4), xytext=(10.0, 4.6),
                fontsize=6.3, arrowprops=dict(arrowstyle="-", lw=0.6, color=INK))
    ax.set_xlim(3, 20); ax.set_ylim(0.5, 12.5)
    ax.set_xlabel("independent units n")
    ax.set_ylabel("baselines compared m  (Holm)")
    ax.set_title("Exact paired Wilcoxon: can it reject at all?")
    ax.text(3.4, 1.6, "no rejection possible,\nfor any effect size", fontsize=6.4,
            color="#6b1616")
    ax.text(11.0, 2.2, "resolvable", fontsize=6.4, color="#2c4a2f")
    ax.grid(color=GRID, lw=0.4, alpha=0.5)
    return _save(fig, "fig4_resolvability", outdir)


# --------------------------------------------------------------------------
# Figure 5: minimum detectable improvement against number of units
# --------------------------------------------------------------------------
def fig_mde(author, outdir):
    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(3.7, 2.9))
    ns = list(range(5, 121))
    for i, ds in enumerate(DS_ORDER):
        case = next(c for c in author["cases"] if c["dataset"] == ds)
        pairs = case["pairs"]
        sds = sorted(p["sd_diff_units"] for p in pairs if p.get("sd_diff_units"))
        means = sorted(p["baseline_mean_units_rmse"] for p in pairs
                       if p.get("baseline_mean_units_rmse"))
        if not sds or not means:
            continue
        sd = sds[len(sds) // 2]
        mu = means[len(means) // 2]
        ys = [mde_paired(sd, n) / mu * 100.0 for n in ns]
        ax.plot(ns, ys, color=SHADE[i], lw=1.2, label=DS_LABEL[ds])
        obs = case["n_units"]
        ax.plot([obs], [mde_paired(sd, obs) / mu * 100.0], marker="o", ms=3.4,
                color=SHADE[i])
    ax.set_yscale("log")
    ax.set_yticks([2, 5, 10, 20, 50])
    ax.set_yticklabels(["2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.axhline(20.0, color="#777777", lw=0.8, ls=":")
    ax.annotate("20% improvement", xy=(72, 20), xytext=(0, 3),
                textcoords="offset points", fontsize=6.3, color="#555555")
    ax.set_xlabel("independent units n")
    ax.set_ylabel("min. detectable improvement (%)")
    ax.set_title("What n buys you (paired t, 80% power)")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2)
    ax.grid(color=GRID, lw=0.4, alpha=0.5)
    return _save(fig, "fig5_mde", outdir)


# --------------------------------------------------------------------------
# Figure 6: rows frontier and the positive control
# --------------------------------------------------------------------------
def fig_design(eq, pos, outdir):
    plt.rcParams.update(RC)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))

    target = 20.0
    for j, rho in enumerate((0.5, 0.8, 0.9)):
        xs, ys = [], []
        for G in range(9, int(target) + 1):
            if G <= target * rho + 1e-9:
                continue
            r = max(1.0, target * (1.0 - rho) / (G - target * rho))
            xs.append(G)
            ys.append(G * r)
        ax1.plot(xs, ys, color=SHADE[j], lw=1.3, label=f"rho = {rho}")
    ax1.axhline(target, color="#777777", lw=0.8, ls=":")
    ax1.axvline(target, color="#777777", lw=0.8, ls=":")
    ax1.annotate("one row per position\n(20 rows, G = 20)", xy=(target, target),
                 xytext=(-58, 26), textcoords="offset points", fontsize=6.2,
                 arrowprops=dict(arrowstyle="-", lw=0.6, color=INK))
    ax1.set_yscale("log")
    ax1.set_xlim(9, target + 0.5)
    ax1.set_xlabel("independent positions G")
    ax1.set_ylabel("rows needed for n_eff = 20")
    ax1.set_title("(a) rows cannot replace positions")
    ax1.legend(frameon=False, loc="upper right", handlelength=1.2)
    ax1.grid(color=GRID, lw=0.4, alpha=0.5)

    if pos:
        ks = [c["k_units"] for c in pos["curve"]]
        pw = [c["exact_wilcoxon_p"] for c in pos["curve"]]
        ph = [c["holm_p_optimistic"] for c in pos["curve"]]
        row = [max(c["naive_welch_row_p"], 1e-16) for c in pos["curve"]]
        ax2.plot(ks, pw, marker="o", ms=3, color=SHADE[0], lw=1.2,
                 label="exact Wilcoxon p")
        ax2.plot(ks, ph, marker="s", ms=3, color=SHADE[1], lw=1.2,
                 label="Holm-adjusted (m = 8)")
        ax2.plot(ks, row, marker="^", ms=3, color=SHADE[3], lw=1.2,
                 label="row-level Welch p")
        ax2.axhline(0.05, color="#777777", lw=0.8, ls="--")
        ax2.axhline(0.05 / 8.0, color="#777777", lw=0.8, ls=":")
        ax2.text(0.98, 0.05, " alpha", transform=ax2.get_yaxis_transform(),
                 va="bottom", ha="right", fontsize=6.0, color="#555555")
        ax2.axvline(9, color="#8a1f1f", lw=0.9, ls="-.")
        ax2.text(9.4, 2e-13, "boundary\nn = 9", fontsize=6.2, color="#8a1f1f")
        ax2.set_yscale("log")
        ax2.set_ylim(1e-17, 3.0)
        ax2.set_xlabel("independent units k")
        ax2.set_ylabel("p-value")
        ax2.set_title("(b) positive control: 92% effect, 65 real units")
        ax2.legend(frameon=False, loc="upper right",
                   bbox_to_anchor=(1.0, 0.86), handlelength=1.2, fontsize=6.2)
        ax2.grid(color=GRID, lw=0.4, alpha=0.5)
    fig.tight_layout()
    return _save(fig, "fig6_design_equation", outdir)


# --------------------------------------------------------------------------
# Figure 7: leaderboard resolution (CD diagram and rank stability)
# --------------------------------------------------------------------------
def fig_leaderboard(rank, outdir):
    plt.rcParams.update(RC)
    ds = rank["datasets"]
    rep = max(ds.values(), key=lambda r: r["n_units"])
    order = list(rep["order"])          # best first
    n = len(order)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1),
                                   gridspec_kw={"width_ratios": [1.15, 1.0]})

    ys = list(range(n))
    ax1.plot([rep["mean_rank"][a] for a in order], ys, "o", color=SHADE[0],
             ms=4.5, zorder=3)
    for i, a in enumerate(order):
        ax1.hlines(i, 1.0, rep["mean_rank"][a], color=GRID, lw=0.8, zorder=1)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(order)
    ax1.set_xlim(0.8, rep["n_algorithms"] + 0.2)
    ax1.set_ylim(n + 1.7, -1.7)
    ax1.set_xlabel("average rank (1 = lowest error)")
    ax1.set_title(f"(a) {DS_LABEL.get(rep['dataset'], rep['dataset'])}, "
                  f"G = {rep['n_units']} units, {rep['n_algorithms']} algorithms")
    cd = rep["critical_difference"]
    ax1.hlines(-0.95, 1.0, 1.0 + cd, color="#8a1f1f", lw=2.0)
    ax1.text(1.0 + cd + 0.15, -0.95, f"CD = {cd:.2f}", va="center", fontsize=6.4,
             color="#8a1f1f")
    # non-significant cliques: a thick bar spanning the ranks it contains
    for j, c in enumerate(rep["cliques"]):
        lo = min(rep["mean_rank"][a] for a in c)
        hi = max(rep["mean_rank"][a] for a in c)
        ax1.hlines(n + 0.35 + 0.3 * j, lo, hi, color=INK, lw=2.2)
    if rep["cliques"]:
        ax1.text(0.85, n + 1.55,
                 f"{rep['n_cliques']} clique(s): {rep['n_pairs_resolvable']} of "
                 f"{rep['n_pairs']} pairs resolvable (Holm)",
                 fontsize=6.3, color=INK, va="bottom", ha="left")
    ax1.grid(axis="x", color=GRID, lw=0.4, alpha=0.5)

    st = rep["stability"]
    for i, a in enumerate(order):
        lo, hi = st[a]["rank_lo"], st[a]["rank_hi"]
        ax2.hlines(i, lo, hi, color=SHADE[0], lw=1.4, alpha=0.75)
        ax2.plot(rep["mean_rank"][a], i, "o", color=SHADE[0], ms=3.5)
        ax2.text(rep["n_algorithms"] + 0.75, i, f"{st[a]['win_prob']:.2f}",
                 va="center", ha="right", fontsize=6.4, color=INK)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(order)
    ax2.set_xlim(0.8, rep["n_algorithms"] + 0.85)
    ax2.set_ylim(n - 0.5, -0.7)
    ax2.set_xlabel("bootstrap rank interval (95%)")
    ax2.set_title("(b) rank stability (win probability, right)")
    ax2.grid(axis="x", color=GRID, lw=0.4, alpha=0.5)
    fig.tight_layout()
    return _save(fig, "fig7_leaderboard", outdir)


# --------------------------------------------------------------------------
# Figure 8: design nomogram
# --------------------------------------------------------------------------
def fig_nomogram(eq, design, outdir):
    plt.rcParams.update(RC)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    gs = [int(round(g)) for g in (5 * (40.0 ** (i / 59.0)) for i in range(60))]
    for j, srel in enumerate((0.05, 0.2, 0.5)):
        ys = []
        for g in gs:
            m = mde_paired(srel, g, alpha=0.05, power=0.8)
            ys.append(100.0 * m if m else None)
        ax1.plot(gs, ys, color=SHADE[j], lw=1.2,
                 label=f"sd_diff / mean = {srel}")
    ax1.axvspan(5, 9, color="#e6e6e6", zorder=0)
    ax1.text(6.4, 1.15, "below floor\n(m = 7)", fontsize=5.8, color="#555555",
             ha="center", va="bottom")
    for c in design["cases"]:
        g = c["n_units"]
        y = c["power"]["median_mde_units_pct"]
        ax1.plot([g], [y], "D", color=INK, ms=3.2, zorder=4)
        off = (4, -9) if c["dataset"] == "acl_uwb" else (4, 3)
        ax1.annotate(DS_LABEL.get(c["dataset"], c["dataset"]), (g, y),
                     xytext=off, textcoords="offset points", fontsize=6.0)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(5, 200)
    ax1.set_ylim(1, 120)
    ax1.set_xlabel("independent units G")
    ax1.set_ylabel("minimum detectable improvement (%)")
    ax1.set_title("(a) 80% power MDE, m = 7")
    ax1.legend(frameon=False, loc="upper right", handlelength=1.2, fontsize=6.0)
    ax1.grid(color=GRID, lw=0.4, alpha=0.5, which="both")

    names = [c for c in DS_ORDER if c in eq["application"]["datasets"]]
    x = list(range(len(names)))
    w = 0.26
    have = [eq["application"]["datasets"][c]["n_positions"] for c in names]
    t10 = [eq["application"]["datasets"][c]["targets"]["10pct"]["units"] for c in names]
    t20 = [eq["application"]["datasets"][c]["targets"]["20pct"]["units"] for c in names]
    ax2.bar([i - w for i in x], have, w, color=SHADE[0], label="available G")
    ax2.bar(x, t10, w, color=SHADE[1], label="needed for 10%")
    ax2.bar([i + w for i in x], t20, w, color=SHADE[2], label="needed for 20%")
    for i in x:
        for k, vals in enumerate((have, t10, t20)):
            v = vals[i]
            ax2.text(i + (k - 1) * w, v * 1.06, str(v), ha="center", va="bottom",
                     fontsize=5.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([DS_LABEL.get(c, c) for c in names], fontsize=6.4)
    ax2.set_yscale("log")
    ax2.set_ylim(3, 500)
    ax2.set_ylabel("independent units")
    ax2.set_title("(b) units available vs units required")
    ax2.legend(frameon=False, loc="upper right", fontsize=6.0, handlelength=1.2)
    ax2.grid(axis="y", color=GRID, lw=0.4, alpha=0.5, which="both")
    fig.tight_layout()
    return _save(fig, "fig8_nomogram", outdir)


# --------------------------------------------------------------------------
# Figure 9: cross-domain check on UCI HAR
# --------------------------------------------------------------------------
def fig_cross_domain(cross, outdir):
    plt.rcParams.update(RC)
    algos = cross["algorithms"]
    order = sorted(algos, key=lambda a: algos[a]["cluster"]["n_eff"])
    n_rows = cross["n_rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9),
                                   gridspec_kw={"width_ratios": [1.0, 1.15]})

    ys = list(range(len(order)))
    ne = [algos[a]["cluster"]["n_eff"] for a in order]
    ax1.hlines(ys, 1.0, ne, color=GRID, lw=0.8, zorder=1)
    ax1.plot(ne, ys, "o", color=SHADE[0], ms=4.5, zorder=3)
    for i, a in enumerate(order):
        ax1.text(ne[i] * 1.25, i, f"{ne[i]:.0f}", va="center", fontsize=6.2)
    ax1.axvline(n_rows, color="#8a1f1f", lw=0.9, ls="-.")
    ax1.text(n_rows * 0.92, len(order) - 0.35, f"{n_rows:,} rows", ha="right",
             fontsize=6.2, color="#8a1f1f")
    ax1.set_yticks(ys)
    ax1.set_yticklabels(order, fontsize=6.6)
    ax1.set_xscale("log")
    ax1.set_xlim(1, n_rows * 2.2)
    ax1.set_ylim(-0.6, len(order) - 0.3)
    ax1.set_xlabel("effective sample size n_eff (log)")
    ax1.set_title(f"(a) UCI HAR, {cross['n_units']} test subjects")
    ax1.grid(axis="x", color=GRID, lw=0.4, alpha=0.5, which="both")

    pairs = sorted(cross["pairs"], key=lambda r: r["naive_row_p"])
    xs = list(range(len(pairs)))
    naive = [max(r["naive_row_p"], 1e-16) for r in pairs]
    corr = [max(r["corrected_p"], 1e-16) for r in pairs]
    holm = [max(r["holm_p"], 1e-16) for r in pairs]
    ax2.plot(xs, naive, "o", color=SHADE[3], ms=4.0, label="row-level Welch p")
    ax2.plot(xs, corr, "s", color=SHADE[1], ms=4.0, label="DEFF-corrected p")
    ax2.plot(xs, holm, "^", color=SHADE[0], ms=4.0, label="exact Wilcoxon, Holm")
    ax2.axhline(0.05, color="#777777", lw=0.8, ls="--")
    ax2.axhline(0.05 / cross["m_comparisons"], color="#777777", lw=0.8, ls=":")
    ax2.text(len(pairs) - 0.5, 0.05, " alpha", va="bottom", ha="right",
             fontsize=6.0, color="#555555")
    ax2.text(len(pairs) - 0.5, 0.05 / cross["m_comparisons"], " alpha/7",
             va="bottom", ha="right", fontsize=6.0, color="#555555")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-16, 3.0)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"vs {r['baseline']}" for r in pairs], rotation=30,
                        ha="right", fontsize=6.0)
    ax2.set_ylabel("p-value")
    ax2.set_title("(b) seven comparisons against the best classifier")
    ax2.legend(frameon=False, loc="lower left", handlelength=1.2, fontsize=6.0)
    ax2.grid(color=GRID, lw=0.4, alpha=0.5, which="both")
    fig.tight_layout()
    return _save(fig, "fig9_cross_domain", outdir)


def main(outdir: str = OUTDIR) -> List[str]:
    os.makedirs(outdir, exist_ok=True)
    author = _load(DESIGN)
    public = _load(DESIGN_PUBLIC)
    gran = _load(GRAN)
    paths: List[str] = []
    if author:
        paths += fig_design_effect(author, public, outdir)
        paths += fig_mde(author, outdir)
        paths += fig_bootstrap(author, public, outdir)
    if gran:
        paths += fig_granularity(gran, outdir)
    paths += fig_resolvability(outdir)
    eq = _load(DESIGN_EQ)
    pos = _load(POSITIVE)
    if eq is not None:
        paths += fig_design(eq, pos, outdir)
        if author is not None:
            paths += fig_nomogram(eq, author, outdir)
    rank = _load(RANK)
    if rank is not None:
        paths += fig_leaderboard(rank, outdir)
    cross = _load(CROSS)
    if cross is not None:
        paths += fig_cross_domain(cross, outdir)
    for p in paths:
        print("wrote", p)
    return paths


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else OUTDIR)
