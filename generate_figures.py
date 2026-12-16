#!/usr/bin/env python3
"""
generate_figures.py (v3)
Figures for the unlearning-event-inference paper (journal-agnostic).

Outputs (PDF + PNG), same file names as before so the LaTeX is unchanged:
  fig1_crossover_trajectories, fig2_pareto_frontiers_k10, fig3_hypothesis_forest_plot

Changes w.r.t. v2.2
  * Single source of truth: --results results.json (falls back to the built-in,
    hand-transcribed values with a loud warning).
  * Consistency checks (--check-only / --strict):
      - Fig.2 Pareto curve interpolated at TPR<=0.10 must match Fig.1 (k=10, high)
      - Forest `ml` estimates must equal the differences of Fig.1 point estimates
      - Each CI must contain its point estimate
  * Fig.1 annotation: same three numbers (A2, B4_w, B4) in every high panel
    (no min(...) over defenses); B4_w points pinned at the eps_step=4 cap are
    drawn with open markers (frontier censored by the grid, not leakage-matched).
  * c in panel titles comes from meta["c"]; unverified values are flagged.
  * p-values: floor 1/(B+1) printed as "<0.001"; `ml` stars use the Holm p;
    `worst` shows the raw (uncorrected) p without stars.
  * Optional family "B4_w_lira" (stronger likelihood-ratio audit) is plotted
    automatically if present in results.json.
Usage:
  python generate_figures.py --dump-template results.json   # write built-in data
  python generate_figures.py --results results.json --check-only
  python generate_figures.py --results results.json --strict --outdir figs
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.alpha": 0.28, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
})

COLORS = {"A": "#d62728", "A2": "#ff7f0e", "B4": "#1f77b4",
          "B4_w": "#2ca02c", "B4_w_lira": "#9467bd"}
MARKERS = {"A": "s", "A2": "o", "B4": "^", "B4_w": "D", "B4_w_lira": "v"}
LABELS = {
    "A": "A (iso. weight noise)",
    "A2": "A2 (Hessian-aligned weight noise)",
    "B4": "B4 (DP stats, $\\varepsilon_{\\mathrm{step}}\\leq 4$, raw-statistics audit)",
    "B4_w": "B4_w (DP stats, $\\varepsilon_{\\mathrm{step}}\\leq 4$, reconstructed-weight audit)",
    "B4_w_lira": "B4_w, stronger likelihood-ratio audit",
}
FAM_ORDER = ["A", "A2", "B4", "B4_w", "B4_w_lira"]
DEF_LABEL = {"B4": "B4 stats", "B4_w": "B4_w weights"}
KS = [1, 2, 5, 10]
DATASETS = ["MNIST", "CIFAR-10", "CIFAR-100"]

# =============================================================================
# Built-in data (HAND-TRANSCRIBED; replace by results.json generated from logs)
# =============================================================================
FRONTIERS_ML = {
    "MNIST": {
        "rand": {
            "A":    {"pts": [4.88, 17.05, 32.83, 51.25], "ci10": [46.73, 57.17]},
            "A2":   {"pts": [0.05, 0.11, 0.30, 1.67],    "ci10": [0.45, 3.09]},
            "B4":   {"pts": [8.20, 9.32, 12.36, 11.64],  "ci10": [10.36, 12.73]},
            "B4_w": {"pts": [5.96, 5.96, 7.92, 5.96],    "ci10": [5.88, 6.05]}},
        "high": {
            "A":    {"pts": [30.00, 57.95, 68.27, 70.89], "ci10": [67.42, 76.05]},
            "A2":   {"pts": [0.73, 1.13, 2.48, 7.95],     "ci10": [3.87, 13.07]},
            "B4":   {"pts": [7.66, 8.75, 9.46, 9.67],     "ci10": [9.27, 10.26]},
            "B4_w": {"pts": [5.96, 5.96, 5.96, 5.96],     "ci10": [5.88, 6.05]}}},
    "CIFAR-10": {
        "rand": {
            "A":    {"pts": [1.37, 3.02, 9.72, 14.87], "ci10": [10.21, 23.36]},
            "A2":   {"pts": [0.11, 0.15, 0.53, 1.28],  "ci10": [0.50, 3.52]},
            "B4":   {"pts": [1.61, 2.05, 2.35, 2.57],  "ci10": [2.11, 3.17]},
            "B4_w": {"pts": [1.18, 1.18, 1.18, 1.18],  "ci10": [1.12, 1.24]}},
        "high": {
            "A":    {"pts": [4.10, 17.23, 23.23, 42.32], "ci10": [38.06, 48.10]},
            "A2":   {"pts": [0.54, 1.41, 2.63, 2.84],    "ci10": [2.40, 6.24]},
            "B4":   {"pts": [1.50, 1.77, 2.17, 2.16],    "ci10": [2.00, 2.88]},
            "B4_w": {"pts": [1.18, 1.18, 1.18, 1.18],    "ci10": [1.12, 1.24]}}},
    "CIFAR-100": {
        "rand": {
            "A":    {"pts": [18.05, 29.08, 59.49, 63.39], "ci10": [56.74, 70.56]},
            "A2":   {"pts": [3.62, 5.55, 9.99, 20.93],    "ci10": [12.68, 29.89]},
            "B4":   {"pts": [10.34, 12.11, 14.82, 19.03], "ci10": [15.47, 22.55]},
            "B4_w": {"pts": [6.90, 6.90, 13.07, 23.34],   "ci10": [15.54, 31.54]}},
        "high": {
            "A":    {"pts": [26.59, 42.59, 60.96, 65.65], "ci10": [63.72, 71.34]},
            "A2":   {"pts": [5.23, 6.41, 16.53, 36.97],   "ci10": [29.86, 45.18]},
            "B4":   {"pts": [11.51, 10.57, 19.97, 22.43], "ci10": [16.87, 28.41]},
            "B4_w": {"pts": [6.90, 9.78, 18.51, 23.86],   "ci10": [16.38, 35.40]}}},
}

# (cost, TPR) at k=10, high.  FLAGGED by --check: MNIST/B4 and CIFAR-10/B4.
PARETO_HIGH_K10 = {
    "MNIST": {
        "A":  [(0.66, 1.000), (3.15, 0.967), (9.93, 0.850), (19.83, 0.725), (40.11, 0.478),
               (59.14, 0.203), (71.36, 0.097), (77.66, 0.069), (81.92, 0.069),
               (83.74, 0.047), (85.11, 0.047)],
        "A2": [(0.01, 0.994), (0.05, 0.878), (0.11, 0.714), (0.26, 0.531), (0.66, 0.344),
               (1.43, 0.203), (3.87, 0.125), (10.10, 0.089), (22.92, 0.067), (42.36, 0.056),
               (55.24, 0.058), (68.41, 0.050), (74.38, 0.042), (79.70, 0.053)],
        "B4": [(5.96, 1.000), (7.85, 0.581), (10.79, 0.211), (14.96, 0.119),
               (21.38, 0.069), (50.00, 0.044)],
        "B4_w": [(5.96, 0.081), (7.85, 0.056), (10.79, 0.039), (14.96, 0.058), (21.38, 0.092)]},
    "CIFAR-10": {
        "A":  [(0.07, 1.000), (0.35, 0.944), (0.87, 0.844), (1.71, 0.658), (4.56, 0.383),
               (12.59, 0.244), (30.23, 0.153), (48.00, 0.075), (63.13, 0.089),
               (72.03, 0.067), (77.48, 0.050)],
        "A2": [(0.01, 0.992), (0.03, 0.881), (0.08, 0.703), (0.22, 0.464), (0.58, 0.297),
               (1.28, 0.175), (3.30, 0.083), (8.03, 0.086), (18.03, 0.072), (35.44, 0.064),
               (48.47, 0.047), (63.45, 0.058), (70.54, 0.050), (77.10, 0.069)],
        "B4": [(1.50, 1.000), (2.00, 0.567), (3.00, 0.225), (5.00, 0.094), (10.00, 0.047)],
        "B4_w": [(1.18, 0.056), (3.00, 0.075), (5.00, 0.069), (10.00, 0.042)]},
    "CIFAR-100": {
        "A":  [(0.51, 1.000), (2.09, 1.000), (4.68, 0.994), (8.37, 0.967), (18.05, 0.797),
               (34.06, 0.533), (54.83, 0.242), (67.09, 0.089), (74.25, 0.075),
               (77.11, 0.089), (78.45, 0.064)],
        "A2": [(0.04, 1.000), (0.25, 1.000), (0.55, 0.969), (1.27, 0.850), (3.12, 0.550),
               (6.41, 0.372), (14.00, 0.169), (26.66, 0.142), (43.37, 0.081), (60.41, 0.067),
               (68.68, 0.081), (74.92, 0.075), (77.05, 0.033), (78.43, 0.050)],
        "B4": [(6.90, 0.603), (10.70, 0.222), (17.44, 0.125), (29.69, 0.072), (50.33, 0.067)],
        "B4_w": [(6.90, 0.281), (10.70, 0.203), (17.44, 0.122), (29.69, 0.083), (50.33, 0.078)]},
}


def _row(ds, b, ml, worst):
    return {"dataset": ds, "defense": b,
            "ml": list(ml),        # est, ci_lo, ci_hi, p_raw, p_holm
            "worst": list(worst)}  # est, ci_lo, ci_hi, p_raw (uncorrected)


FOREST = {
    "H": [
        _row("MNIST", "B4",      (-1.72, -5.62, 3.31, 0.7964, 0.796),   (-6.05, -7.11, -2.98, 0.9983)),
        _row("MNIST", "B4_w",    (+1.99, -2.10, 7.12, 0.1080, 0.108),   (-2.34, -3.18, 0.86, 0.9244)),
        _row("CIFAR-10", "B4",   (+0.67, 0.05, 3.85, 0.0208, 0.042),    (+0.37, -0.89, 2.38, 0.2865)),
        _row("CIFAR-10", "B4_w", (+1.66, 1.21, 5.04, 0.0003, 0.0009),   (+1.35, 0.04, 3.40, 0.0110)),
        _row("CIFAR-100", "B4",  (+14.54, 5.27, 23.07, 0.0017, 0.005),  (+1.48, -11.61, 21.71, 0.4155)),
        _row("CIFAR-100", "B4_w", (+13.11, 0.54, 23.28, 0.0231, 0.046), (+0.04, -17.44, 19.22, 0.4791)),
    ],
    "DiD": [
        _row("MNIST", "B4",      (+6.43, 2.45, 11.41, 0.0007, 0.0014),  (+2.11, -0.12, 5.04, 0.0340)),
        _row("MNIST", "B4_w",    (+7.90, 3.82, 13.03, 0.0003, 0.0009),  (+3.58, 2.77, 6.77, 0.0003)),
        _row("CIFAR-10", "B4",   (+2.17, 1.45, 5.39, 0.0007, 0.0014),   (+1.93, 0.60, 3.98, 0.0017)),
        _row("CIFAR-10", "B4_w", (+2.73, 2.27, 6.15, 0.0003, 0.0009),   (+2.48, 1.17, 4.55, 0.0003)),
        _row("CIFAR-100", "B4",  (+21.26, 12.10, 33.38, 0.0003, 0.0010), (+8.85, -4.73, 31.42, 0.1340)),
        _row("CIFAR-100", "B4_w", (+16.40, 3.90, 27.16, 0.0070, 0.0070), (+3.98, -13.95, 23.24, 0.3276)),
    ],
}

BUILTIN = {
    "meta": {
        "c": {"MNIST": 10, "CIFAR-10": 10, "CIFAR-100": 100},
        "c_verified": False,  # set True ONLY after reading c= in the run header of each log
        "cap_cost": {"MNIST": 5.96, "CIFAR-10": 1.18, "CIFAR-100": 6.90},  # cost at eps_step=4
        "B": 3000,
        "source": "built-in hand-transcribed values",
    },
    "frontiers_ml": FRONTIERS_ML,
    "pareto_high_k10": PARETO_HIGH_K10,
    "forest": FOREST,
}


# =============================================================================
# Helpers
# =============================================================================
def fmt_p(p, B=3000):
    if p < 1e-3 or p <= 3.0 / (B + 1) + 1e-12:
        return "<0.001"
    return f"{p:.3f}" if p >= 0.01 else f"{p:.4f}"


def pareto_cost_at(curve, level=0.10):
    """Min cost with TPR<=level, log-TPR interpolation (same rule as cost_at)."""
    pts = sorted((float(c), float(t)) for c, t in curve)
    cost = [p[0] for p in pts]
    tpr = np.minimum.accumulate([p[1] for p in pts])
    if tpr[0] <= level:
        return cost[0]
    for i in range(1, len(pts)):
        if tpr[i] <= level:
            l0, l1 = math.log(max(tpr[i - 1], 1e-6)), math.log(max(tpr[i], 1e-6))
            f = (math.log(level) - l0) / (l1 - l0)
            return cost[i - 1] + f * (cost[i] - cost[i - 1])
    return float("nan")


def check(data):
    issues = []
    fr, pa = data["frontiers_ml"], data["pareto_high_k10"]
    for ds in DATASETS:
        for fam, curve in pa[ds].items():
            if fam not in fr[ds]["high"]:
                continue
            ref = fr[ds]["high"][fam]["pts"][-1]
            got = pareto_cost_at(curve)
            if not (abs(got - ref) <= max(0.5, 0.05 * ref)):
                issues.append(f"[Fig2 vs Fig1] {ds}/{fam}: Pareto interpolated cost at "
                              f"TPR<=0.10 = {got:.2f}, Fig.1 (k=10, high) = {ref:.2f}")
    for key in ("H", "DiD"):
        for row in data["forest"][key]:
            ds, b = row["dataset"], row["defense"]
            gap_h = fr[ds]["high"]["A2"]["pts"][-1] - fr[ds]["high"][b]["pts"][-1]
            if key == "H":
                exp = gap_h
            else:
                exp = gap_h - (fr[ds]["rand"]["A2"]["pts"][0] - fr[ds]["rand"][b]["pts"][0])
            est, lo, hi = row["ml"][:3]
            if abs(exp - est) > 0.03:
                issues.append(f"[Fig3 vs Fig1] {key} {ds}/{b}: forest ml = {est:+.2f}, "
                              f"from Fig.1 = {exp:+.2f}")
            for sc in ("ml", "worst"):
                e, l, h = row[sc][:3]
                if not (l <= e <= h):
                    issues.append(f"[CI] {key} {ds}/{b}/{sc}: estimate {e:+.2f} outside "
                                  f"[{l:+.2f}, {h:+.2f}]")
    return issues


def load(path):
    if not path:
        print("WARNING: using BUILT-IN hand-transcribed values (not read from logs).",
              file=sys.stderr)
        return BUILTIN
    with open(path) as fh:
        d = json.load(fh)
    for k in BUILTIN:
        if k not in d:
            raise SystemExit(f"results file lacks key '{k}'")
    return d


def ds_title(ds, meta):
    c = meta["c"][ds]
    flag = "" if meta.get("c_verified") else "$^{\\dagger}$"
    return f"DINO + {ds} ($c={c}${flag})"


# =============================================================================
# Figure 1
# =============================================================================
def plot_fig1(data, outdir):
    fr, meta = data["frontiers_ml"], data["meta"]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.0), sharex=True)
    x_pos = np.arange(len(KS))
    offs = {"A": -0.10, "A2": -0.05, "B4": 0.0, "B4_w": 0.05, "B4_w_lira": 0.10}

    for r, (st, rl) in enumerate([("rand", "Random targets"),
                                  ("high", "High-leverage targets")]):
        for c_, ds in enumerate(DATASETS):
            ax = axes[r, c_]
            sub = fr[ds][st]
            cap = meta["cap_cost"][ds]
            for fam in FAM_ORDER:
                if fam not in sub:
                    continue
                pts = sub[fam]["pts"]
                lo, hi = sub[fam]["ci10"]
                xp = x_pos + offs[fam]
                ax.plot(xp, pts, marker=MARKERS[fam], color=COLORS[fam],
                        lw=2.0 if fam in ("A2", "B4_w") else 1.6,
                        ls="-" if fam in ("A", "A2") else "--", ms=6,
                        zorder=4 if fam in ("A2", "B4_w") else 3)
                if fam == "B4_w":  # open markers: frontier pinned at the eps_step=4 cap
                    ix = [i for i, v in enumerate(pts) if abs(v - cap) < 0.01]
                    if ix:
                        ax.plot(xp[ix], [pts[i] for i in ix], ls="none",
                                marker=MARKERS[fam], ms=6, mfc="white",
                                mec=COLORS[fam], mew=1.4, zorder=6)
                y10 = pts[-1]
                ax.errorbar([xp[-1]], [y10], yerr=[[max(0.0, y10 - lo)], [max(0.0, hi - y10)]],
                            fmt="none", ecolor=COLORS[fam], elinewidth=1.4,
                            capsize=3.5, alpha=0.85, zorder=5)

            if st == "high":  # identical content in every panel: no min() over defenses
                a2 = sub["A2"]["pts"][-1]
                bw = sub["B4_w"]["pts"][-1]
                b4 = sub["B4"]["pts"][-1]
                txt = (f"$k=10$, high leverage\nA2: {a2:+.2f} pt\n"
                       f"B4_w: {bw:+.2f} pt\nB4: {b4:+.2f} pt\n"
                       f"A2$-$B4_w: {a2 - bw:+.2f} pt")
                ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left",
                        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#fff8dc",
                                                ec="#ff7f0e", alpha=0.92), zorder=7)
            if r == 0:
                ax.set_title(ds_title(ds, meta), pad=8)
            if c_ == 0:
                ax.set_ylabel(f"{rl}\nSingle-release accuracy drop (pts)\nat leakage $\\leq 0.10$")
            if r == 1:
                ax.set_xlabel("Number of republications ($k$)")
            ax.set_xticks(x_pos)
            ax.set_xticklabels([f"$k={k}$" for k in KS])
            ax.set_yscale("symlog", linthresh=1.0)
            ax.set_ylim(bottom=0.0, top=105.0)
            ticks = [0, 0.5, 1, 2, 5, 10, 25, 50, 80]
            ax.set_yticks(ticks)
            ax.set_yticklabels([str(t) for t in ticks])

    handles = [mlines.Line2D([], [], color=COLORS[f], marker=MARKERS[f],
                             ls="-" if f in ("A", "A2") else "--", label=LABELS[f])
               for f in FAM_ORDER if any(f in fr[d][s] for d in DATASETS for s in ("rand", "high"))]
    handles.append(mlines.Line2D([], [], color="#2ca02c", marker="D", ls="none", mfc="white",
                                 mew=1.4, label="B4_w pinned at the $\\varepsilon_{\\mathrm{step}}=4$ "
                                                "grid cap (censored)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3,
               frameon=True, facecolor="white", edgecolor="#cccccc")
    if not meta.get("c_verified"):
        fig.text(0.01, -0.01, "$^{\\dagger}$ class count not yet verified against the run header.",
                 fontsize=7.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(outdir, f"fig1_crossover_trajectories.{ext}"),
                    bbox_inches="tight", **kw)
    plt.close(fig)
    print("[OK] fig1")


# =============================================================================
# Figure 2
# =============================================================================
def plot_fig2(data, outdir):
    pa, meta = data["pareto_high_k10"], data["meta"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharey=True)
    for c_, ds in enumerate(DATASETS):
        ax = axes[c_]
        ax.axhspan(0.0, 0.10, color="#e6f5ea", alpha=0.55, zorder=1)
        ax.axhline(0.10, color="#2ca02c", ls=":", lw=1.4, zorder=2)
        ax.axhline(0.05, color="#7f7f7f", ls="--", lw=1.0, alpha=0.7, zorder=2)
        for fam in FAM_ORDER:
            if fam not in pa[ds]:
                continue
            curve = sorted(pa[ds][fam])
            ax.plot([max(p[0], 0.008) for p in curve], [p[1] for p in curve],
                    marker=MARKERS[fam], color=COLORS[fam], ms=5.5,
                    lw=2.0 if fam in ("A2", "B4_w") else 1.6,
                    ls="-" if fam in ("A", "A2") else "--",
                    zorder=4 if fam in ("A2", "B4_w") else 3)
        ax.set_title(f"{ds_title(ds, meta)}\nhigh leverage, $k=10$, scenario ml", pad=8)
        ax.set_xlabel("Single-release accuracy drop (pts, log scale)")
        ax.set_xscale("log")
        ax.set_xlim(0.008, 110.0)
        ax.set_ylim(-0.02, 1.05)
        if c_ == 0:
            ax.set_ylabel("Realized TPR at FPR $=0.05$")
            ax.text(0.012, 0.115, "target: TPR $\\leq 0.10$", fontsize=7.8,
                    color="#1b7837", fontweight="bold")
            ax.text(0.012, 0.012, "nominal null FPR $=0.05$", fontsize=7.5, color="#555555")
    handles = [mlines.Line2D([], [], color=COLORS[f], marker=MARKERS[f],
                             ls="-" if f in ("A", "A2") else "--", label=LABELS[f])
               for f in FAM_ORDER if any(f in pa[d] for d in DATASETS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=3,
               frameon=True, facecolor="white", edgecolor="#cccccc")
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(outdir, f"fig2_pareto_frontiers_k10.{ext}"),
                    bbox_inches="tight", **kw)
    plt.close(fig)
    print("[OK] fig2")


# =============================================================================
# Figure 3
# =============================================================================
def plot_fig3(data, outdir):
    B = data["meta"].get("B", 3000)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), sharey=True)
    panels = [
        ("H", "Panel A: direct high-leverage contrast at $k=10$\n"
              "$\\mathrm{Cost}_{high}(\\mathrm{A2})-\\mathrm{Cost}_{high}(\\mathrm{B})$, "
              "B $\\in\\{$B4, B4_w$\\}$ (pts)"),
        ("DiD", "Panel B: exploratory contrast (leverage and republication vary together)\n"
                "$[\\mathrm{A2}-\\mathrm{B}]_{high,k=10}-[\\mathrm{A2}-\\mathrm{B}]_{rand,k=1}$ (pts)"),
    ]
    n = len(data["forest"]["H"])
    ypos = np.arange(n)[::-1]
    for pi, (key, title) in enumerate(panels):
        ax = axes[pi]
        rows = data["forest"][key]
        ax.axvline(0.0, color="#222222", ls="--", lw=1.3, zorder=2)
        ax.axvspan(0.0, 95.0, color="#f0f9e8", alpha=0.45, zorder=1)
        for idx, row in enumerate(rows):
            y = ypos[idx]
            est, lo, hi, p_raw, p_holm = row["ml"]
            star = "*" if p_holm <= 0.05 else ""
            ax.errorbar([est], [y + 0.15], xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                        fmt="o", color="#1f77b4", elinewidth=1.8, capsize=3.5, ms=5.8, zorder=4)
            ax.text(hi + 0.8, y + 0.15,
                    f"{est:+.2f} pt  (Holm p {fmt_p(p_holm, B)}{star})",
                    va="center", fontsize=7.3, color="#1f77b4",
                    fontweight="bold" if star else "normal", clip_on=False)
            w_est, w_lo, w_hi, w_p = row["worst"]
            ax.errorbar([w_est], [y - 0.15], xerr=[[max(0.0, w_est - w_lo)], [max(0.0, w_hi - w_est)]],
                        fmt="s", color="#ff7f0e", elinewidth=1.5, capsize=3.0, ms=5.0,
                        alpha=0.9, zorder=3)
            ax.text(w_hi + 0.8, y - 0.15, f"{w_est:+.2f} pt  (raw p {fmt_p(w_p, B)})",
                    va="center", fontsize=7.1, color="#d95f02", clip_on=False)
        ax.set_title(title, pad=8, fontsize=9.6)
        ax.set_xlabel("Cost advantage of defense B over A2 (percentage points)")
        ax.set_xlim(-19.5, 95.0)
        ax.set_yticks(ypos)
        if pi == 0:
            ax.set_yticklabels([f"{r['dataset']}\n(vs. {DEF_LABEL[r['defense']]})" for r in rows],
                               fontweight="bold")
    handles = [
        mlines.Line2D([], [], color="#1f77b4", marker="o", ls="-", lw=1.8, ms=6,
                      label="Scenario ml (primary; Holm over 3 datasets per family)"),
        mlines.Line2D([], [], color="#ff7f0e", marker="s", ls="-", lw=1.5, ms=5.2,
                      label="Scenario worst (conservative; raw p, no multiplicity correction)"),
        mpatches.Patch(facecolor="#f0f9e8", edgecolor="#2ca02c", alpha=0.6,
                       label="Region where B costs less than A2"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3,
               frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.text(0.5, -0.03,
             f"Bars: 95% two-sided cluster-bootstrap CI over seeds (B={B}); p-values are one-sided "
             f"bootstrap values with floor 1/(B+1). * Holm-adjusted p $\\leq 0.05$. "
             "Cost = single-release accuracy drop at leakage $\\leq 0.10$ under the stated audit.",
             ha="center", fontsize=7.6)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(outdir, f"fig3_hypothesis_forest_plot.{ext}"),
                    bbox_inches="tight", **kw)
    plt.close(fig)
    print("[OK] fig3")


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="", help="results.json (single source of truth)")
    ap.add_argument("--dump-template", default="", help="write built-in data to this JSON and exit")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="fail if any check fails or c is not verified")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    if a.dump_template:
        with open(a.dump_template, "w") as fh:
            json.dump(BUILTIN, fh, indent=1)
        print(f"template written to {a.dump_template}")
        return 0

    data = load(a.results)
    issues = check(data)
    print(f"\n=== consistency check: {len(issues)} issue(s) ===")
    for s in issues:
        print("  -", s)
    if not data["meta"].get("c_verified"):
        print("  - class counts c are NOT verified (meta.c_verified=false)")
    if a.check_only:
        return 1 if issues else 0
    if a.strict and (issues or not data["meta"].get("c_verified")):
        print("STRICT: refusing to draw figures.")
        return 1

    os.makedirs(a.outdir, exist_ok=True)
    plot_fig1(data, a.outdir)
    plot_fig2(data, a.outdir)
    plot_fig3(data, a.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())