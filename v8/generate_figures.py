#!/usr/bin/env python3
"""
generate_figures.py (v4)
Figures 1 and 2 for the unlearning-event-inference manuscript (ID 1733746).

Outputs (PDF + PNG), same file names as the LaTeX expects:
  fig1_crossover_trajectories, fig2_pareto_frontiers_k10

Data provenance
  * Fig. 1 uses the cost frontiers of Table 5 (ml audit), transcribed from the
    manuscript (full-sample estimate, 95% CI at k=10, cell type of B4_w).
    Source runs: mnist.json, v8/cifar10_v8.json, v8/cifar100_v8.json.
  * Fig. 2 needs (cost, TPR) curves at k=10, high, ml. These are NOT in the
    manuscript. Built-in curves are kept only if their interpolated cost at
    TPR<=0.10 reproduces Table 5; the others are NOT drawn (see --check).
    Provide --results results.json to draw all curves.

Usage
  python generate_figures.py --check-only
  python generate_figures.py --outdir figs
  python generate_figures.py --dump-template results.json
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

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.alpha": 0.28, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
})

COLORS = {"A": "#d62728", "A2": "#ff7f0e", "B4": "#1f77b4", "B4_w": "#2ca02c"}
MARKERS = {"A": "s", "A2": "o", "B4": "^", "B4_w": "D"}
LABELS = {
    "A": "A (iso. weight noise)",
    "A2": "A2 (Hessian-aligned weight noise)",
    "B4": "B4 (DP stats, $\\varepsilon_{\\mathrm{step}}\\leq 4$, raw-statistics audit)",
    "B4_w": "B4_w (DP stats, $\\varepsilon_{\\mathrm{step}}\\leq 4$, reconstructed-weight audit)",
}
FAM_ORDER = ["A", "A2", "B4", "B4_w"]
KS = [1, 2, 5, 10]
DATASETS = ["MNIST", "CIFAR-10", "CIFAR-100"]

# =============================================================================
# Table 5 (ml audit). pts = cost at k=1,2,5,10; ci10 = 95% CI at k=10;
# U (B4_w only) = k values at which the full-sample cell is type U (dagger).
# =============================================================================
FRONTIERS_ML = {
    "MNIST": {
        "rand": {
            "A":    {"pts": [4.88, 17.05, 32.83, 51.25], "ci10": [46.73, 57.17]},
            "A2":   {"pts": [0.05, 0.11, 0.30, 1.67],    "ci10": [0.45, 3.09]},
            "B4":   {"pts": [8.20, 9.32, 12.36, 11.64],  "ci10": [10.36, 12.73]},
            "B4_w": {"pts": [5.96, 5.96, 5.96, 5.96],    "ci10": [5.88, 6.05], "U": [1, 2, 5, 10]}},
        "high": {
            "A":    {"pts": [30.00, 57.95, 68.27, 70.89], "ci10": [67.42, 76.05]},
            "A2":   {"pts": [0.73, 1.13, 2.48, 7.95],     "ci10": [3.87, 13.07]},
            "B4":   {"pts": [7.66, 8.75, 9.46, 9.67],     "ci10": [9.27, 10.26]},
            "B4_w": {"pts": [5.96, 5.96, 5.96, 5.96],     "ci10": [5.88, 6.05], "U": [1, 2, 5, 10]}}},
    "CIFAR-10": {
        "rand": {
            "A":    {"pts": [1.37, 3.02, 9.72, 14.87], "ci10": [10.21, 23.36]},
            "A2":   {"pts": [0.11, 0.15, 0.53, 1.28],  "ci10": [0.50, 3.52]},
            "B4":   {"pts": [1.61, 2.05, 2.35, 2.57],  "ci10": [2.11, 3.17]},
            "B4_w": {"pts": [1.18, 1.18, 1.18, 1.18],  "ci10": [1.12, 1.24], "U": [1, 2, 5, 10]}},
        "high": {
            "A":    {"pts": [4.10, 17.23, 23.23, 42.32], "ci10": [38.06, 48.10]},
            "A2":   {"pts": [0.54, 1.41, 2.63, 2.84],    "ci10": [2.40, 6.24]},
            "B4":   {"pts": [1.50, 1.77, 2.17, 2.16],    "ci10": [2.00, 2.88]},
            "B4_w": {"pts": [1.18, 1.18, 1.18, 1.18],    "ci10": [1.12, 1.24], "U": [1, 2, 5, 10]}}},
    "CIFAR-100": {
        "rand": {
            "A":    {"pts": [18.05, 29.08, 59.49, 63.39], "ci10": [56.74, 70.56]},
            "A2":   {"pts": [3.62, 5.55, 9.99, 20.93],    "ci10": [12.68, 29.89]},
            "B4":   {"pts": [10.34, 12.11, 14.82, 19.03], "ci10": [15.47, 22.55]},
            "B4_w": {"pts": [6.90, 6.90, 6.90, 13.98],    "ci10": [9.52, 22.32], "U": [1, 2, 5]}},
        "high": {
            "A":    {"pts": [26.59, 42.59, 60.96, 65.65], "ci10": [63.72, 71.34]},
            "A2":   {"pts": [5.23, 6.41, 16.53, 36.97],   "ci10": [29.86, 45.18]},
            "B4":   {"pts": [11.51, 10.57, 19.97, 22.43], "ci10": [16.87, 28.41]},
            "B4_w": {"pts": [6.90, 9.55, 13.51, 19.19],   "ci10": [15.13, 27.69], "U": [1]}}},
}

# Table 7 (confirmatory, ml, high, k=10): point estimates, for the consistency check.
CONFIRMATORY_POINTS = {
    ("CIFAR-100", "H_s"): 14.54, ("CIFAR-100", "H_w"): 17.78,
    ("CIFAR-100", "DiD_B4"): 21.26, ("CIFAR-100", "DiD_B4w"): 21.07,
    ("CIFAR-10", "H_s"): 0.67, ("CIFAR-10", "H_w"): 1.66,
    ("CIFAR-10", "DiD_B4"): 2.17, ("CIFAR-10", "DiD_B4w"): 2.73,
    ("MNIST", "H_s"): -1.72, ("MNIST", "H_w"): 1.99,
    ("MNIST", "DiD_B4"): 6.43, ("MNIST", "DiD_B4w"): 7.90,
}

# (cost, TPR) curves at k=10, high, ml. HAND-TRANSCRIBED from an earlier script
# version; each curve is drawn only if it reproduces Table 5 (see check()).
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

BUILTIN = {
    "meta": {
        "c": {"MNIST": 10, "CIFAR-10": 10, "CIFAR-100": 100},
        "source": "Table 5 of the manuscript (hand-transcribed); Pareto curves from an earlier script",
    },
    "frontiers_ml": FRONTIERS_ML,
    "pareto_high_k10": PARETO_HIGH_K10,
}


# =============================================================================
# Helpers and consistency checks
# =============================================================================
def pareto_cost_at(curve, level=0.10):
    """Min cost with TPR<=level; log-TPR interpolation (cost rule of the paper)."""
    pts = sorted((float(c), float(t)) for c, t in curve)
    cost = [p[0] for p in pts]
    tpr = list(np.minimum.accumulate([p[1] for p in pts]))
    if tpr[0] <= level:
        return cost[0]
    for i in range(1, len(pts)):
        if tpr[i] <= level:
            l0 = math.log(max(tpr[i - 1], 1e-6))
            l1 = math.log(max(tpr[i], 1e-6))
            f = (math.log(level) - l0) / (l1 - l0)
            return cost[i - 1] + f * (cost[i] - cost[i - 1])
    return float("nan")


def curve_ok(data, ds, fam):
    ref = data["frontiers_ml"][ds]["high"][fam]["pts"][-1]
    got = pareto_cost_at(data["pareto_high_k10"][ds][fam])
    return (abs(got - ref) <= max(0.5, 0.05 * ref)), got, ref


def check(data):
    issues = []
    fr = data["frontiers_ml"]
    for ds in DATASETS:
        for fam in data["pareto_high_k10"][ds]:
            ok, got, ref = curve_ok(data, ds, fam)
            if not ok:
                issues.append(f"[Fig2 vs Table 5] {ds}/{fam}: curve gives {got:.2f} at "
                              f"TPR<=0.10, Table 5 (k=10, high) = {ref:.2f}")
    # confirmatory point estimates (Table 7) vs. Table 5
    for (ds, name), val in CONFIRMATORY_POINTS.items():
        h = fr[ds]["high"]; r = fr[ds]["rand"]
        if name == "H_s":
            exp = h["A2"]["pts"][3] - h["B4"]["pts"][3]
        elif name == "H_w":
            exp = h["A2"]["pts"][3] - h["B4_w"]["pts"][3]
        elif name == "DiD_B4":
            exp = (h["A2"]["pts"][3] - h["B4"]["pts"][3]) - (r["A2"]["pts"][0] - r["B4"]["pts"][0])
        else:
            exp = (h["A2"]["pts"][3] - h["B4_w"]["pts"][3]) - (r["A2"]["pts"][0] - r["B4_w"]["pts"][0])
        if abs(exp - val) > 0.03:
            issues.append(f"[Table 7 vs Table 5] {ds} {name}: Table 7 = {val:+.2f}, "
                          f"from Table 5 = {exp:+.2f}")
    # CI must contain the estimate
    for ds in DATASETS:
        for st in ("rand", "high"):
            for fam, d in fr[ds][st].items():
                lo, hi = d["ci10"]
                if not (lo <= d["pts"][-1] <= hi):
                    issues.append(f"[CI] {ds}/{st}/{fam}: {d['pts'][-1]} outside [{lo}, {hi}]")
    return issues


def load(path):
    if not path:
        print("NOTE: using values transcribed from the manuscript (Table 5); Fig. 2 "
              "draws only the curves that reproduce Table 5.", file=sys.stderr)
        return BUILTIN
    with open(path) as fh:
        d = json.load(fh)
    for k in BUILTIN:
        if k not in d:
            raise SystemExit(f"results file lacks key '{k}'")
    return d


def ds_title(ds, meta):
    return f"DINO + {ds} ($c={meta['c'][ds]}$)"


# =============================================================================
# Figure 1
# =============================================================================
def plot_fig1(data, outdir):
    fr, meta = data["frontiers_ml"], data["meta"]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.0), sharex=True)
    x_pos = np.arange(len(KS))
    offs = {"A": -0.10, "A2": -0.033, "B4": 0.033, "B4_w": 0.10}

    for r, (st, rl) in enumerate([("rand", "Random targets"),
                                  ("high", "High-leverage targets")]):
        for c_, ds in enumerate(DATASETS):
            ax = axes[r, c_]
            sub = fr[ds][st]
            for fam in FAM_ORDER:
                d = sub[fam]
                pts = d["pts"]
                lo, hi = d["ci10"]
                xp = x_pos + offs[fam]
                ax.plot(xp, pts, marker=MARKERS[fam], color=COLORS[fam],
                        lw=2.0 if fam in ("A2", "B4_w") else 1.6,
                        ls="-" if fam in ("A", "A2") else "--", ms=6,
                        zorder=4 if fam in ("A2", "B4_w") else 3)
                uk = d.get("U", [])
                ix = [i for i, k in enumerate(KS) if k in uk]
                if ix:  # open markers = type-U cell (cap, upper bound)
                    ax.plot(xp[ix], [pts[i] for i in ix], ls="none", marker=MARKERS[fam],
                            ms=6, mfc="white", mec=COLORS[fam], mew=1.4, zorder=6)
                y10 = pts[-1]
                ax.errorbar([xp[-1]], [y10], yerr=[[max(0.0, y10 - lo)], [max(0.0, hi - y10)]],
                            fmt="none", ecolor=COLORS[fam], elinewidth=1.4,
                            capsize=3.5, alpha=0.85, zorder=5)

            if st == "high":
                a2 = sub["A2"]["pts"][-1]
                bw = sub["B4_w"]["pts"][-1]
                b4 = sub["B4"]["pts"][-1]
                u10 = 10 in sub["B4_w"].get("U", [])
                rel = "$\\geq$" if u10 else ""   # U cell: B4_w is an upper bound, so A2-B4_w is a lower bound
                dag = "$^{\\dagger}$" if u10 else ""
                txt = (f"$k=10$, high leverage\nA2: {a2:+.2f} pt\n"
                       f"B4_w: {bw:+.2f} pt{dag}\nB4: {b4:+.2f} pt\n"
                       f"A2$-$B4_w: {rel}{a2 - bw:+.2f} pt")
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
               for f in FAM_ORDER]
    handles.append(mlines.Line2D([], [], color=COLORS["B4_w"], marker="D", ls="none",
                                 mfc="white", mew=1.4,
                                 label="B4_w type-U cell ($\\dagger$): cap cost, upper bound"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3,
               frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.text(0.01, -0.01,
             "Error bars: 95% seed-level bootstrap CI at $k=10$. Annotation "
             "A2$-$B4_w marked $\\geq$ is a lower bound (B4_w is capped).", fontsize=7.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(outdir, f"fig1_crossover_trajectories.{ext}"),
                    bbox_inches="tight", **kw)
    plt.close(fig)
    print("[OK] fig1")


# =============================================================================
# Figure 2
# =============================================================================
def plot_fig2(data, outdir, strict_curves):
    pa, meta = data["pareto_high_k10"], data["meta"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharey=True)
    skipped = []
    for c_, ds in enumerate(DATASETS):
        ax = axes[c_]
        missing = []
        for fam in FAM_ORDER:
            if fam not in pa[ds]:
                missing.append(fam)
                continue
            ok, got, ref = curve_ok(data, ds, fam)
            if not ok and not strict_curves:
                missing.append(fam)
                skipped.append(f"{ds}/{fam} (curve gives {got:.2f}, Table 5 gives {ref:.2f})")
                continue
            pts = sorted(pa[ds][fam])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MARKERS[fam],
                    color=COLORS[fam], lw=1.8, ms=5,
                    ls="-" if fam in ("A", "A2") else "--")
        ax.axhline(0.10, color="k", ls=":", lw=1.0)
        ax.axhline(0.05, color="gray", ls=":", lw=0.8)
        if missing:
            ax.text(0.97, 0.97, "curve to regenerate from logs:\n" + ", ".join(missing),
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
                    color="#8b0000",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#fff0f0", ec="#8b0000"))
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{ds_title(ds, meta)}\nhigh leverage, $k=10$, scenario ml", fontsize=9.5)
        ax.set_xlabel("Single-release accuracy drop (pts, log scale)")
        if c_ == 0:
            ax.set_ylabel("Realized TPR at FPR = 0.05")
            ax.text(0.02, 0.12, "target: TPR $\\leq 0.10$", transform=ax.transAxes, fontsize=7.5)
    handles = [mlines.Line2D([], [], color=COLORS[f], marker=MARKERS[f],
                             ls="-" if f in ("A", "A2") else "--", label=LABELS[f])
               for f in FAM_ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2,
               frameon=True, facecolor="white", edgecolor="#cccccc")
    plt.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(outdir, f"fig2_pareto_frontiers_k10.{ext}"),
                    bbox_inches="tight", **kw)
    plt.close(fig)
    print("[OK] fig2")
    if skipped:
        print("WARNING: Fig. 2 curves NOT drawn (inconsistent with Table 5):", file=sys.stderr)
        for s in skipped:
            print("   -", s, file=sys.stderr)
        print("   Regenerate them from the run logs (results.json) before submission.",
              file=sys.stderr)


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None)
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="exit with an error if any consistency check fails")
    ap.add_argument("--dump-template", default=None,
                    help="write the built-in data to this JSON file and exit")
    a = ap.parse_args()

    if a.dump_template:
        with open(a.dump_template, "w") as fh:
            json.dump(BUILTIN, fh, indent=1)
        print(f"[OK] template written to {a.dump_template}")
        return

    data = load(a.results)
    issues = check(data)
    if issues:
        print(f"{len(issues)} consistency issue(s):", file=sys.stderr)
        for i in issues:
            print("  -", i, file=sys.stderr)
    else:
        print("[OK] all consistency checks passed")
    if a.strict and issues:
        raise SystemExit("strict mode: aborting")
    if a.check_only:
        return
    os.makedirs(a.outdir, exist_ok=True)
    plot_fig1(data, a.outdir)
    plot_fig2(data, a.outdir, strict_curves=a.strict)


if __name__ == "__main__":
    main()