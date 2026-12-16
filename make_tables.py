#!/usr/bin/env python3
# make_tables.py -- usage: python make_tables.py results.json
# Writes tab3_body.tex (frontiers) and tab5_body.tex (realized leakage).
import json, sys
from math import sqrt
from statistics import NormalDist

r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results.json"))
DS = [("MNIST", "DINO + MNIST"), ("CIFAR-10", "DINO + CIFAR-10"),
      ("CIFAR-100", "DINO + CIFAR-100")]
FAM = [("A", r"\textbf{A} (Iso weights)"),
       ("A2", r"\textbf{A2} (Aniso weights)"),
       ("B4", r"\textbf{B4} (DP $\varepsilon_{\text{step}} \le 4$, stats UB)"),
       ("B", r"\textbf{B} (DP all $\varepsilon_{\text{step}}$, stats UB)"),
       ("B4_w", r"\textbf{B4\_w} (DP $\varepsilon_{\text{step}} \le 4$, weights sym)"),
       ("B_w", r"\textbf{B\_w} (DP all $\varepsilon_{\text{step}}$, weights sym)")]
PRIM = ("A", "A2", "B4")

# --- NP theory: computed, not hard-coded ---------------------------------
# Prop. 2(3): TPR = Phi( sqrt(k*V_t/2)/sigma - z_{1-alpha} ),
# where sigma = sigma(eps_step, delta) is the noise sd per coordinate.
# The accountant in the paper gives sigma/Delta = 1.0778 with Delta = sqrt(2).
_N = NormalDist()
ALPHA = 0.05
Z = _N.inv_cdf(1 - ALPHA)
SIGMA = 1.0778 * sqrt(2)      # sigma(eps_step=4, delta=1e-5)
VT = 1.503                    # empirical mean V_t (reported in the paper)

def np_tpr(k, vt=VT, sigma=SIGMA):
    return _N.cdf(sqrt(k * vt / 2) / sigma - Z)

NP_THEORY = {k: f"{np_tpr(k):.3f}" for k in (1, 2, 5, 10)}
print("NP theory:", NP_THEORY)

def num(v, bold=False, cens=False):
    s = f"{v:+.2f}"
    s = r"\mathbf{" + s + "}" if bold else s
    return "$" + s + (r"^{\dagger}" if cens else "") + "$"


def np_theory_cell(kind):
    """Per-k NP TPR cell. Only the 'ss' family has a nontrivial bound;
    'ss_w' post-processes W and is labelled accordingly; A/A2 have none."""
    if kind == "ss":
        return "$" + " / ".join(NP_THEORY[k] for k in (1, 2, 5, 10)) + "$"
    if kind == "ss_w":
        return r"(post-proc.\ $W$)"
    return "---"


# ---------------- Table 3 ----------------
out = []
for ds, label in DS:
    fa = r["frontiers_all"][ds]
    for fi, (fam, flabel) in enumerate(FAM):
        row = [r"\multirow{6}{*}{\textbf{" + label + "}}" if fi == 0 else "", flabel]
        for si, st in enumerate(("rand", "high")):
            if si == 1:
                row.append("")          # spacer column between strata
            for ki in range(4):
                d = fa[st][fam]
                ml, wo, ce = d["ml"][ki], d["worst"][ki], d["censored_at_cap"][ki]
                cands = [fa[st][p]["ml"][ki] for p in PRIM
                         if not fa[st][p]["censored_at_cap"][ki]]
                best = min(cands) if cands else None
                bold = (fam in PRIM and not ce and best is not None
                        and abs(ml - best) < 1e-9)
                cell = num(ml, bold, ce)
                if ki == 3:
                    cell += " / " + num(wo)
                row.append(cell)
        out.append(" & ".join(row) + r" \\")
    out.append(r"\midrule")
out[-1] = r"\bottomrule"
open("tab3_body.tex", "w").write("\n".join(out) + "\n")

# ---------------- Table 5 ----------------
ROWS = {
    "MNIST":     [("out", 50), ("out", 3200), ("an", 100), ("an", 6400), ("ss", 4), ("ss_w", 4)],
    "CIFAR-10":  [("out", 50), ("out", 300), ("an", 100), ("an", 1000), ("ss", 4), ("ss_w", 4)],
    "CIFAR-100": [("out", 50), ("out", 300), ("an", 100), ("an", 1000), ("ss", 4), ("ss_w", 4)],
}
NAME = {"out":  (r"A iso $\nu{=}$",   "{:g}"),
        "an":   (r"A2 aniso $\nu{=}$", "{:g}"),
        "ss":   (r"B DP $\varepsilon{=}$",  "{:g}"),
        "ss_w": (r"B\_w DP $\varepsilon{=}$", "{:g}")}

out = []
for ds, label in DS:
    t = r["tpr_cells"][ds]["rand"]
    for ri, (kind, val) in enumerate(ROWS[ds]):
        i = next((j for j, (k_, v) in enumerate(t["cfgs"])
                  if k_ == kind and abs(v - val) < 1e-9), None)
        if i is None:
            sys.exit(f"config {kind} {val} absent for {ds}")
        cost = t["cost"][i]
        cells = []
        for ki in range(4):
            sc = t["leak"][i][ki]
            if kind in ("ss", "ss_w"):
                # base == ml == worst for the sufficient-statistic families
                cells.append(f"${sc[0]:.3f}$")
            else:
                cells.append("$" + "/".join(f"{x:.3f}" for x in sc) + "$")
        theory = np_theory_cell(kind)
        pre = r"\multirow{6}{*}{\textbf{" + ds + r" (\texttt{rand})}}" if ri == 0 else ""
        nm = NAME[kind][0] + NAME[kind][1].format(val)
        out.append(" & ".join([pre, nm, f"${cost:+.2f}$"] + cells
                              + ["", theory]) + r" \\")
    out.append(r"\midrule")
out[-1] = r"\bottomrule"
open("tab5_body.tex", "w").write("\n".join(out) + "\n")
print("ecrit: tab3_body.tex, tab5_body.tex")