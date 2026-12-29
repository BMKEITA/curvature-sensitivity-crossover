#!/usr/bin/env python3
# holm_confirmatory.py v3 -- p centres + Holm, a partir des *_TB.npz
# usage: python holm_confirmatory.py [--suffix _bwoff] [--dir sens_bw_off] [--datasets mnist cifar10 cifar100]
# fichiers lus : {dir}/{ds}{suffix}_TB.npz
import argparse
import os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--suffix", default="")
ap.add_argument("--dir", default=".")
ap.add_argument("--datasets", nargs="+", default=["mnist", "cifar10", "cifar100"])
ap.add_argument("--kmax_idx", type=int, default=3)    # ks = [1,2,5,10]
ap.add_argument("--li", type=int, default=0)          # levels[0] = 0.10
ap.add_argument("--min_valid", type=float, default=0.20)  # seuil REV 13 pour les contrastes
a = ap.parse_args()
KMAX, LI, MINV = a.kmax_idx, a.li, a.min_valid
FAMS = ["A", "A2", "B4", "B", "B4_w", "B_w"]
ix = {f: i for i, f in enumerate(FAMS)}


def p_cent(pt, bs):
    """p bootstrap centre sur H0 : P(bs - pt >= pt). 1.0 si non testable."""
    ok = np.isfinite(bs)
    if (not np.isfinite(pt)) or ok.size == 0 or ok.mean() < MINV:
        return 1.0
    return (1 + np.sum(bs[ok] - pt >= pt)) / (ok.sum() + 1)


def p_sign(bs):
    """p de signe : P(bs <= 0). 1.0 si non testable."""
    ok = np.isfinite(bs)
    if ok.size == 0 or ok.mean() < MINV:
        return 1.0
    return (1 + np.sum(bs[ok] <= 0)) / (ok.sum() + 1)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m)
    out[o] = np.minimum(adj, 1.0)
    return out


def D0(T, b, ki, sc):
    return T[1, ki, sc, LI] - T[ix[b], ki, sc, LI]


def Db(TB, b, ki, sc):
    return TB[:, 1, ki, sc, LI] - TB[:, ix[b], ki, sc, LI]


def confirmatory(z, sc):
    Tr, Th, TBr, TBh = z["rand_T0"], z["high_T0"], z["rand_TB"], z["high_TB"]
    res = {}
    for nm, b in [("H_s", "B4"), ("H_w", "B4_w")]:
        res[nm] = (D0(Th, b, KMAX, sc), Db(TBh, b, KMAX, sc))
    for b in ("B4", "B4_w"):
        res["DiD_" + b] = (D0(Th, b, KMAX, sc) - D0(Tr, b, 0, sc),
                           Db(TBh, b, KMAX, sc) - Db(TBr, b, 0, sc))
    return res


def decomposition(z, sc, b):
    Tr, Th, TBr, TBh = z["rand_T0"], z["high_T0"], z["rand_TB"], z["high_TB"]
    pr1, prk, ph1, phk = D0(Tr, b, 0, sc), D0(Tr, b, KMAX, sc), D0(Th, b, 0, sc), D0(Th, b, KMAX, sc)
    Dr1, Drk, Dh1, Dhk = Db(TBr, b, 0, sc), Db(TBr, b, KMAX, sc), Db(TBh, b, 0, sc), Db(TBh, b, KMAX, sc)
    return {
        "k_effect": (prk - pr1, Drk - Dr1),
        "lev_at_kmax": (phk - prk, Dhk - Drk),
        "lev_at_k1": (ph1 - pr1, Dh1 - Dr1),
        "INTERACTION": ((phk - prk) - (ph1 - pr1), (Dhk - Drk) - (Dh1 - Dr1)),
    }


def row(ds, name, pt, bs):
    ok = np.isfinite(bs)
    vf = ok.mean()
    if (not np.isfinite(pt)) or vf < a.min_valid:
        return (ds, name, pt, np.nan, np.nan, 1.0, 1.0, 100 * vf)   # non testable
    lo, hi = np.percentile(bs[ok], [2.5, 97.5])
    return (ds, name, pt, lo, hi, p_sign(bs), p_cent(pt, bs), 100 * vf)


def table(title, rows):
    ph = holm([r[6] for r in rows])
    print(f"\n=== {title} : Holm sur {len(rows)} tests (p centres) ===")
    print(f"{'dataset':9s} {'test':22s} {'point':>7s} {'IC95':>17s} {'p_sign':>7s} {'p_cent':>7s} {'holm':>7s} valid%")
    for r, h in zip(rows, ph):
        flag = "  <-- non testable (p=1)" if (not np.isfinite(r[2]) or r[7] < 100 * MINV) else ""
        print(f"{r[0]:9s} {r[1]:22s} {r[2]:+7.2f} [{r[3]:+6.2f};{r[4]:+6.2f}] "
              f"{r[5]:7.4f} {r[6]:7.4f} {h:7.4f} {r[7]:5.1f}{flag}")

Z = {ds: np.load(os.path.join(a.dir, f"{ds}{a.suffix}_TB.npz")) for ds in a.datasets}

for sc, nm in [(1, "ml"), (2, "worst")]:
    rows = [row(ds, t, pt, bs) for ds in a.datasets for t, (pt, bs) in confirmatory(Z[ds], sc).items()]
    table(f"{nm} CONFIRMATOIRE", rows)
    rows = [row(ds, f"{b}:{t}", pt, bs) for ds in a.datasets for b in ("B4", "B4_w")
            for t, (pt, bs) in decomposition(Z[ds], sc, b).items()]
    table(f"{nm} EXPLORATOIRE (decomposition 2x2)", rows)