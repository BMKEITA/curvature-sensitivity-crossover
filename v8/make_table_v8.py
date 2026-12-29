#!/usr/bin/env python3
import json, numpy as np
FAM = ["A","A2","B4","B","B4_w","B_w"]; KS = [1,2,5,10]; TN = {0:"-",1:"B",2:"U",3:"L"}
SC = {"ml":1, "worst":2}
f = lambda x: "  n/a " if x is None else f"{x:+7.2f}"

for ds in ["mnist","cifar10","cifar100"]:
    d = json.load(open(f"{ds}_v8.json")); li = d["levels"].index(d["prim_level"])
    print(f"\n===== {ds} (m* centrage={d['meta']['bw_center']}) =====")
    for sc_name, sc in SC.items():
        for st in ("rand","high"):
            s = d["strata"][st]; ct = s["cell_types"]
            print(f"\n-- {sc_name} | {st}: cout [IC] type [B/U/L %] valid%")
            for fi, fam in enumerate(FAM):
                row = []
                for ki, k in enumerate(KS):
                    t = s["T0"][fi][ki][sc][li]
                    lo = s["T0_lo"][fi][ki][sc][li]; hi = s["T0_hi"][fi][ki][sc][li]
                    ty = TN[ct["full"][fi][ki][sc]]
                    fb = 100*ct["boot_frac_B"][fi][ki][sc]; fu = 100*ct["boot_frac_U"][fi][ki][sc]
                    fl = 100*ct["boot_frac_L"][fi][ki][sc]
                    v = 100*ct["boot_valid_frac"][fi][ki][sc][li]
                    row.append(f"k={k}:{f(t)}[{f(lo)},{f(hi)}]{ty}[{fb:.0f}/{fu:.0f}/{fl:.0f}]v{v:.0f}")
                print(f"{fam:5s} " + " | ".join(row))
    print("\n-- forest [point, lo, hi, p, valid_frac]")
    for k_, v in d["forest"].items(): print(k_, v)
    print("\n-- tests")
    for k_, v in d["tests"].items(): print(k_, v)
