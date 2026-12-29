#!/usr/bin/env python3
"""
fu_v4_8_gpu.py (v7)  -- GPU-accelerated per-target calibrated auditor.

Cumulative fixes: see previous header (FIX 2,4,5,10,15,16,17,A,F,G,I,D,B1-B3, REV 4-10).
v7 (reviewer revision):
  [REV 11] B_w now uses the same per-scenario calibration as A/A2
           (base = max(s0,s1); ml = s1 channel; worst = joint 3-channel,
           2-fold split). Previously max(s0,s1) was copied into all three
           scenarios, so B_w 'ml' / 'worst' were NOT the advertised audits.
  [REV 12] B_w null centering (--bw_center on|off, default on): the
           reconstruction bias b = mean_m x^T (W_b^(m) - W0), estimated from
           the null draws of the target, is kept un-attenuated by 1/sqrt(k) in
           the null residual, exactly as in the observed residual
           x^T mean_k(W_pre) - y.  Numerators (N1-N2)/sqrt(k) are unchanged.
  [REV 13] Single, named validity thresholds (MIN_VALID_CONTRAST for every
           contrast / test / Holm entry, MIN_VALID_CELL for per-cell CIs).
  [REV 14b] Per-replicate cell typing (B bracketed / U all-feasible = cap cost is
           an UPPER bound / L none-feasible = cap cost is a LOWER bound) and
           export of valid fractions (contrasts + tests) in the JSON dump.
  [REV 15] Warning for total_transcript + weight-space B_w (noise not rescaled).
Notes:
  * B / B4 (stats) use an exact analytic z-test (Var(T)=2 sigma^2 V / k), not
    Monte-Carlo calibration; their H0 FPR deviations are sampling error of the
    single H0 control draw per target.
  * Pre/post convention: q = pre-deletion, p = post-deletion. The B statistic
    uses pre-minus-post (mean +x x^T), weight audits use post-minus-pre.
"""
import argparse
import collections
import json
import math
import os
import time
from collections import Counter
import numpy as np
import torch
from scipy.stats import norm

import fu_v4_3
from fu_v4_3 import (
    analytic_sigma, ss_release, eigh_fast, make_ctx,
    frontier_pts, cost_at, lab, SEED_BASE, holm_bonferroni, pava,   # + pava
)
for k_add in ["X", "features"]:
    if k_add not in fu_v4_3.KEYS["Ftr"]:
        fu_v4_3.KEYS["Ftr"].append(k_add)

FAMS = ["A", "A2", "B4", "B", "B4_w", "B_w"]
FAMN = {
    "A": "A    bruit iso (weights)",
    "A2": "A2   bruit aniso (weights)",
    "B4": "B4   DP eps<=4 (stats UB)",
    "B": "B    DP tous eps (stats UB)",
    "B4_w": "B4_w DP eps<=4 (weights sym)",
    "B_w": "B_w  DP tous eps (weights sym)",
}
NCH = 6
HOLM_FILE = "holm_centered_results_v8.txt"     # nouveau nom (format different)
DECOMP_FILE = "decomp2x2_results_v8.txt"        # nouveau nom (colonne p_cent)
ZDBG = collections.defaultdict(list)            # diagnostic z de B
DS_DISPLAY = {"mnist": "MNIST", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}

# [REV 13] single source of truth for bootstrap validity
MIN_VALID_CONTRAST = 0.20   # contrasts, tests, DiD, decomposition, Holm inputs
MIN_VALID_CELL = 0.50       # per-cell percentile CIs
# [REV 14b] cell type codes
T_NA, T_B, T_U, T_L = 0, 1, 2, 3


def acc_np(W, Xm, yy):
    return float(np.mean(np.argmax(Xm @ W, 1) == yy))


def sens_bound(args):
    return math.sqrt(5.0) if args.adjacency == "replace" else math.sqrt(2.0)


def effective_eps_step(eps_step, k, composition_mode):
    """[REV 4] Effective per-release epsilon under the chosen composition mode."""
    if composition_mode == "total_transcript":
        return eps_step / math.sqrt(k)
    return eps_step


@torch.no_grad()
def ss_noisy_batch_gpu(Sn_batch, Gn_batch, sig, m, g, d):
    mu, V = torch.linalg.eigh(Sn_batch)
    mu = torch.clamp(mu, min=0.0)
    denom = (mu + g + m * sig * math.sqrt(d)).unsqueeze(-1)
    VTG = torch.matmul(V.transpose(-2, -1), Gn_batch)
    return torch.matmul(V, VTG / denom)


def _score_channels(A1, A2_, rr, RNn, li, t1n2, sli, kind):
    """[FIX 2]: B_w uses s1 (whitened projection) as the ml channel."""
    s0 = A1 / (math.sqrt(t1n2) * RNn)
    s1 = A2_ / (sli * RNn)
    if kind == "out":
        sm = A1 / (1.0 - li) - 0.5 * t1n2 * rr / ((1.0 - li) ** 2)
    elif kind == "an":
        sm = A2_ / (1.0 - li) - 0.5 * li * rr / ((1.0 - li) ** 2)
    elif kind == "B_w":
        sm = s1
    else:
        raise ValueError(f"unknown kind: {kind}")
    return s0, s1, sm


@torch.no_grad()
def calibrate_channels_gpu(NS, ob, oc, al, legacy_calib=False):
    """[FIX 5] `worst` uses a 2-fold split of the M null draws."""
    M = NS.shape[0]
    if legacy_calib:
        p_ob = (1.0 + (NS >= ob.unsqueeze(0)).to(torch.float64).sum(dim=0)) / (M + 1.0)
        p_oc = (1.0 + (NS >= oc.unsqueeze(0)).to(torch.float64).sum(dim=0)) / (M + 1.0)
        h_ob_raw = (p_ob <= al)
        h_oc_raw = (p_oc <= al)
        base_ob = torch.maximum(h_ob_raw[:, 0], h_ob_raw[:, 1])
        base_oc = torch.maximum(h_oc_raw[:, 0], h_oc_raw[:, 1])
        ml_ob = h_ob_raw[:, 2]
        ml_oc = h_oc_raw[:, 2]
        worst_ob = torch.maximum(base_ob, ml_ob)
        worst_oc = torch.maximum(base_oc, ml_oc)
        return (
            torch.stack([base_ob, ml_ob, worst_ob], dim=-1).to(torch.float64),
            torch.stack([base_oc, ml_oc, worst_oc], dim=-1).to(torch.float64),
        )

    ns_base = torch.maximum(NS[:, :, 0], NS[:, :, 1])
    ob_base = torch.maximum(ob[:, 0], ob[:, 1])
    oc_base = torch.maximum(oc[:, 0], oc[:, 1])
    p_ob_base = (1.0 + (ns_base >= ob_base.unsqueeze(0)).to(torch.float64).sum(dim=0)) / (M + 1.0)
    p_oc_base = (1.0 + (ns_base >= oc_base.unsqueeze(0)).to(torch.float64).sum(dim=0)) / (M + 1.0)
    hit_ob_base = (p_ob_base <= al)
    hit_oc_base = (p_oc_base <= al)

    ns_ml = NS[:, :, 2]
    ob_ml = ob[:, 2]
    oc_ml = oc[:, 2]
    p_ob_ml = (1.0 + (ns_ml >= ob_ml.unsqueeze(0)).to(torch.float64).sum(dim=0)) / (M + 1.0)
    p_oc_ml = (1.0 + (ns_ml >= oc_ml.unsqueeze(0)).to(torch.float64).sum(dim=0)) / (M + 1.0)
    hit_ob_ml = (p_ob_ml <= al)
    hit_oc_ml = (p_oc_ml <= al)

    M_std = M // 2
    M_cal = M - M_std
    NS_std = NS[:M_std]
    NS_cal = NS[M_std:]
    mu_null = NS_std.mean(dim=0, keepdim=True)
    sd_null = NS_std.std(dim=0, keepdim=True) + 1e-12
    ns_zmax = ((NS_cal - mu_null) / sd_null).max(dim=-1).values
    ob_zmax = ((ob.unsqueeze(0) - mu_null) / sd_null).squeeze(0).max(dim=-1).values
    oc_zmax = ((oc.unsqueeze(0) - mu_null) / sd_null).squeeze(0).max(dim=-1).values
    p_ob_worst = (1.0 + (ns_zmax >= ob_zmax.unsqueeze(0)).to(torch.float64).sum(dim=0)) / (M_cal + 1.0)
    p_oc_worst = (1.0 + (ns_zmax >= oc_zmax.unsqueeze(0)).to(torch.float64).sum(dim=0)) / (M_cal + 1.0)
    hit_ob_worst = (p_ob_worst <= al)
    hit_oc_worst = (p_oc_worst <= al)

    return (
        torch.stack([hit_ob_base, hit_ob_ml, hit_ob_worst], dim=-1).to(torch.float64),
        torch.stack([hit_oc_base, hit_oc_ml, hit_oc_worst], dim=-1).to(torch.float64),
    )


@torch.no_grad()
def run_seed_gpu(args, D, seed, cfgs, sigs, stratum, device):
    """[FIX A] pass stratum to make_ctx (paired DiD).
    [REV 6] SD_FACTOR env var scales sd multiplicatively.
    [REV 8] keeps the null scores (POOL) and the H0 control scores (OCR).
    m* is selected once per (eps_step, seed) from validation accuracy of noisy
    PRE-deletion releases of (S0, G0), then frozen for all targets, all k, pre/post
    reconstructions, H0 controls and the B_w null simulations."""
    X = make_ctx(args, D, seed, SEED_BASE, stratum=stratum)
    rng = X["rng"]
    F = X["F"]
    y = X["y"]; Y = X["Y"]; N = X["N"]; d = X["d"]; c = X["c"]; g = X["g"]
    S0, G0, Hisq, fac, sd, W0, FH0, lev, R0 = (
        X[k] for k in ["S", "G", "Hisq", "fac", "sd", "W0", "FH", "lev", "R0"]
    )
    Fv, yv, Ft, yt = X["Fv"], X["yv"], X["Ft"], X["yt"]
    targets = X["targets"]
    ks = sorted(args.ks); K = ks[-1]; nk = len(ks)
    M = args.M; al = args.alpha
    zq = norm.ppf(1.0 - al)
    use_center = (args.bw_center == "on")

    nc = len(cfgs)
    mstar = {}

    for ci, (kind, v) in enumerate(cfgs):
        if kind == "ss":
            acc_per_m = np.zeros(len(args.mults))
            for _ in range(20):
                cand = ss_release(S0, G0, sigs[v], rng, args.mults, g, d)
                acc_per_m += np.array([acc_np(Wc, Fv, yv) for Wc in cand])
            acc_per_m /= 20.0
            j = int(np.argmax(acc_per_m))
            mstar[ci] = args.mults[j]

    W0_t = torch.tensor(W0, dtype=torch.float64, device=device)
    Hisq_t = torch.tensor(Hisq, dtype=torch.float64, device=device)
    S0_t = torch.tensor(S0, dtype=torch.float64, device=device)
    G0_t = torch.tensor(G0, dtype=torch.float64, device=device)
    Ft_t = torch.tensor(Ft, dtype=torch.float64, device=device)
    yt_t = torch.tensor(yt, dtype=torch.long, device=device)

    nt = len(targets)
    X_targs = torch.tensor(F[targets], dtype=torch.float64, device=device)
    T1_targs = torch.tensor(FH0[targets], dtype=torch.float64, device=device)

    gen_gpu = torch.Generator(device=device)
    gen_gpu.manual_seed(int(900_000 + seed * 100))

    def make_nz_batch_gpu(kind, v, batch_len):
        Z = torch.randn((batch_len, d, c), dtype=torch.float64, device=device, generator=gen_gpu)
        if kind == "out":
            return (v * sd) * Z
        else:
            return (v * sd * fac) * torch.matmul(Hisq_t.unsqueeze(0), Z)

    NZ_proj_gpu = {}
    for ci, (kind, v) in enumerate(cfgs):
        if kind in ("out", "an"):
            N1 = make_nz_batch_gpu(kind, v, M)
            N2 = make_nz_batch_gpu(kind, v, M)
            x_N1_all = torch.einsum("td,mdc->tmc", X_targs, N1)
            x_N2_all = torch.einsum("td,mdc->tmc", X_targs, N2)
            t1_N1_all = torch.einsum("td,mdc->tmc", T1_targs, N1)
            t1_N2_all = torch.einsum("td,mdc->tmc", T1_targs, N2)
            NZ_proj_gpu[ci] = (x_N1_all, x_N2_all, t1_N1_all, t1_N2_all)
            del N1, N2

    M_bw = min(M, 200)
    NZ_B_proj_gpu = {}
    for ci, (kind, v) in enumerate(cfgs):
        if kind == "ss":
            sig = sigs[v]
            m_ = mstar[ci]

            def draw_b_weights_proj(n_draws):
                x_list, t1_list = [], []
                chunk = 25
                for st_i in range(0, n_draws, chunk):
                    ch = min(chunk, n_draws - st_i)
                    A_mat = sig * torch.randn((ch, d, d), dtype=torch.float64,
                                              device=device, generator=gen_gpu)
                    E_sym = torch.triu(A_mat) + torch.triu(A_mat, diagonal=1).transpose(-2, -1)
                    Z_mat = sig * torch.randn((ch, d, c), dtype=torch.float64,
                                              device=device, generator=gen_gpu)
                    W_b = ss_noisy_batch_gpu(S0_t.unsqueeze(0) + E_sym,
                                             G0_t.unsqueeze(0) + Z_mat, sig, m_, g, d)
                    dW_b = W_b - W0_t.unsqueeze(0)
                    x_list.append(torch.einsum("td,mdc->tmc", X_targs, dW_b))
                    t1_list.append(torch.einsum("td,mdc->tmc", T1_targs, dW_b))
                return torch.cat(x_list, dim=1), torch.cat(t1_list, dim=1)

            x_N1b_all, t1_N1b_all = draw_b_weights_proj(M_bw)
            x_N2b_all, t1_N2b_all = draw_b_weights_proj(M_bw)
            NZ_B_proj_gpu[ci] = (x_N1b_all, x_N2b_all, t1_N1b_all, t1_N2b_all)

    ss_indices = [ci for ci, (kind, _) in enumerate(cfgs) if kind == "ss"]
    nc_total = nc + len(ss_indices)

    HT = np.full((nt, nc_total, nk, NCH), np.nan)
    CT = np.zeros((nt, nc_total))
    VV = np.zeros(nt)
    # [REV 8] pooled-rank baseline material (weight-space A / A2 only)
    POOL = {}
    OCR = np.full((nt, nc, nk, 3), np.nan)

    ks_t = torch.tensor(ks, dtype=torch.float64, device=device)
    sk_t = 1.0 / torch.sqrt(ks_t)
    sk_v = sk_t.view(1, nk, 1)

    for ti, i in enumerate(targets):
        i = int(i)
        x = F[i]
        Yi = Y[i]
        yi = int(y[i])
        li = float(lev[i])
        sli = math.sqrt(max(li, 1e-12))
        t1 = FH0[i]
        t1n2 = float(t1 @ t1)

        W1 = W0 + np.outer(t1, R0[i]) / (1.0 - li)
        W1_t = torch.tensor(W1, dtype=torch.float64, device=device)
        x_t = X_targs[ti]
        t1_t = T1_targs[ti]
        Yi_t = torch.tensor(Yi, dtype=torch.float64, device=device)

        S1_t = S0_t - torch.outer(x_t, x_t)
        G1_t = G0_t - torch.outer(x_t, Yi_t)

        acc1 = float((torch.argmax(Ft_t @ W1_t, dim=1) == yt_t).to(torch.float64).mean().item())
        n2 = float(x @ x)
        e4 = float((x ** 4).sum())
        V = 0.5 * (n2 ** 2 + e4) + n2
        VV[ti] = V

        x_W0 = torch.matmul(x_t, W0_t)

        def sc_j0_batch(Dm_b, qm_b, kind):
            RN = torch.matmul(x_t, qm_b) - Yi_t
            rr = (RN * RN).sum(dim=-1)
            RNn = torch.sqrt(rr) + 1e-12
            t1_Dm = torch.matmul(t1_t, Dm_b)
            x_Dm = torch.matmul(x_t, Dm_b)
            A1 = (t1_Dm * RN).sum(dim=-1)
            A2_ = (x_Dm * RN).sum(dim=-1)
            s0, s1, sm = _score_channels(A1, A2_, rr, RNn, li, t1n2, sli, kind)
            return torch.stack([s0, s1, sm], dim=-1)

        def sc_j0_from_proj(x_N1, x_N2, t1_N1, t1_N2, kind, bias=None):
            """Null scores. bias=None: unbiased noise (A, A2).
            bias=b (c,): [REV 12] reconstruction bias kept un-attenuated:
            residual = x W0 + b + (x N2 - b)/sqrt(k) - y, matching the observed
            residual x mean_k(W_pre) - y whose expectation is x W0 + b."""
            if bias is None:
                RN_null = x_W0.view(1, 1, c) + x_N2.unsqueeze(1) * sk_v - Yi_t.view(1, 1, c)
            else:
                b_ = bias.view(1, 1, c)
                RN_null = (x_W0.view(1, 1, c) + b_
                           + (x_N2.unsqueeze(1) - b_) * sk_v - Yi_t.view(1, 1, c))
            rr_n = (RN_null * RN_null).sum(dim=-1)
            RNn_n = torch.sqrt(rr_n) + 1e-12
            A1_n = (((t1_N1 - t1_N2).unsqueeze(1) * sk_v) * RN_null).sum(dim=-1)
            A2_n = (((x_N1 - x_N2).unsqueeze(1) * sk_v) * RN_null).sum(dim=-1)
            s0_n, s1_n, sm_n = _score_channels(A1_n, A2_n, rr_n, RNn_n, li, t1n2, sli, kind)
            return torch.stack([s0_n, s1_n, sm_n], dim=-1)

        ss_w_offset = 0
        for ci, (kind, v) in enumerate(cfgs):
            if kind in ("out", "an"):
                post_noise = make_nz_batch_gpu(kind, v, K)
                pre_noise = make_nz_batch_gpu(kind, v, K)
                nl_noise = make_nz_batch_gpu(kind, v, K)

                post_cum = torch.cumsum(W1_t.unsqueeze(0) + post_noise, dim=0)
                pre_cum = torch.cumsum(W0_t.unsqueeze(0) + pre_noise, dim=0)
                nl_cum = torch.cumsum(W0_t.unsqueeze(0) + nl_noise, dim=0)

                acc_post0 = float((torch.argmax(Ft_t @ post_cum[0], dim=1) == yt_t).to(torch.float64).mean().item())
                CT[ti, ci] = 100.0 * (acc1 - acc_post0)

                x_N1, x_N2, t1_N1, t1_N2 = (t_arr[ti] for t_arr in NZ_proj_gpu[ci])
                NS = sc_j0_from_proj(x_N1, x_N2, t1_N1, t1_N2, kind)

                idx_k = torch.tensor([k - 1 for k in ks], dtype=torch.long, device=device)
                k_div = ks_t.view(nk, 1, 1)
                post_k = post_cum[idx_k] / k_div
                pre_k = pre_cum[idx_k] / k_div
                nl_k = nl_cum[idx_k] / k_div

                ob = sc_j0_batch(post_k - pre_k, pre_k, kind)
                oc = sc_j0_batch(nl_k - pre_k, pre_k, kind)

                hit_ob, hit_oc = calibrate_channels_gpu(NS, ob, oc, al, legacy_calib=args.legacy_calib)
                HT[ti, ci, :, 0:3] = hit_ob.cpu().numpy()
                HT[ti, ci, :, 3:6] = hit_oc.cpu().numpy()

                # [REV 8] keep raw null scores and the H0 control scores
                POOL.setdefault(ci, []).append(NS.cpu().numpy())   # (M, nk, 3)
                OCR[ti, ci] = oc.cpu().numpy()                      # (nk, 3)

            else:
                sig = sigs[v]
                m_ = mstar[ci]
                ci_w = nc + ss_w_offset
                ss_w_offset += 1

                A_p = sig * torch.randn((K, d, d), dtype=torch.float64, device=device, generator=gen_gpu)
                Ep_all = torch.triu(A_p) + torch.triu(A_p, diagonal=1).transpose(-2, -1)
                A_q = sig * torch.randn((K, d, d), dtype=torch.float64, device=device, generator=gen_gpu)
                Eq_all = torch.triu(A_q) + torch.triu(A_q, diagonal=1).transpose(-2, -1)
                A_nl = sig * torch.randn((K, d, d), dtype=torch.float64, device=device, generator=gen_gpu)
                Enl_all = torch.triu(A_nl) + torch.triu(A_nl, diagonal=1).transpose(-2, -1)

                Zp_all = sig * torch.randn((K, d, c), dtype=torch.float64, device=device, generator=gen_gpu)
                Zq_all = sig * torch.randn((K, d, c), dtype=torch.float64, device=device, generator=gen_gpu)
                Znl_all = sig * torch.randn((K, d, c), dtype=torch.float64, device=device, generator=gen_gpu)

                Wp_all = ss_noisy_batch_gpu(S1_t.unsqueeze(0) + Ep_all,
                                             G1_t.unsqueeze(0) + Zp_all, sig, m_, g, d)
                Wq_all = ss_noisy_batch_gpu(S0_t.unsqueeze(0) + Eq_all,
                                             G0_t.unsqueeze(0) + Zq_all, sig, m_, g, d)
                Wnl_all = ss_noisy_batch_gpu(S0_t.unsqueeze(0) + Enl_all,
                                              G0_t.unsqueeze(0) + Znl_all, sig, m_, g, d)

                acc_wp0 = float((torch.argmax(Ft_t @ Wp_all[0], dim=1) == yt_t).to(torch.float64).mean().item())
                cost_b_k1 = 100.0 * (acc1 - acc_wp0)

                CT[ti, ci] = cost_b_k1
                CT[ti, ci_w] = cost_b_k1

                sEp_cum = torch.cumsum(Ep_all, dim=0)
                sEq_cum = torch.cumsum(Eq_all, dim=0)
                sZp_cum = torch.cumsum(Zp_all, dim=0)
                sZq_cum = torch.cumsum(Zq_all, dim=0)

                # Stats adversary (B / B4): exact analytic z-test, pre-minus-post
                # convention (mean = +x x^T under H1 = deletion happened).
                xx_t = torch.outer(x_t, x_t)
                xY_t = torch.outer(x_t, Yi_t)
                for ki, b in enumerate(ks):
                    nS = xx_t - (sEp_cum[b - 1] - sEq_cum[b - 1]) / float(b)
                    nG = xY_t - (sZp_cum[b - 1] - sZq_cum[b - 1]) / float(b)
                    T_val = 0.5 * (float(x_t @ nS @ x_t) + float((x_t ** 2) @ torch.diag(nS))) \
                            + float(x_t @ nG[:, yi])
                    eff_sig = sig * (math.sqrt(b) if args.composition_mode == "total_transcript" else 1.0)
                    sdn = eff_sig * math.sqrt(2.0 / float(b)) * math.sqrt(V)
                    if args.debug_z:
                        ZDBG[(float(v), b)].append(((T_val - V) / sdn, T_val / sdn, V / sdn))
                    hit_1 = bool(T_val > zq * sdn)
                    hit_0 = bool((T_val - V) > zq * sdn)
                    HT[ti, ci, ki, 0:3] = hit_1
                    HT[ti, ci, ki, 3:6] = hit_0

                post_w_cum = torch.cumsum(Wp_all, dim=0)
                pre_w_cum = torch.cumsum(Wq_all, dim=0)
                nl_w_cum = torch.cumsum(Wnl_all, dim=0)

                x_N1b, x_N2b, t1_N1b, t1_N2b = (t_arr[ti] for t_arr in NZ_B_proj_gpu[ci])
                # [REV 12] reconstruction-bias estimate (projected on x_t), from the
                # 2*M_bw null draws of this target (same draws as the calibration).
                bias_x = (0.5 * (x_N1b.mean(dim=0) + x_N2b.mean(dim=0))) if use_center else None
                NS_b = sc_j0_from_proj(x_N1b, x_N2b, t1_N1b, t1_N2b, "B_w", bias=bias_x)

                idx_k = torch.tensor([k - 1 for k in ks], dtype=torch.long, device=device)
                k_div = ks_t.view(nk, 1, 1)
                post_wk = post_w_cum[idx_k] / k_div
                pre_wk = pre_w_cum[idx_k] / k_div
                nl_wk = nl_w_cum[idx_k] / k_div

                ob_w = sc_j0_batch(post_wk - pre_wk, pre_wk, "B_w")
                oc_w = sc_j0_batch(nl_wk - pre_wk, pre_wk, "B_w")

                # [REV 11] same per-scenario calibration as A / A2
                hit_ob_w, hit_oc_w = calibrate_channels_gpu(NS_b, ob_w, oc_w, al,
                                                            legacy_calib=args.legacy_calib)
                HT[ti, ci_w, :, 0:3] = hit_ob_w.cpu().numpy()
                HT[ti, ci_w, :, 3:6] = hit_oc_w.cpu().numpy()

    pool = {c_: np.concatenate(v_, 0) for c_, v_ in POOL.items()}   # (nt*M, nk, 3)
    return dict(h=HT, cost=CT, mstar=mstar, V=VV, Vt_mean=X["Vt_mean"], c=int(c),
                pool=pool, ocr=OCR)


def fam_defs_ext(cfgs_ext, eps_dp):
    ia = [i for i, c_ in enumerate(cfgs_ext) if c_[0] == "out"]
    ib = [i for i, c_ in enumerate(cfgs_ext) if c_[0] == "an"]
    ic = [i for i, c_ in enumerate(cfgs_ext) if c_[0] == "ss"]
    i4 = [i for i in ic if cfgs_ext[i][1] <= eps_dp]
    ic_w = [i for i, c_ in enumerate(cfgs_ext) if c_[0] == "ss_w"]
    i4_w = [i for i in ic_w if cfgs_ext[i][1] <= eps_dp]
    return {
        "A": (np.array(ia, int), False),
        "A2": (np.array(ib, int), False),
        "B4": (np.array(i4, int), True),
        "B": (np.array(ic, int), True),
        "B4_w": (np.array(i4_w, int), True),
        "B_w": (np.array(ic_w, int), True),
    }


def leaks(Hm):
    return Hm[..., 0:3]


def np_override(L, cfgs_ext, sigs, ks, Vs_mean, al):
    """[REV 9] Replace empirical leakage of 'ss' configs (stats adversary) by the
    Neyman-Pearson theoretical TPR (same value for the three scenarios)."""
    L = L.copy()
    z = norm.ppf(1.0 - al)
    for ci, (kind, v) in enumerate(cfgs_ext):
        if kind == "ss":
            for ki, k in enumerate(ks):
                th = float(norm.cdf(math.sqrt(k * Vs_mean / 2.0) / sigs[v] - z))
                L[ci, ki, :] = th
    return L


def fam_tab(Lk, C, fams, levels):
    nk = Lk.shape[1]
    out = np.full((len(FAMS), nk, 3, len(levels)), np.nan)
    for fi, f in enumerate(FAMS):
        idx, inc = fams[f]
        if len(idx) == 0:
            continue
        for ki in range(nk):
            for sc in range(3):
                if np.isnan(Lk[idx, ki, sc]).any():
                    continue
                l, c_ = frontier_pts(Lk[:, ki, sc], C, idx, inc)
                out[fi, ki, sc] = [cost_at(l, c_, v) for v in levels]
    return out


def cell_type_tab(Lk, fams, tau):
    """[REV 14b] Cell type on the SMOOTHED (PAVA) leakage, exactly as frontier_pts /
    cost_at see it.  B = tau inside [min,max] of the smoothed grid (interpolated),
    U = tau >= max smoothed leakage (all feasible: cost at the cap = UPPER bound),
    L = tau < min smoothed leakage -> cost_at returns NaN (replicate DISCARDED).
    0 = not available."""
    out = np.zeros((len(FAMS), Lk.shape[1], 3), dtype=np.int8)
    for fi, f in enumerate(FAMS):
        idx, inc = fams[f]
        if len(idx) == 0:
            continue
        for ki in range(Lk.shape[1]):
            for sc in range(3):
                l0 = Lk[idx, ki, sc]
                if np.isnan(l0).any():
                    continue
                l = np.clip(pava(l0, inc), 1e-6, 1.0)
                if tau < l.min() - 1e-12:
                    out[fi, ki, sc] = T_L
                elif tau >= l.max():
                    out[fi, ki, sc] = T_U
                else:
                    out[fi, ki, sc] = T_B
    return out

def ci(v):
    f = v[np.isfinite(v)]
    if len(f) < MIN_VALID_CELL * len(v):
        return None
    return np.percentile(f, [2.5, 97.5])


def fmt(x):
    return "cens." if not np.isfinite(x) else f"{x:+.2f}"

def p_sign(bs):
    ok = np.isfinite(bs)
    return (1 + np.sum(bs[ok] <= 0)) / (ok.sum() + 1) if ok.any() else np.nan


def p_centered(pt, bs):
    """[REV 16] Null-centred bootstrap p for H0: theta <= 0.
    Under H0 the centred replicates are bs - pt; p = P(bs - pt >= pt)."""
    ok = np.isfinite(bs)
    if (not ok.any()) or (not np.isfinite(pt)):
        return np.nan
    return (1 + np.sum(bs[ok] - pt >= pt)) / (ok.sum() + 1)


def print_zdbg(zq):
    """[REV 17] Diagnostic of the analytic z-test of B/B4."""
    if not ZDBG:
        return
    print("\n######## [DBG] z-test de B : H0 (T-V)/sd et H1 T/sd ########")
    print("   attendu : H0 mean 0, sd 1, FPR 0.05 ; H1 mean = theorie")
    for (v, b), lst in sorted(ZDBG.items()):
        a = np.array(lst)
        print(f"   eps={v:<6g} k={b:<2d} n={len(a):<5d} | H0 mean={a[:, 0].mean():+.3f} "
              f"sd={a[:, 0].std():.3f} FPR={(a[:, 0] > zq).mean():.3f} | "
              f"H1 mean={a[:, 1].mean():.3f} (theorie {a[:, 2].mean():.3f}) "
              f"TPR={(a[:, 1] > zq).mean():.3f}")
    ZDBG.clear()

def lab_ext(p):
    if p[0] == "ss_w":
        return f"B_w DP   eps={p[1]:g}"
    return lab(p)


def check_sigma_consistency(args, sigs, ks, Vt_mean):
    """[FIX G] use actual Vt_mean instead of hardcoded 2.0."""
    z = norm.ppf(1 - args.alpha)
    print("\n######## SIGMA / NP CHECK (FIX [4, G]) ########")
    print(f"Using Vt_mean = {Vt_mean:.4f} (actual per-seed mean) instead of Vt = 2.0")
    print(f"{'eps':>6s} | {'sigma':>10s} | " + " | ".join(f"{'k=' + str(k):>12s}" for k in ks))
    for e in sorted(sigs.keys()):
        sg = sigs[e]
        cells = []
        for k in ks:
            th = float(norm.cdf(math.sqrt(k * Vt_mean / 2.0) / sg - z))
            cells.append(f"{th:12.4f}")
        print(f"{e:6g} | {sg:10.4f} | " + " | ".join(cells))
    print("Compare these to the paper's 'Theory NP' column before submission.")


TESTS = [
    ("P1", "P1   : cout(A) - cout(A2) > 0", 0, 1),
    ("P2_s", "P2_s : cout(B4 stats) - cout(A2) > 0", 2, 1),
    ("P2_w", "P2_w : cout(B4 weights) - cout(A2) > 0", 4, 1),
    ("H_s", "H_s  : cout(A2) - cout(B4 stats) > 0", 1, 2),
    ("H_w", "H_w  : cout(A2) - cout(B4 weights) > 0", 1, 4),
]


def run_stratum_suite(args, D, cfgs, cfgs_ext, fams, sigs, levels, ks, stratum, device,
                       shared_sb=None):
    R = []
    t0 = time.time()
    print(f"\n>>> Execution {args.features or 'synthetique'} | Strate: {stratum} "
          f"({args.seeds} graines sur {device})...")
    for s in range(args.seeds):
        R.append(run_seed_gpu(args, D, s, cfgs, sigs, stratum, device))
        if (s + 1) % 5 == 0 or (s + 1) == args.seeds:
            el = time.time() - t0
            print(f"  graine {s + 1:02d}/{args.seeds} terminee ({el:.1f} s, {el/(s+1):.2f} s/graine)", flush=True)
   
    print_zdbg(zq=norm.ppf(1.0 - args.alpha))
    S = len(R)
    H = np.stack([r["h"] for r in R])
    CT = np.stack([r["cost"] for r in R])
    Vs = np.stack([r["V"] for r in R])
    Vt_mean = float(np.mean([r["Vt_mean"] for r in R]))
    c_eff = int(R[0]["c"])
    nt = H.shape[1]
    Vs_mean = float(Vs.mean())

    L0 = leaks(H.mean((0, 1)))
    if args.np_frontier:
        L0 = np_override(L0, cfgs_ext, sigs, ks, Vs_mean, args.alpha)
    C0 = CT.mean((0, 1))
    T0 = fam_tab(L0, C0, fams, levels)
    TY0 = cell_type_tab(L0, fams, args.prim_level)

    if shared_sb is None:
        shared_sb = np.random.default_rng(0).integers(0, S, (args.B, S))
    TB_cluster = np.zeros((args.B,) + T0.shape)
    TYB = np.zeros((args.B,) + TY0.shape, dtype=np.int8)       # [REV 14b]
    for b in range(args.B):
        sb = shared_sb[b]
        Hb = H[sb]
        Cb = CT[sb]
        Lb = leaks(Hb.mean((0, 1)))
        if args.np_frontier:
            Lb = np_override(Lb, cfgs_ext, sigs, ks, float(Vs[sb].mean()), args.alpha)
        TB_cluster[b] = fam_tab(Lb, Cb.mean((0, 1)), fams, levels)
        TYB[b] = cell_type_tab(Lb, fams, args.prim_level)

    inval = ~np.isfinite(TB_cluster[..., li0 := levels.index(args.prim_level)])
    isL = (TYB == T_L)
    avail = (TYB != T_NA)
    mism = int(((inval != isL) & avail).sum())
    print(f"   [REV 16] consistency invalid-replicate vs type-L cells: {mism} mismatching "
          f"(family,k,scenario,replicate) entries (expected 0).")


    nk = len(ks)
    kmax = nk - 1
    calib_str = "LEGACY (debug only)" if args.legacy_calib else "CONJOINT EXACT"
    print(f"\n=== fu_v4_8 v7 [{calib_str}] "
          f"(features={args.features or 'synthetique'}, gamma={args.gamma:g}, "
          f"{S} graines, {nt} cibles/graine, strate={stratum}, K={ks}, M={args.M}, B={args.B}, "
          f"Vt_mean={Vt_mean:.3f}, c={c_eff}, bw_center={args.bw_center}) ===")
    if args.np_frontier:
        print("   [REV 9] NP-FRONTIER SENSITIVITY: B/B4 leakage = theoretical NP TPR "
              "(NOT the paper default).")
    print(f"   [REV 13] bootstrap validity: contrasts/tests need >={100*MIN_VALID_CONTRAST:.0f}% "
          f"valid replicates, per-cell CIs need >={100*MIN_VALID_CELL:.0f}%.")

    print(f"\n   [REV 4] Composition mode: {args.composition_mode}")
    if args.composition_mode == "per_release":
        print(f"     eps_step <= {args.eps_dp:g} per release; total budget k*eps_step <= "
              f"{int(args.eps_dp * max(ks)):d} at k={max(ks)}.")
    else:
        eff = args.eps_dp / math.sqrt(max(ks))
        print(f"     eps_tot <= {args.eps_dp:g}; effective eps_step = eps_tot/sqrt(k) <= {eff:.3f} "
              f"at k={max(ks)}.")

    if os.environ.get("SD_FACTOR"):
        print(f"   [REV 6] SD_FACTOR = {float(os.environ['SD_FACTOR']):.2f} "
              f"(sd := kappa * sd_calibrated; kappa=1.0 is the baseline).")

    print("\n   mstar distribution per B epsilon:")
    for ci_diag, (kind, v) in enumerate(cfgs):
        if kind == "ss":
            ms = [r["mstar"].get(ci_diag) for r in R if r["mstar"].get(ci_diag) is not None]
            cnt = Counter(ms)
            print(f"      eps={v:g}: {dict(sorted(cnt.items()))}")

    print("\n######## Fuite (TPR a FPR = alpha) par config : base / ml / worst ########")
    print(f"{'config':<20s} | {'cout 1 pub':>10s} | " + " | ".join(f"{'k=' + str(k):^19s}" for k in ks))
    for ci_, cfg in enumerate(cfgs_ext):
        cells = []
        for ki in range(nk):
            b_ = L0[ci_, ki, 0]; m_ = L0[ci_, ki, 1]; w_ = L0[ci_, ki, 2]
            cells.append(f"{b_:5.3f}/{m_:5.3f}/{w_:5.3f}".center(19))
        print(f"{lab_ext(cfg):<20s} | {C0[ci_]:+10.2f} | " + " | ".join(cells))

    Hn = H.mean((0, 1))
    nul_base = Hn[..., 3]
    nul_ml = Hn[..., 4]
    nul_worst = Hn[..., 5]
    print(f"\n######## FPR sans suppression (alpha = {args.alpha:g}) [base / ml / worst] ########")
    print(f"{'config':<20s} | " + " | ".join(f"{'k=' + str(k):^19s}" for k in ks)
          + " | TPR theorique NP (B, ml)")
    for ci_, cfg in enumerate(cfgs_ext):
        cells = []
        for ki in range(nk):
            b_ = nul_base[ci_, ki]; m_ = nul_ml[ci_, ki]; w_ = nul_worst[ci_, ki]
            cells.append(f"{b_:5.3f}/{m_:5.3f}/{w_:5.3f}".center(19))
        extra = ""
        if cfg[0] == "ss":
            z = norm.ppf(1 - args.alpha)
            sg_ = sigs[cfg[1]]
            th = [float(np.mean(norm.cdf(np.sqrt(k / 2.0 * Vs) / sg_ - z))) for k in ks]
            extra = " k=" + "/".join(f"{k}:{t:.3f}" for k, t in zip(ks, th))
        print(f"{lab_ext(cfg):<20s} | " + " | ".join(cells) + " |" + extra)

    li = levels.index(args.prim_level)
    tn = {T_B: "B", T_U: "U", T_L: "L", T_NA: "-"}
    for sc_idx, sc_label in [(1, "Scenario ml (vraisemblance)"),
                             (2, "Scenario worst (union conjointe)")]:
        print(f"\n######## Frontieres ({sc_label}, fuite <= {args.prim_level:g}, Cluster Bootstrap) ########")
        print("   cell type: B bracketed | U all-feasible (cap = UPPER bound) | "
              "L none-feasible (discarded); [B/U/L %] = share of bootstrap replicates")
        print(f"   {'famille':<28s} | " + " | ".join(f"{'k=' + str(k):^30s}" for k in ks))
        for fi, f in enumerate(FAMS):
            cells = []
            for ki in range(nk):
                c_ = ci(TB_cluster[:, fi, ki, sc_idx, li])
                fr = [100 * float((TYB[:, fi, ki, sc_idx] == t).mean()) for t in (T_B, T_U, T_L)]
                tag = f"{tn[int(TY0[fi, ki, sc_idx])]}[{fr[0]:.0f}/{fr[1]:.0f}/{fr[2]:.0f}]"
                if np.isnan(T0[fi, ki, sc_idx, li]) and c_ is None:
                    cells.append(f"{'n/d ou cens. ' + tag:^30s}")
                else:
                    cells.append(f"{fmt(T0[fi, ki, sc_idx, li]):>7s} "
                                 + ("   n/d   " if c_ is None
                                    else f"[{c_[0]:+6.2f};{c_[1]:+7.2f}]") + " " + tag)
            print(f"   {FAMN[f]:<28s} | " + " | ".join(cells))

        print(f"\n######## Tests pre-specifies ({sc_label}, k={ks[kmax]}, "
              f"fuite <= {args.prim_level:g}) ########")
        for _, nm, a_, b_ in TESTS:
            dd = TB_cluster[:, a_, kmax, sc_idx, li] - TB_cluster[:, b_, kmax, sc_idx, li]
            ok = np.isfinite(dd)
            if ok.mean() < MIN_VALID_CONTRAST:
                print(f"   {nm:<42s}: non testable ({100 * ok.mean():.0f} % valides)")
                continue
            d0 = T0[a_, kmax, sc_idx, li] - T0[b_, kmax, sc_idx, li]
            lo, hi = np.percentile(dd[ok], [2.5, 97.5])
            lo_1s = np.percentile(dd[ok], 5.0)
            ps, pc = p_sign(dd), p_centered(d0, dd)
            print(f"   {nm:<42s}: {fmt(d0)} pt CI95[{lo:+.2f};{hi:+.2f}] "
                  f"(1-side 5%: {lo_1s:+.2f}) ; p_sign = {ps:.4f} ; p_cent = {pc:.4f} "
                  f"({100 * ok.mean():.0f}% val, {100 * (1 - ok.mean()):.0f}% discarded)")

    return dict(H=H, CT=CT, Vs=Vs, L0=L0, C0=C0, T0=T0, TB=TB_cluster,
                TY0=TY0, TYB=TYB,
                Vt_mean=Vt_mean, c=c_eff,
                pool_R=[(r["pool"], r["ocr"]) for r in R])


# ---------------------------------------------------------------------------
# [REV 8] pooled-rank baseline
# ---------------------------------------------------------------------------
def pooled_rank_fpr(res_by_st, cfgs, ks, al=0.05, path="pooled_rank_fpr.json"):
    """H0 FPR of a global threshold (pool-rank) vs per-target calibration.
    pool_all   : threshold = (1-al)-quantile of null scores pooled over rand+high targets
    pool_rand  : threshold from rand targets only, applied to high (realistic auditor)
    per_target : the paper's calibration (H[..., 3:6], already computed).
    FPR is measured on the single H0 control draw per target (12 per seed)."""
    def chan(a, w):
        return a[..., 2] if w == "ml" else np.maximum(a[..., 0], a[..., 1])

    acc = collections.defaultdict(list)
    PR, PH = res_by_st["rand"]["pool_R"], res_by_st["high"]["pool_R"]
    for (pr, orr), (ph, orh) in zip(PR, PH):
        for ci, (kind, v) in enumerate(cfgs):
            if kind not in ("out", "an"):
                continue
            for ki, k in enumerate(ks):
                for w in ("base", "ml"):
                    sr = chan(pr[ci][:, ki], w)
                    sh = chan(ph[ci][:, ki], w)
                    t_all = np.quantile(np.concatenate([sr, sh]), 1 - al)
                    t_rnd = np.quantile(sr, 1 - al)
                    for st, o in (("rand", orr), ("high", orh)):
                        oc_ = chan(o[:, ci, ki], w)
                        acc[(kind, v, k, w, st, "pool_all")].append(float((oc_ > t_all).mean()))
                        acc[(kind, v, k, w, st, "pool_rand")].append(float((oc_ > t_rnd).mean()))
    for st, res in res_by_st.items():
        H = res["H"]  # (S, nt, nc_total, nk, 6)
        for ci, (kind, v) in enumerate(cfgs):
            if kind in ("out", "an"):
                for ki, k in enumerate(ks):
                    for w, hi_ in (("base", 3), ("ml", 4)):
                        acc[(kind, v, k, w, st, "per_target")] = list(H[:, :, ci, ki, hi_].mean(1))

    brng = np.random.default_rng(42)
    out = {}
    for key, vals in acc.items():
        v_ = np.array(vals, dtype=float)
        bs = [v_[brng.integers(0, len(v_), len(v_))].mean() for _ in range(2000)]
        out["|".join(map(str, key))] = [float(v_.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))]
    json.dump(out, open(path, "w"))
    print(f"\n   [REV 8] wrote {path}")

    parsed = [(k_.split("|"), v_) for k_, v_ in out.items()]
    for w in ("ml", "base"):
        print(f"\n=== FPR H0, score {w} (nominal {al}) : mediane sur la grille de bruit ===")
        for kind in ("out", "an"):
            for k in (ks[0], ks[-1]):
                row = []
                for st in ("rand", "high"):
                    for m in ("per_target", "pool_all", "pool_rand"):
                        vals = [x[0] for key_, x in parsed
                                if key_[0] == kind and int(key_[2]) == k and key_[3] == w
                                and key_[4] == st and key_[5] == m]
                        row.append(f"{st[:1]}/{m[:6]}={np.median(vals):.3f}" if vals else "n/a")
                print(f"  {kind:3s} k={k:<2d} " + "  ".join(row))
    print("   Cle: h/pool_r = seuil calibre sur 'rand' applique a 'high' (indicateur decisif).")


# ---------------------------------------------------------------------------
# JSON dump (compatible build_results.py) and per-family Holm
# ---------------------------------------------------------------------------
def _jl(x):
    """Recursively convert to JSON-safe python (NaN/inf -> None)."""
    if isinstance(x, np.ndarray):
        return _jl(x.tolist())
    if isinstance(x, (list, tuple)):
        return [_jl(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (int, np.integer)):
        return int(x)
    return x


def _ci_cells(TB):
    """Per-cell 95% percentile CI over the bootstrap axis (NaN if < MIN_VALID_CELL finite)."""
    shp = TB.shape[1:]
    lo = np.full(shp, np.nan)
    hi = np.full(shp, np.nan)
    for idx in np.ndindex(*shp):
        v = TB[(slice(None),) + idx]
        f = v[np.isfinite(v)]
        if len(f) >= MIN_VALID_CELL * len(v):
            lo[idx], hi[idx] = np.percentile(f, [2.5, 97.5])
    return lo, hi


def _contrast(pt, bs):
    """[point, lo, hi, p_sign, valid_fraction, p_centered]"""
    ok = np.isfinite(bs)
    vf = float(ok.mean())
    if (not np.isfinite(pt)) or vf < MIN_VALID_CONTRAST:
        return [None, None, None, None, vf, None]
    lo, hi = np.percentile(bs[ok], [2.5, 97.5])
    return [float(pt), float(lo), float(hi), float(p_sign(bs)), vf, float(p_centered(pt, bs))]



def build_forest(res_by_st, ks, li):
    """H (high stratum, k=kmax) and DiD (high,kmax minus rand,k=1), vs B4 and B4_w."""
    kmax = len(ks) - 1
    Tr, Th = res_by_st["rand"]["T0"], res_by_st["high"]["T0"]
    TBr, TBh = res_by_st["rand"]["TB"], res_by_st["high"]["TB"]
    out = {}
    for b_idx, b in [(2, "B4"), (4, "B4_w")]:
        for sc_idx, sc in [(1, "ml"), (2, "worst")]:
            H_pt = Th[1, kmax, sc_idx, li] - Th[b_idx, kmax, sc_idx, li]
            H_bs = TBh[:, 1, kmax, sc_idx, li] - TBh[:, b_idx, kmax, sc_idx, li]
            D1_pt = Tr[1, 0, sc_idx, li] - Tr[b_idx, 0, sc_idx, li]
            D1_bs = TBr[:, 1, 0, sc_idx, li] - TBr[:, b_idx, 0, sc_idx, li]
            out[f"H|{b}|{sc}"] = _contrast(H_pt, H_bs)
            out[f"DiD|{b}|{sc}"] = _contrast(H_pt - D1_pt, H_bs - D1_bs)
    return out


def build_tests_dump(res_by_st, ks, li):
    """[REV 14b] P1/P2/H tests per stratum and scenario with valid fractions."""
    kmax = len(ks) - 1
    out = {}
    for st, res in res_by_st.items():
        T0, TB = res["T0"], res["TB"]
        for sc_idx, sc in [(1, "ml"), (2, "worst")]:
            for key, _, a_, b_ in TESTS:
                pt = T0[a_, kmax, sc_idx, li] - T0[b_, kmax, sc_idx, li]
                bs = TB[:, a_, kmax, sc_idx, li] - TB[:, b_, kmax, sc_idx, li]
                out[f"{st}|{sc}|{key}"] = _contrast(pt, bs)
    return out

def collect_pvalues_family(res_by_st, forest, ks, li):
    """[REV 16] Null-centred p-values keyed (scenario, test). Holm here is per
    (scenario, test) across datasets (legacy); the 12-test confirmatory family is
    built by holm_confirmatory.py from the *_TB.npz files."""
    kmax = len(ks) - 1
    pv = {}
    for sc_idx, sc in [(1, "ml"), (2, "worst")]:
        for st, res in res_by_st.items():
            T0, TB = res["T0"], res["TB"]
            for nm, a_, b_ in [("P1", 0, 1), ("P2_s", 2, 1), ("P2_w", 4, 1),
                               ("H_s", 1, 2), ("H_w", 1, 4)]:
                dd = TB[:, a_, kmax, sc_idx, li] - TB[:, b_, kmax, sc_idx, li]
                if np.isfinite(dd).mean() < MIN_VALID_CONTRAST:
                    continue
                pt = T0[a_, kmax, sc_idx, li] - T0[b_, kmax, sc_idx, li]
                pv[(sc, f"{nm}_{st}")] = p_centered(pt, dd)
        for b in ("B4", "B4_w"):
            p = forest[f"DiD|{b}|{sc}"][5]
            if p is not None:
                pv[(sc, f"DiD_{b}")] = p
    return pv

def write_holm_family(ds_display, pv, path=HOLM_FILE):
    """Rewrite `path`: replace rows of this dataset, recompute Holm per
    (scenario, test) across all datasets present.
    Format: dataset scenario test raw_p holm_p."""
    rows = []
    if os.path.exists(path):
        for ln in open(path).read().splitlines()[1:]:
            s = ln.split()
            if len(s) >= 5 and s[0] != ds_display:
                rows.append([s[0], s[1], s[2], float(s[3]), float(s[4])])
    for (sc, test), p in pv.items():
        rows.append([ds_display, sc, test, float(p), float(p)])
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r[1], r[2])].append(r)
    for grp in groups.values():
        adj = holm_bonferroni(np.array([r[3] for r in grp]))
        for r, a_ in zip(grp, adj):
            r[4] = float(a_)
    with open(path, "w") as fh:
        fh.write(f"{'dataset':<12s} {'scenario':<8s} {'test':<14s} "
                 f"{'raw_p':>10s} {'holm_p':>10s}\n")
        for r in rows:
            fh.write(f"{r[0]:<12s} {r[1]:<8s} {r[2]:<14s} {r[3]:>10.4f} {r[4]:>10.4f}\n")
    print(f"   [REV 5] {len(rows)} rows in {path} (Holm per family across datasets)")


def write_dump(path, a, cfgs_ext, levels, ks, res_by_st, forest, tests):
    strata = {}
    for st, r in res_by_st.items():
        lo, hi = _ci_cells(r["TB"])
        TYB = r["TYB"]
        cell_types = dict(
            codes="1=B bracketed, 2=U all-feasible (cap=upper bound), 3=L none-feasible (cost undefined, replicate discarded)",
            full=_jl(r["TY0"]),
            boot_frac_B=_jl((TYB == T_B).mean(0)),
            boot_frac_U=_jl((TYB == T_U).mean(0)),
            boot_frac_L=_jl((TYB == T_L).mean(0)),
            boot_valid_frac=_jl(np.isfinite(r["TB"]).mean(0)),
            note=" typing uses the PAVA-smoothed TPR grid (same grid as frontier_pts/cost_at)")
        strata[st] = dict(T0=_jl(r["T0"]), T0_lo=_jl(lo), T0_hi=_jl(hi),
                          C0=_jl(r["C0"]), L0=_jl(r["L0"]),
                          Vt_mean=float(r["Vt_mean"]), cell_types=cell_types)
    c_eff = int(next(iter(res_by_st.values()))["c"])
    dump = dict(
        c=c_eff, B=int(a.B), M=int(a.M), seeds=int(a.seeds),
        ks=[int(k) for k in ks], levels=[float(v) for v in levels],
        prim_level=float(a.prim_level), eps_dp=float(a.eps_dp),
        fams=list(FAMS), cfgs=[[k_, float(v)] for k_, v in cfgs_ext],
        strata=strata, forest=_jl(forest), tests=_jl(tests),
        forest_fields=["point", "lo", "hi", "p_sign", "valid_fraction", "p_centered"],
        meta=dict(script="fu_v4_8_gpu.py v7", features=a.features,
                  composition_mode=a.composition_mode, adjacency=a.adjacency,
                  gamma=a.gamma, delta=a.delta, alpha=a.alpha,
                  sd_factor=os.environ.get("SD_FACTOR", "1.0"),
                  np_frontier=bool(a.np_frontier), bw_center=a.bw_center,
                  min_valid_contrast=MIN_VALID_CONTRAST,
                  min_valid_cell=MIN_VALID_CELL),
    )
    with open(path, "w") as fh:
        json.dump(dump, fh)
    print(f"   [dump] wrote {path}")


def decomposition_2x2(res_by_st, ks, li, sc_idx, b_idx, b_lbl, sc_name, ds_name):
    """Paired cluster-bootstrap 2x2 decomposition of the A2-vs-B cost gap.
    D(st,k) = Cost_A2 - Cost_B.  All terms use the SAME resampled seeds.
    Returns {term: (point, lo, hi, p, valid_pct)} and prints a summary."""
    kmax = len(ks) - 1
    Tr, TBr = res_by_st["rand"]["T0"], res_by_st["rand"]["TB"]
    Th, TBh = res_by_st["high"]["T0"], res_by_st["high"]["TB"]

    def D0(T, ki):
        return T[1, ki, sc_idx, li] - T[b_idx, ki, sc_idx, li]

    def Db(TB, ki):
        return TB[:, 1, ki, sc_idx, li] - TB[:, b_idx, ki, sc_idx, li]

    Dr1, Drk, Dh1, Dhk = (Db(TBr, 0), Db(TBr, kmax), Db(TBh, 0), Db(TBh, kmax))
    pr1, prk, ph1, phk = (D0(Tr, 0), D0(Tr, kmax), D0(Th, 0), D0(Th, kmax))

    terms = {
        "DiD":           (phk - pr1,               Dhk - Dr1),
        "k_effect":      (prk - pr1,               Drk - Dr1),
        "lev_at_kmax":   (phk - prk,               Dhk - Drk),
        "lev_at_k1":     (ph1 - pr1,               Dh1 - Dr1),
        "INTERACTION":   ((phk - prk) - (ph1 - pr1),
                          (Dhk - Drk) - (Dh1 - Dr1)),
    }
    out = {}
    print(f"\n   2x2 decomposition [{ds_name} | {sc_name} | vs {b_lbl}]")
    for name, (pt, bs) in terms.items():
        ok = np.isfinite(bs)
        if ok.mean() < MIN_VALID_CONTRAST:
            print(f"     {name:<12s}: non testable ({100*ok.mean():.0f}% valid)")
            out[name] = (float(pt), np.nan, np.nan, np.nan, np.nan, 100*ok.mean())
            continue
        lo, hi = np.percentile(bs[ok], [2.5, 97.5])
        ps, pc = p_sign(bs), p_centered(pt, bs)
        print(f"     {name:<12s}: {pt:+7.2f} CI95[{lo:+7.2f};{hi:+7.2f}] "
              f"p_sign={ps:.4f} p_cent={pc:.4f} ({100*ok.mean():.0f}% valid)")
        out[name] = (float(pt), float(lo), float(hi), float(ps), float(pc), 100*ok.mean())

    if np.isfinite(terms["DiD"][0]) and abs(terms["DiD"][0]) > 1e-9:
        print(f"     k-only share of DiD: {100*terms['k_effect'][0]/terms['DiD'][0]:.0f}%")

    hdr = not os.path.exists(DECOMP_FILE)
    with open(DECOMP_FILE, "a") as fh:
        if hdr:
            fh.write("dataset scenario B term point lo hi p_sign p_cent valid_pct\n")
        for name, (pt, lo, hi, ps, pc, vp) in out.items():
            fh.write(f"{ds_name} {sc_name} {b_lbl.split()[0]} {name} "
                     f"{pt:.4f} {lo:.4f} {hi:.4f} {ps:.5f} {pc:.5f} {vp:.1f}\n")
    return out



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="dino_mnist.npz")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--d", type=int, default=768)
    p.add_argument("--c", type=int, default=10)
    p.add_argument("--decay", type=float, default=3.0)
    p.add_argument("--gamma", type=float, default=1e-2)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--eps_dp", type=float, default=4.0)
    p.add_argument("--mults", type=float, nargs="+",
                   default=[0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8])
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--n_high", type=int, default=20)
    p.add_argument("--npub", type=int, default=2000)
    p.add_argument("--nte", type=int, default=5000)
    p.add_argument("--nval", type=int, default=1000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--levels", type=float, nargs="+", default=[0.10, 0.15, 0.25])
    p.add_argument("--prim_level", type=float, default=0.10)
    p.add_argument("--B", type=int, default=3000)
    p.add_argument("--M", type=int, default=300)
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 5, 10])
    p.add_argument("--seq_nt", type=int, default=12)
    p.add_argument("--seq_stratum", choices=["rand", "high"], default="rand")
    p.add_argument("--both_strata", action="store_true")
    p.add_argument("--legacy_calib", action="store_true",
                   help="Debug only: legacy (broken) union calibration. NOT used in the paper.")
    p.add_argument("--np_frontier", action="store_true",
                   help="[REV 9] Sensitivity analysis: B/B4 leakage replaced by NP theory. "
                        "Not the paper default; write to a different --out_json.")
    p.add_argument("--bw_center", choices=["on", "off"], default="on",
                   help="[REV 12] B_w null: keep the estimated reconstruction bias "
                        "un-attenuated by 1/sqrt(k) (on, default) or legacy behaviour (off).")
    p.add_argument("--composition_mode", choices=["per_release", "total_transcript"],
                   default="per_release",
                   help="[REV 4] per_release: eps_step fixed (paper default). "
                        "total_transcript: eps_tot fixed, eps_step = eps_tot/sqrt(k).")
    p.add_argument("--debug_z", action="store_true",
                   help="[REV 17] print z-statistics of the analytic B test (H0/H1).")
    p.add_argument("--seq_nus", type=float, nargs="+",
                   default=[50, 100, 150, 200, 300, 450, 700, 1000, 1500, 2200, 3200])
    p.add_argument("--seq_nus2", type=float, nargs="+",
                   default=[100, 200, 300, 450, 700, 1000, 1500, 2200,
                            3200, 4800, 6400, 9600, 12800, 19200])
    p.add_argument("--seq_eps", type=float, nargs="+", default=[0.25, 0.5, 1, 2, 4, 16])
    p.add_argument("--adjacency", choices=["remove", "replace"], default="remove")
    p.add_argument("--check_sigma", action="store_true")
    p.add_argument("--out_json", default="")
    a = p.parse_args()

    a.seq_nus = sorted(a.seq_nus)
    a.seq_nus2 = sorted(a.seq_nus2)
    a.seq_eps = sorted(a.seq_eps)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Config fu_v4_8 v7 ({device}): {vars(a)}")

    if a.composition_mode == "total_transcript":
        print("   [REV 15] WARNING: with total_transcript the weight-space B_w / B4_w "
              "noise is NOT rescaled by sqrt(k) (only the stats test B/B4 is). "
              "Do not use B_w/B4_w results in this mode.")

    cfgs = ([("out", float(v)) for v in a.seq_nus] +
            [("an", float(v)) for v in a.seq_nus2] +
            [("ss", float(e)) for e in a.seq_eps])
    cfgs_ext = cfgs + [("ss_w", float(e)) for e in a.seq_eps]
    fams = fam_defs_ext(cfgs_ext, a.eps_dp)
    levels = sorted(set(a.levels) | {a.prim_level})
    ks = sorted(a.ks)
    kmax = len(ks) - 1
    li = levels.index(a.prim_level)

    D = fu_v4_3.load_data(a)
    sigs = {float(e): analytic_sigma(float(e), a.delta, sens_bound(a)) for e in a.seq_eps}

    if a.check_sigma:
        X_probe = make_ctx(a, D, 0, SEED_BASE, stratum=None)
        check_sigma_consistency(a, sigs, ks, X_probe["Vt_mean"])
        return

    strata_to_run = ["rand", "high"] if a.both_strata else [a.seq_stratum]
    shared_sb = np.random.default_rng(42).integers(0, a.seeds, (a.B, a.seeds))
    res_by_st = {}

    for st in strata_to_run:
        res_by_st[st] = run_stratum_suite(a, D, cfgs, cfgs_ext, fams, sigs,
                                           levels, ks, st, device,
                                           shared_sb=shared_sb)

    ds_name = os.path.basename(a.features).replace("dino_", "").replace(".npz", "")
    ds_disp = DS_DISPLAY.get(ds_name, ds_name)

    # npz convenience copy (includes L0, C0, cell types)
    if a.out_json:
        np.savez_compressed(a.out_json.replace(".json", "_TB.npz"),
            **{f"{st}_{k_}": np.asarray(res_by_st[st][k_])
               for st in res_by_st for k_ in ("T0", "TB", "L0", "C0", "TY0", "TYB")})

    if a.both_strata:
        forest = build_forest(res_by_st, ks, li)
        tests = build_tests_dump(res_by_st, ks, li)
        # Do not pollute the main Holm file with the sensitivity analysis
        if a.np_frontier:
            print("   [REV 9] np_frontier: Holm file NOT updated.")
        else:
            write_holm_family(ds_disp, collect_pvalues_family(res_by_st, forest, ks, li))
        if a.out_json:
            write_dump(a.out_json, a, cfgs_ext, levels, ks, res_by_st, forest, tests)
        pooled_rank_fpr(res_by_st, cfgs, ks, a.alpha,
                        path=f"pooled_rank_fpr_{ds_name}.json")
    else:
        print("   [WARN] --both_strata absent: no cross-stratum Holm / JSON dump / pooled-rank.")

    if a.both_strata:
        for sc_idx, sc_name in [(1, "Scenario ml (vraisemblance)"),
                                 (2, "Scenario worst (conjoint)")]:
            print("\n=========================================================================")
            print(f" INTERACTION LEVIER x REPUBLICATION [{sc_name}]")
            print("=========================================================================")
            T_r, TB_r = res_by_st["rand"]["T0"], res_by_st["rand"]["TB"]
            T_h, TB_h = res_by_st["high"]["T0"], res_by_st["high"]["TB"]

            for b_idx, b_lbl in [(2, "B4 (stats UB)"), (4, "B4_w (weights sym)")]:
                d_lev0 = ((T_h[1, kmax, sc_idx, li] - T_r[1, kmax, sc_idx, li])
                          - (T_h[b_idx, kmax, sc_idx, li] - T_r[b_idx, kmax, sc_idx, li]))
                d_lev_b = ((TB_h[:, 1, kmax, sc_idx, li] - TB_r[:, 1, kmax, sc_idx, li])
                           - (TB_h[:, b_idx, kmax, sc_idx, li] - TB_r[:, b_idx, kmax, sc_idx, li]))
                ok = np.isfinite(d_lev_b)
                if ok.mean() >= MIN_VALID_CONTRAST:
                    lo, hi = np.percentile(d_lev_b[ok], [2.5, 97.5])
                    p_lev = p_centered(d_lev0, d_lev_b)
                    print(f"   Delta_Levier (k=10) vs {b_lbl:<18s}: {d_lev0:+.2f} pt "
                          f"[{lo:+.2f};{hi:+.2f}] ; p = {p_lev:.4f} ({100*ok.mean():.0f}% valides)")
                else:
                    print(f"   Delta_Levier (k=10) vs {b_lbl:<18s}: non testable ({100*ok.mean():.0f}% valides)")

                did0 = ((T_h[1, kmax, sc_idx, li] - T_h[b_idx, kmax, sc_idx, li])
                        - (T_r[1, 0, sc_idx, li] - T_r[b_idx, 0, sc_idx, li]))
                did_b = ((TB_h[:, 1, kmax, sc_idx, li] - TB_h[:, b_idx, kmax, sc_idx, li])
                         - (TB_r[:, 1, 0, sc_idx, li] - TB_r[:, b_idx, 0, sc_idx, li]))
                ok2 = np.isfinite(did_b)
                if ok2.mean() >= MIN_VALID_CONTRAST:
                    lo2, hi2 = np.percentile(did_b[ok2], [2.5, 97.5])
                    p_did = p_centered(did0, did_b)
                    print(f"   Crossover DiD       vs {b_lbl:<18s}: {did0:+.2f} pt "
                          f"[{lo2:+.2f};{hi2:+.2f}] ; p = {p_did:.4f} ({100*ok2.mean():.0f}% valides)")
                else:
                    print(f"   Crossover DiD       vs {b_lbl:<18s}: non testable ({100*ok2.mean():.0f}% valides)")

            if not a.np_frontier:
                for b_idx, b_lbl in [(2, "B4 (stats UB)"), (4, "B4_w (weights sym)")]:
                    decomposition_2x2(res_by_st, ks, li, sc_idx, b_idx, b_lbl,
                                      "ml" if sc_idx == 1 else "worst", ds_name)


if __name__ == "__main__":
    main()