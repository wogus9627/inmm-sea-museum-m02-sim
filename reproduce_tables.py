# -*- coding: utf-8 -*-
"""Reproduce the main simulation experiments (Experiment 1-4) of the manuscript
with the reconstructed model (see m02_sim.py).  Writes main_tables.json.

Run:  python3 reproduce_tables.py
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m02_sim import *

OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)


def exp1(comm, reps=500, N=1000, seed=2027):
    P = {r: regime_prob(comm, r)[0] for r in ('R0', 'R1', 'R2', 'R3')}
    rng = np.random.default_rng(seed)
    out = {}
    for r in ('R0', 'R1', 'R2', 'R3'):
        rows = []
        for _ in range(reps):
            n = rng.multinomial(N, P[r].ravel()).reshape(comm['S'], G)
            ni = n.sum(1)
            cb, dsp, dtx = cbti(n, comm)
            rows.append([int((ni > 0).sum()), chao1_bc(ni), shannon(ni / N),
                         bray_curtis(ni / N, comm['p_sp']), 1 - int((ni == 1).sum()) / N, cb, dsp, dtx])
        a = np.array(rows)
        out[r] = {
            "Sobs_mean": float(a[:, 0].mean()), "Sobs_sd": float(a[:, 0].std()),
            "recovery_pct": float(a[:, 0].mean() / comm['S'] * 100),
            "Chao1bc_mean": float(a[:, 1].mean()), "Chao1bc_sd": float(a[:, 1].std()),
            "H_mean": float(a[:, 2].mean()), "H_sd": float(a[:, 2].std()),
            "H_rel_pct": float((a[:, 2].mean() / comm['H_true'] - 1) * 100),
            "BC_mean": float(a[:, 3].mean()), "BC_sd": float(a[:, 3].std()),
            "completeness_mean": float(a[:, 4].mean()),
            "CBTI_mean": float(a[:, 5].mean()), "Dspatial": float(a[:, 6].mean()), "Dtaxon": float(a[:, 7].mean()),
            "spearman_CBTI_BC": float(np.corrcoef(np.argsort(np.argsort(a[:, 5])), np.argsort(np.argsort(a[:, 3])))[0, 1]),
        }
    return out


def make_traj(comm, K=45, a=None, b=None):
    """30-yr trajectory: 3-fold linear effort increase, warming multiplier and
    K coldest species going extinct sequentially between t=2 and t=29."""
    T = 30
    ext = np.argsort(comm['theta'])[:K]
    if a is None:
        es = 2 + (np.arange(K) + 1) * 27.0 / K  # extinction years 2..29
    else:
        es = a + np.arange(K) * (b - a) / max(1, K - 1)
    pix = np.zeros((T, comm['S'], G))
    pi0 = comm['pi']; theta = comm['theta']
    for t in range(T):
        f = np.ones(comm['S'])
        for k, sp in enumerate(ext):
            f[sp] = np.clip((es[k] - t) / 3.0, 0, 1)
        v = pi0 * np.exp(0.075 * (t / 29) * (theta - 15.5))[:, None] * f[:, None]
        pix[t] = v / v.sum()
    return pix


def exp2(comm, reps=200, seed=2027):
    pix = make_traj(comm, 45)
    pisp = pix.sum(2)
    theta = comm['theta']
    trueCTI = (pisp * theta).sum(1)
    trueS = (pisp > 0).sum(1)
    tt = np.arange(30)
    true_sC = ols_slope(tt, trueCTI) * 10
    true_sS = ols_slope(tt, trueS) * 10
    wtax = np.array([6.0, 2.5, 1.2, 0.3])[comm['taxon']]
    W3 = np.exp(-LAMBDA * DISTANCES)[None, :] * wtax[:, None]
    inv = 1.0 / W3
    wt = np.minimum(inv, np.percentile(inv, 95))
    Nt = 150 + 300 * np.arange(30) / 29.0
    rng = np.random.default_rng(seed)
    raw_s, rare_s, raw_c, ipw_c, bc_raw, bc_ipw, det_raw, det_ipw = [], [], [], [], [], [], [], []
    for _ in range(reps):
        rr, rr_rare, ct, ci, br, bi = [], [], [], [], [], []
        for t in range(30):
            Pt = pix[t] * W3; Pt = Pt / Pt.sum()
            n = rng.multinomial(int(round(Nt[t])), Pt.ravel()).reshape(comm['S'], G)
            ni = n.sum(1); p = ni / ni.sum()
            rr.append((ni > 0).sum()); rr_rare.append(hurlbert(ni, 150))
            ct.append((p * theta).sum())
            p_ipw = (n * wt).sum(1) / (n * wt).sum()
            ci.append((p_ipw * theta).sum())
            br.append(bray_curtis(p, pisp[t])); bi.append(bray_curtis(p_ipw, pisp[t]))
        raw_s.append(ols_slope(tt, rr) * 10); rare_s.append(ols_slope(tt, rr_rare) * 10)
        raw_c.append(ols_slope(tt, ct) * 10); ipw_c.append(ols_slope(tt, ci) * 10)
        bc_raw.append(np.mean(br)); bc_ipw.append(np.mean(bi))
        s, pv = ols_test(tt, ct); det_raw.append(pv < 0.05 and s > 0)
        s, pv = ols_test(tt, ci); det_ipw.append(pv < 0.05 and s > 0)
    def stat(a, truth):
        a = np.array(a)
        return {"mean": float(a.mean()), "sd": float(a.std()), "bias": float(a.mean() - truth),
                "rmse": float(np.sqrt(np.mean((a - truth) ** 2)))}
    return {"true_sS": float(true_sS), "true_sC": float(true_sC),
            "true_S_end": int(trueS[-1]), "true_CTI_start": float(trueCTI[0]), "true_CTI_end": float(trueCTI[-1]),
            "raw_richness": stat(raw_s, true_sS), "rarefaction": stat(rare_s, true_sS),
            "raw_CTI": stat(raw_c, true_sC), "IPW_CTI": stat(ipw_c, true_sC),
            "raw_detect_pct": float(np.mean(det_raw) * 100), "IPW_detect_pct": float(np.mean(det_ipw) * 100),
            "BC_raw_mean": float(np.mean(bc_raw)), "BC_raw_sd": float(np.std(bc_raw)),
            "BC_IPW_mean": float(np.mean(bc_ipw)), "BC_IPW_sd": float(np.std(bc_ipw))}


def exp4(comm, reps=150, N=1000, seed=2027):
    P3, W3 = regime_prob(comm, 'R3')
    def run(mode, param):
        rng = np.random.default_rng(seed)
        bcs, hm, hr, braw = [], [], [], []
        for _ in range(reps):
            n = rng.multinomial(N, P3.ravel()).reshape(comm['S'], G)
            if mode == 'sigma':
                What = W3 * np.exp(rng.normal(0, param, size=W3.shape)) if param > 0 else W3.copy()
            elif mode == 'lam':
                What = selection_weights(comm, lam=LAMBDA * param)
            else:
                What = W3.copy()
            inv = 1.0 / What
            if mode == 'cap':
                cap = np.inf if param is None else np.percentile(inv, param)
            else:
                cap = np.percentile(inv, 95)
            wt = np.minimum(inv, cap)
            p_ipw = (n * wt).sum(1) / (n * wt).sum()
            p_raw = n.sum(1) / n.sum()
            bcs.append(bray_curtis(p_ipw, comm['p_sp'])); braw.append(bray_curtis(p_raw, comm['p_sp']))
            hm.append(abs(shannon(p_ipw) - comm['H_true'])); hr.append(abs(shannon(p_raw) - comm['H_true']))
        return {"BC_mean": float(np.mean(bcs)), "BC_sd": float(np.std(bcs)),
                "BC_raw_mean": float(np.mean(braw)), "H_MAE": float(np.mean(hm)), "H_MAE_raw": float(np.mean(hr))}
    out = {}
    for sig in (0.0, 0.5, 0.8):
        out[f"4A_sigma_{sig}"] = run('sigma', sig)
    for ratio in (0.5, 0.75, 1.0, 1.25, 1.5):
        out[f"4B_lambda_{ratio}"] = run('lam', ratio)
    for cap in (90, 95, 99, None):
        out[f"4C_tau_{cap}"] = run('cap', cap)
    return out


if __name__ == "__main__":
    t0 = time.time()
    comm = build_community()
    res = {"community": {"S": comm['S'], "H_true": comm['H_true'], "CTI_true": comm['CTI_true'],
                         "r_h_theta": comm['r_h_theta']}}
    res["exp1"] = exp1(comm)
    print("exp1 done", round(time.time() - t0, 1))
    res["exp2"] = exp2(comm)
    print("exp2 done", round(time.time() - t0, 1))
    res["exp4"] = exp4(comm)
    print("exp4 done", round(time.time() - t0, 1))
    with open(os.path.join(OUT, "main_tables.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1)[:2000])
