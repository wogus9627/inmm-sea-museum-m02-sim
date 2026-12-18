# -*- coding: utf-8 -*-
"""Additional sensitivity / robustness experiments (Section IV.5 of the
revised manuscript, items 1-5 of the review).

Writes extra_results.json.
Run:  python3 extra_experiments.py
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m02_sim import *

OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
comm = build_community()
PT = {r: regime_prob(comm, r)[0] for r in ('R0', 'R1', 'R2', 'R3')}
RES = {}


def spearman(x, y):
    rx = np.argsort(np.argsort(np.asarray(x, float))).astype(float)
    ry = np.argsort(np.argsort(np.asarray(y, float))).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------------------------------------------------------------
# A. Exp1 500 reps with per-replicate CBTI / BC (within-regime correlation)
# ---------------------------------------------------------------------
def run_exp1(reps=500, N=1000, seed=2027, regimes=('R0', 'R1', 'R2', 'R3'), P_override=None):
    rng = np.random.default_rng(seed)
    out = {}
    for r in regimes:
        P = P_override if (r == 'R4' and P_override is not None) else PT[r]
        rows = []
        for _ in range(reps):
            n = rng.multinomial(N, P.ravel()).reshape(S, G)
            ni = n.sum(1)
            cb, dsp, dtx = cbti(n, comm)
            rows.append([(ni > 0).sum(), chao1_bc(ni), shannon(ni / N), bray_curtis(ni / N, comm['p_sp']),
                         1 - (ni == 1).sum() / N, cb, dsp, dtx])
        out[r] = np.array(rows)
    return out


e1 = run_exp1()
res1 = {}
for r in ('R0', 'R1', 'R2', 'R3'):
    a = e1[r]
    res1[r] = dict(Sobs_mean=float(a[:, 0].mean()), recovery_pct=float(a[:, 0].mean() / S * 100),
                   BC_mean=float(a[:, 3].mean()), BC_sd=float(a[:, 3].std()),
                   CBTI_mean=float(a[:, 5].mean()), Dsp=float(a[:, 6].mean()), Dtx=float(a[:, 7].mean()),
                   spearman_CBTI_BC=spearman(a[:, 5], a[:, 3]))
RES["exp1_within_regime"] = res1
allc = np.vstack([e1[r][:, [5, 3]] for r in ('R0', 'R1', 'R2', 'R3')])
RES["exp1_pooled_spearman"] = spearman(allc[:, 0], allc[:, 1])
w_r4 = selection_weights(comm, lam=0.02, wtax=np.array([2.5, 1.8, 1.2, 0.7])[comm['taxon']])
P4 = comm['pi'] * w_r4; P4 = P4 / P4.sum()
e1_r4 = run_exp1(regimes=('R4',), seed=2027 + 99, P_override=P4)['R4']
RES["exp1_R4_out_of_sample"] = dict(
    condition="lambda=0.02, wtax=[2.5,1.8,1.2,0.7], N=1000, 500 reps",
    CBTI_mean=float(e1_r4[:, 5].mean()), BC_mean=float(e1_r4[:, 3].mean()),
    spearman_CBTI_BC=spearman(e1_r4[:, 5], e1_r4[:, 3]))

# ---------------------------------------------------------------------
# B. Exp3 additional: threshold sensitivity, same-budget A, IPW for B/C/D
# ---------------------------------------------------------------------
taxon = comm['taxon']
block_masks = []
for s in range(3):
    for k in range(4):
        mask = np.zeros((S, G), bool)
        mask[taxon == k, s * 10:(s + 1) * 10] = True
        block_masks.append((s, k, mask))
block_prob = []
for s, k, mask in block_masks:
    p = PT['R3'] * mask
    block_prob.append(p / p.sum())
block_cost = np.array([UNIT_COST[s * 10] for s, k, m in block_masks])
MEAN_COST_A = float((PT['R3'].sum(0) * UNIT_COST).sum())


def alloc_proportional(weights, total):
    w = np.asarray(weights, float)
    if w.sum() <= 0:
        w = np.ones_like(w)
    raw = w / w.sum() * total
    base = np.floor(raw).astype(int)
    rem = int(total - base.sum())
    for j in np.argsort(-(raw - base))[:rem]:
        base[j] += 1
    return base


def block_stats(cum):
    cov = np.zeros(12); chao = np.zeros(12); sobs = np.zeros(12)
    for b, (s, k, mask) in enumerate(block_masks):
        nb = cum[mask]; n = nb.sum()
        if n <= 0:
            cov[b] = 0.0; chao[b] = 0.0; sobs[b] = 0.0
        else:
            f1 = (nb == 1).sum()
            cov[b] = max(0.0, 1.0 - f1 / n)
            sobs[b] = (nb > 0).sum()
            chao[b] = chao1_bc(nb)
    return cov, chao, sobs


def simulate_exp3(seed=2027, reps=200, years=10):
    rng = np.random.default_rng(seed)
    pols = ['A', 'B', 'C', 'D', 'A580']
    out = {k: dict(traj=[], s5=[], s10=[], bc=[], bc_ipw=[], cbti=[], cost=[]) for k in pols}
    w3_inv = 1.0 / (np.exp(-LAMBDA * DISTANCES)[None, :] * np.array([6.0, 2.5, 1.2, 0.3])[comm['taxon']][:, None])
    wt = np.minimum(w3_inv, np.percentile(w3_inv, 95))
    P3 = PT['R3']
    for _ in range(reps):
        for pol in pols:
            cum = np.zeros((S, G), int); cost = 0.0; traj = []; s5 = None
            for yr in range(1, years + 1):
                if pol == 'A':
                    n_yr = rng.multinomial(300, P3.ravel()).reshape(S, G)
                elif pol == 'A580':
                    n_yr = rng.multinomial(int(round(580.0 / MEAN_COST_A)), P3.ravel()).reshape(S, G)
                elif pol == 'B':
                    n_yr = np.zeros((S, G), int)
                    for b in range(12):
                        n_yr += rng.multinomial(25, block_prob[b].ravel()).reshape(S, G)
                elif pol == 'C':
                    cov, chao, sobs = block_stats(cum)
                    w = (1.0 - cov + 0.02) * np.sqrt(np.maximum(1.0, chao - sobs))
                    counts = alloc_proportional(w, 300)
                    n_yr = np.zeros((S, G), int)
                    for b in range(12):
                        if counts[b] > 0:
                            n_yr += rng.multinomial(int(counts[b]), block_prob[b].ravel()).reshape(S, G)
                else:  # D
                    cov, chao, sobs = block_stats(cum)
                    w = (1.0 - cov + 0.02) * np.sqrt(np.maximum(1.0, chao - sobs)) / block_cost
                    counts = np.floor((w / w.sum() * 580.0) / block_cost).astype(int)
                    n_yr = np.zeros((S, G), int)
                    for b in range(12):
                        if counts[b] > 0:
                            n_yr += rng.multinomial(int(counts[b]), block_prob[b].ravel()).reshape(S, G)
                cum += n_yr
                cost += float((n_yr.sum(0) * UNIT_COST).sum())
                tot = int((cum.sum(1) > 0).sum()); traj.append(tot)
                if yr == 5:
                    s5 = tot
            cs = cum.sum(1); s10 = int((cs > 0).sum())
            d = out[pol]
            d['traj'].append(traj); d['s5'].append(s5); d['s10'].append(s10)
            p_raw = cs / cs.sum()
            d['bc'].append(bray_curtis(p_raw, comm['p_sp']))
            p_ipw = (cum * wt).sum(1) / (cum * wt).sum()
            d['bc_ipw'].append(bray_curtis(p_ipw, comm['p_sp']))
            d['cbti'].append(cbti(cum, comm)[0]); d['cost'].append(cost)
    return out


o3 = simulate_exp3()
thresholds = [160, 170, 180, 190]; labels = ['80%', '85%', '90%', '95%']
exp3_res = {}
for pol in ['A', 'B', 'C', 'D', 'A580']:
    d = o3[pol]; traj = np.array(d['traj'])
    exp3_res[pol] = dict(s5=float(np.mean(d['s5'])), s10=float(np.mean(d['s10'])), s10_sd=float(np.std(d['s10'])),
                         bc=float(np.mean(d['bc'])), bc_sd=float(np.std(d['bc'])),
                         bc_ipw=float(np.mean(d['bc_ipw'])), bc_ipw_sd=float(np.std(d['bc_ipw'])),
                         cbti=float(np.mean(d['cbti'])), cost=float(np.mean(d['cost'])), thresholds={})
    for thr, lab in zip(thresholds, labels):
        hit = traj >= thr; reached = hit.any(1)
        T = np.where(reached, np.argmax(hit, 1) + 1, 11)
        exp3_res[pol]['thresholds'][lab] = dict(threshold_species=thr,
                                                reach_pct=float(reached.mean() * 100),
                                                rmst=float(np.minimum(T, 10).mean()),
                                                median_T=float(np.median(T)))
RES["exp3_extra"] = exp3_res
RES["mean_cost_A"] = MEAN_COST_A

# ---------------------------------------------------------------------
# C. Exp2 / Exp1 parameter sensitivity: rarefaction m, extinction scale,
#    lambda, w_tax, species-pool size S
# ---------------------------------------------------------------------
def exp2_param(K=45, m=150, reps=100, seed=2027, collect_m=None):
    pix = make_traj(comm, K) if False else None
    T = 30
    ext = np.argsort(comm['theta'])[:K]
    es = 2 + (np.arange(K) + 1) * 27.0 / K
    pisp = np.zeros((T, S))
    for t in range(T):
        f = np.ones(S)
        for k, sp in enumerate(ext):
            f[sp] = np.clip((es[k] - t) / 3.0, 0, 1)
        v = comm['p_sp'] * np.exp(0.075 * (t / 29) * (comm['theta'] - 15.5)) * f
        pisp[t] = v / v.sum()
    tt = np.arange(T)
    theta = comm['theta']
    trueCTI = (pisp * theta).sum(1); trueS = (pisp > 0).sum(1)
    true_sC = ols_slope(tt, trueCTI) * 10; true_sS = ols_slope(tt, trueS) * 10
    wtax = np.array([6.0, 2.5, 1.2, 0.3])[comm['taxon']]
    W3 = np.exp(-LAMBDA * DISTANCES)[None, :] * wtax[:, None]
    wt = np.minimum(1.0 / W3, np.percentile(1.0 / W3, 95))
    Nt = 150 + 300 * np.arange(T) / 29.0
    rng = np.random.default_rng(seed)
    ms = collect_m or [m]
    raw_rs, rare, raw_cti, ipw_cti, det = [], {mm: [] for mm in ms}, [], [], []
    pix_grid = comm['pi'][None, :, :] * np.exp(0.075 * (np.arange(T)[:, None, None] / 29) * (theta - 15.5)[None, :, None])
    # apply extinction factor per t
    for t in range(T):
        f = np.ones(S)
        for k, sp in enumerate(ext):
            f[sp] = np.clip((es[k] - t) / 3.0, 0, 1)
        pix_grid[t] = pix_grid[t] * f[:, None]
        pix_grid[t] /= pix_grid[t].sum()
    for _ in range(reps):
        rr, rrare = [], {mm: [] for mm in ms}; ct, ci = [], []
        for t in range(T):
            Pt = pix_grid[t] * W3; Pt = Pt / Pt.sum()
            n = rng.multinomial(int(round(Nt[t])), Pt.ravel()).reshape(S, G)
            ni = n.sum(1); p = ni / ni.sum()
            rr.append((ni > 0).sum()); ct.append((p * theta).sum())
            p_ipw = (n * wt).sum(1) / (n * wt).sum(); ci.append((p_ipw * theta).sum())
            for mm in ms:
                rrare[mm].append(hurlbert(ni, min(mm, int(ni.sum()))))
        raw_rs.append(ols_slope(tt, rr) * 10); raw_cti.append(ols_slope(tt, ct) * 10)
        ipw_cti.append(ols_slope(tt, ci) * 10)
        for mm in ms:
            rare[mm].append(ols_slope(tt, rrare[mm]) * 10)
        s, pv = ols_test(tt, ci); det.append(pv < 0.05 and s > 0)
    return dict(K=K, true_sS=float(true_sS), true_sC=float(true_sC),
                raw_rs=float(np.mean(raw_rs)), raw_rs_sd=float(np.std(raw_rs)),
                raw_cti=float(np.mean(raw_cti)), raw_cti_sd=float(np.std(raw_cti)),
                ipw_cti=float(np.mean(ipw_cti)), ipw_cti_sd=float(np.std(ipw_cti)),
                ipw_det_pct=float(np.mean(det) * 100),
                rare={str(k): [float(np.mean(v)), float(np.std(v))] for k, v in rare.items()})


RES["m_sensitivity"] = exp2_param(K=45, reps=200, collect_m=[50, 75, 100, 125, 150])
RES["extinction_scale"] = {str(K): exp2_param(K=K, reps=100) for K in (20, 45, 70)}


def exp1_cond(c, lam=0.035, wtax_vec=None, reps=200, regime='R3', N=1000, seed=2027):
    if wtax_vec is None:
        wtax_vec = np.array([6.0, 2.5, 1.2, 0.3])
    w = np.exp(-lam * DISTANCES)[None, :] * np.array(wtax_vec)[c['taxon']][:, None]
    if regime == 'R0':
        w = np.ones_like(w)
    P = c['pi'] * w; P = P / P.sum()
    wt = np.minimum(1.0 / w, np.percentile(1.0 / w, 95))
    rng = np.random.default_rng(seed)
    s_obs, bc, bc_ipw = [], [], []
    for _ in range(reps):
        n = rng.multinomial(N, P.ravel()).reshape(c['S'], G)
        ni = n.sum(1); s_obs.append((ni > 0).sum())
        p = ni / N; bc.append(bray_curtis(p, c['p_sp']))
        p_ipw = (n * wt).sum(1) / (n * wt).sum(); bc_ipw.append(bray_curtis(p_ipw, c['p_sp']))
    return dict(Sobs=float(np.mean(s_obs)), recovery_pct=float(np.mean(s_obs) / c['S'] * 100),
                BC=float(np.mean(bc)), BC_sd=float(np.std(bc)),
                BC_ipw=float(np.mean(bc_ipw)), BC_ipw_sd=float(np.std(bc_ipw)))


RES["lambda_sensitivity"] = {str(l): exp1_cond(comm, lam=l) for l in (0.02, 0.035, 0.05)}
RES["wtax_sensitivity"] = {
    name: dict(weights=vec, **exp1_cond(comm, wtax_vec=vec))
    for name, vec in [("mild", [4.0, 2.0, 1.2, 0.6]), ("base", [6.0, 2.5, 1.2, 0.3]), ("strong", [8.0, 3.0, 1.2, 0.15])]
}
RES["S_sensitivity"] = {}
for Ssz in (150, 200, 250):
    c2 = build_community(seed=2027, S_size=Ssz)
    RES["S_sensitivity"][str(Ssz)] = dict(S=c2['S'], H_true=c2['H_true'], CTI_true=c2['CTI_true'],
                                          R0=exp1_cond(c2, regime='R0'), R3=exp1_cond(c2, regime='R3'))

with open(os.path.join(OUT, "extra_results.json"), "w") as f:
    json.dump(RES, f, ensure_ascii=False, indent=1)
print(json.dumps(RES, ensure_ascii=False, indent=1)[:3000])
print("saved", os.path.join(OUT, "extra_results.json"))
