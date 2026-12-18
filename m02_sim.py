# -*- coding: utf-8 -*-
"""M02 manuscript simulation: reconstruction of the virtual Yellow Sea
continental-shelf community and the four Monte Carlo experiments described
in Section III of the manuscript, plus additional sensitivity experiments.

Model parameters and RNG seed follow the manuscript (Seed=2027, Python 3 /
NumPy default_rng).  The community draws reproduce the published baseline
(H'=4.6791, CTI=15.079 C, r(h,theta)=-0.552, taxon shares 9.37/21.57/28.67/
40.39 %, stratum shares 23.78/31.80/44.42 %) exactly.
"""
import numpy as np
from math import lgamma, exp, log, sqrt

S = 200
G = 30
TAX_COUNTS = [25, 45, 45, 85]
N_STRATA = 3
CELLS_PER_STRATUM = 10
STRATUM_OF_CELL = np.repeat(np.arange(N_STRATA), CELLS_PER_STRATUM)
TAXON_OF_SPECIES = np.repeat(np.arange(4), TAX_COUNTS)
WTAX = np.array([6.0, 2.5, 1.2, 0.3])[TAXON_OF_SPECIES]
DISTANCES = np.concatenate([
    np.linspace(1, 10, 10),
    np.linspace(15, 60, 10),
    np.linspace(70, 150, 10),
])
UNIT_COST = np.array([1.0, 1.8, 3.0])[STRATUM_OF_CELL]
LAMBDA = 0.035
SEED = 2027


def build_community(seed=SEED, S_size=S):
    """Return dict with true community quantities."""
    rng = np.random.default_rng(seed)
    if S_size == S:
        tax_counts = TAX_COUNTS
    else:
        raw = np.array(TAX_COUNTS, float) * S_size / S
        tax_counts = [int(np.floor(x)) for x in raw]
        rem = S_size - sum(tax_counts)
        for j in np.argsort(-(raw - np.floor(raw)))[:rem]:
            tax_counts[int(j)] += 1
    S_actual = int(sum(tax_counts))
    taxon = np.repeat(np.arange(4), tax_counts)
    A = rng.lognormal(2.0, 1.10, S_actual)
    h = rng.choice(3, size=S_actual, p=[0.25, 0.35, 0.40])
    theta = np.clip(rng.normal(np.array([17.0, 15.5, 13.5])[h], 2.2), 8, 23)
    D = np.abs(h[:, None] - STRATUM_OF_CELL[None, :])
    lo = np.where(D == 0, 0.75, np.where(D == 1, 0.10, 0.01))
    hi = np.where(D == 0, 1.25, np.where(D == 1, 0.25, 0.04))
    aff = lo + (hi - lo) * rng.uniform(size=(S_actual, G))
    M = A[:, None] * aff
    pi = M / M.sum()                       # S x G true relative abundance
    p_sp = pi.sum(1)                       # species-level true relative abundance
    H_true = float(-(p_sp * np.log(p_sp)).sum())
    CTI_true = float((p_sp * theta).sum())
    r_h_theta = float(np.corrcoef(h, theta)[0, 1])
    return dict(S=S_actual, tax_counts=tax_counts, taxon=taxon, h=h, theta=theta,
                pi=pi, p_sp=p_sp, H_true=H_true, CTI_true=CTI_true, r_h_theta=r_h_theta)


def selection_weights(comm, lam=LAMBDA, wtax=None, spatial=True, taxonomic=True):
    if wtax is None:
        wtax_sp = WTAX[:comm['S']]
    else:
        wtax_sp = np.asarray(wtax)[comm['taxon']]
    w = np.ones((comm['S'], G))
    if spatial:
        w = w * np.exp(-lam * DISTANCES)[None, :]
    if taxonomic:
        w = w * wtax_sp[:, None]
    return w


def regime_prob(comm, regime):
    """R0 unbiased, R1 spatial, R2 taxonomic, R3 combined."""
    spatial = regime in ('R1', 'R3')
    taxonomic = regime in ('R2', 'R3')
    w = selection_weights(comm, spatial=spatial, taxonomic=taxonomic)
    P = comm['pi'] * w
    return P / P.sum(), w


def shannon(p):
    p = np.asarray(p, float)
    nz = p > 0
    return float(-(p[nz] * np.log(p[nz])).sum())


def chao1_bc(ni):
    s = int((ni > 0).sum())
    f1 = int((ni == 1).sum())
    f2 = int((ni == 2).sum())
    return s + f1 * (f1 - 1) / (2.0 * (f2 + 1))


def bray_curtis(p, q):
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def hurlbert(ni, m):
    N = int(ni.sum())
    if N <= 0:
        return 0.0
    if N < m:
        m = N
    out = 0.0
    for c in ni:
        c = int(c)
        if c <= 0:
            continue
        if c > N - m:
            out += 1.0
        else:
            lr = (lgamma(N - c + 1) - lgamma(m + 1) - lgamma(N - c - m + 1)) - (
                lgamma(N + 1) - lgamma(m + 1) - lgamma(N - m + 1)
            )
            out += 1.0 - exp(lr)
    return out


def cbti(n, comm, q_stratum=None, q_taxon=None, w=(0.4, 0.4, 0.2), deffort=0.0):
    """Collection Bias & Transparency Index from an observed S x G count matrix."""
    n_tot = n.sum()
    if q_stratum is None:
        q_stratum = np.full(3, 1.0 / 3.0)
    if q_taxon is None:
        q_taxon = np.array(comm['tax_counts'], float) / comm['S']
    ps = n.sum(0)
    ps = np.bincount(STRATUM_OF_CELL, weights=ps, minlength=3) / n_tot
    pk = np.bincount(comm['taxon'], weights=n.sum(1), minlength=4) / n_tot
    dsp = float(0.5 * np.abs(ps - q_stratum).sum())
    dtx = float(0.5 * np.abs(pk - q_taxon).sum())
    return 100.0 * (1.0 - (w[0] * dsp + w[1] * dtx + w[2] * deffort)), dsp, dtx


# ---------------- Student-t p-value for OLS slope ----------------
def _betacf(a, b, x):
    MAXIT = 200
    EPS = 3e-12
    FPMIN = 1e-300
    qab = a + b; qap = a + 1.0; qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _betai(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - exp(lbeta) * _betacf(b, a, 1.0 - x) / b


def ols_slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    xm = x.mean(); ym = y.mean()
    return float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum())


def ols_test(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x)
    xm = x.mean(); ym = y.mean()
    sxx = ((x - xm) ** 2).sum(); syy = ((y - ym) ** 2).sum(); sxy = ((x - xm) * (y - ym)).sum()
    slope = sxy / sxx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else 0.0
    df = n - 2
    if r2 >= 1.0:
        p = 0.0
    else:
        t = sqrt(max(0.0, r2 * df / (1.0 - r2)))
        p = _betai(0.5 * df, 0.5, df / (df + t * t))
    return slope, p
