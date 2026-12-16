"""Dual cap bound by smoothed concave maximization over lambda(r_k), with optional group
constraints: 'k codewords have norms in S', the rest free.

L(lambda) = sum_k w_k lambda_k - sum_groups m_g sup_{a in S_g} H(a),  H(a) = sum_k w_k h(lambda_k, r_k, a)
Any lambda gives D(C) >= L/4 for every codebook satisfying the group constraints (numerically
evaluated here: radial Gauss rule, sup over a on a grid + local refinement).
usage: capdual2.py KR SPEC...   SPEC = m:lo:hi  (e.g. 16:0:4  or 2:0:0.6 14:0:4)
"""
import os
import sys
import numpy as np
from scipy.special import roots_genlaguerre
from scipy.optimize import minimize, minimize_scalar

KR = int(sys.argv[1])
groups = []
_grids = []
for s in sys.argv[2:]:
    v = [float(x) for x in s.split(':')]
    m, ivs = v[0], list(zip(v[1::2], v[2::2]))
    groups.append((m, ivs[0][0], ivs[-1][1]))
    _grids.append(np.unique(np.concatenate([np.linspace(lo, hi, int(round((hi - lo) / 0.0025)) + 1) for lo, hi in ivs])))
    groups[-1] = (m, ivs[0][0], ivs[-1][1], ivs)
u, wu = roots_genlaguerre(KR, 1.0)
rs = np.sqrt(2 * u); wr = wu / wu.sum()


def area(th):
    return (th - np.sin(th) * np.cos(th)) / np.pi


def Kth(th):
    return area(th) - 2 / (3 * np.pi) * np.sin(th) ** 3


def h_and_alpha(lam, r, a):
    a = np.asarray(a, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        cs = (r * r + a * a - lam) / (2 * r * a)
    cs = np.where(a > 0, cs, np.where(lam > r * r, -1.0, 1.0))
    th = np.arccos(np.clip(cs, -1, 1))
    al = area(th)
    val = al * (lam - (r - a) ** 2) - 2 * r * a * Kth(th)
    return np.maximum(val, 0.0), np.where(val > 0, al, 0.0)


grids = _grids


def Hgrid(lam, ag):
    Hs = np.zeros(len(ag)); dH = np.zeros((len(ag), KR))
    for k in range(KR):
        hv, al = h_and_alpha(lam[k], rs[k], ag)
        Hs += wr[k] * hv; dH[:, k] = wr[k] * al
    return Hs, dH


def negL(lam, beta):
    val = wr @ lam; grad = wr.copy()
    for (m, lo, hi, ivs), ag in zip(groups, grids):
        Hs, dH = Hgrid(lam, ag)
        M = Hs.max(); e = np.exp(beta * (Hs - M)); p = e / e.sum()
        val -= m * (M + np.log(e.sum()) / beta)
        grad -= m * (p @ dH)
    return -val, -grad


def exact_L(lam):
    val = wr @ lam; info = []
    for (m, lo, hi, ivs), ag in zip(groups, grids):
        Hs, _ = Hgrid(lam, ag)
        j = Hs.argmax()
        # local refinement of the sup over a near the grid argmax, inside the admissible set
        f = lambda a: -sum(wr[k] * h_and_alpha(lam[k], rs[k], a)[0] for k in range(KR))
        lo2, hi2 = ag[max(j - 2, 0)], ag[min(j + 2, len(ag) - 1)]
        for l_, h_ in ivs:
            if l_ <= ag[j] <= h_:
                lo2, hi2 = max(lo2, l_), min(hi2, h_)
        r = minimize_scalar(f, bounds=(lo2, hi2), method='bounded', options=dict(xatol=1e-10))
        sup = max(Hs[j], -r.fun)
        val -= m * sup; info.append((m, lo, hi, float(r.x), sup))
    return val, info


lam = (rs * 0.6) ** 2 + 0.2          # crude start
for beta in (50.0, 300.0, 2000.0, 1e4, 5e4):
    res = minimize(negL, lam, args=(beta,), jac=True, method='L-BFGS-B', options=dict(maxiter=3000, gtol=1e-12, ftol=1e-15))
    lam = res.x
    Lx, info = exact_L(lam)
    print(f'beta {beta:g}: smoothed {-res.fun/4:.6f}  exact dual bound {Lx/4:.6f}', flush=True)
print('groups (m, lo, hi, argsup a, sup H):', [(g[0], g[1], g[2], round(g[3], 4), round(float(g[4]), 6)) for g in info])
np.save(os.environ.get('BOUNDS_OUT', '.') + '/capdual2_lam_' + '_'.join(sys.argv[2:]).replace(':', '-') + '.npy', np.c_[rs, wr, lam])
print('FINAL dual lower bound (per-dim, numerically evaluated): %.6f' % (Lx / 4))
