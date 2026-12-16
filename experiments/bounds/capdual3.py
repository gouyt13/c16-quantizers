"""Dual cap bound with lambda(r) piecewise linear on knots, optimized against a fine composite
Gauss-Legendre radial rule (chi_4 density on [0, RMAX]); optional group constraints as in capdual2.
Reports the exact (max, not smoothed) dual value for the final lambda, with the sup over a on a
grid plus local refinement. Numerical evaluation only.
usage: capdual3.py NKNOT NPANEL INIT(npy|none) AGRIDSTEP SPEC...
"""
import os
import sys
import json
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize, minimize_scalar

NK, NP = int(sys.argv[1]), int(sys.argv[2])
INIT = sys.argv[3]
AGSTEP = float(sys.argv[4])
specs = sys.argv[5:]
RMAX = 9.0
z, w = leggauss(6)
edges = np.linspace(0, RMAX, NP + 1)
r = np.concatenate([(a + b) / 2 + (b - a) / 2 * z for a, b in zip(edges[:-1], edges[1:])])
wr = np.concatenate([(b - a) / 2 * w for a, b in zip(edges[:-1], edges[1:])]) * r ** 3 * np.exp(-r * r / 2) / 2
knots = np.linspace(0, RMAX, NK)
# hat-function basis: lambda(r) = B @ theta
B = np.maximum(0, 1 - np.abs(r[:, None] - knots[None, :]) / (knots[1] - knots[0]))

groups = []
for s in specs:
    v = [float(x) for x in s.split(':')]
    m, ivs = v[0], list(zip(v[1::2], v[2::2]))
    ag = np.unique(np.concatenate([np.linspace(lo, hi, int(round((hi - lo) / AGSTEP)) + 1) for lo, hi in ivs]))
    groups.append((m, ivs, ag))


def area(th):
    return (th - np.sin(th) * np.cos(th)) / np.pi


def Kth(th):
    return area(th) - 2 / (3 * np.pi) * np.sin(th) ** 3


def h_alpha(lam, a):
    """lam: (nr,), a: (na,) -> h (na,nr), alpha (na,nr)"""
    A = a[:, None]; Rr = r[None, :]; L = lam[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        cs = (Rr * Rr + A * A - L) / (2 * Rr * A)
    cs = np.where(A > 0, cs, np.where(L > Rr * Rr, -1.0, 1.0))
    th = np.arccos(np.clip(cs, -1, 1))
    al = area(th)
    val = al * (L - (Rr - A) ** 2) - 2 * Rr * A * Kth(th)
    pos = val > 0
    return np.where(pos, val, 0.0), np.where(pos, al, 0.0)


def negL(theta, beta):
    lam = B @ theta
    val = wr @ lam; g = B.T @ wr
    for m, ivs, ag in groups:
        hv, al = h_alpha(lam, ag)
        H = hv @ wr
        M = H.max(); e = np.exp(beta * (H - M)); p = e / e.sum()
        val -= m * (M + np.log(e.sum()) / beta)
        g -= m * (B.T @ (wr * (p @ al)))
    return -val, -g


def exact(theta):
    lam = B @ theta
    val = wr @ lam; info = []
    for m, ivs, ag in groups:
        hv, _ = h_alpha(lam, ag)
        H = hv @ wr
        j = H.argmax()
        lo2, hi2 = ag[max(j - 2, 0)], ag[min(j + 2, len(ag) - 1)]
        for l_, h_ in ivs:
            if l_ <= ag[j] <= h_:
                lo2, hi2 = max(lo2, l_), min(hi2, h_)
        f = lambda a: -(h_alpha(lam, np.array([a]))[0] @ wr)[0]
        res = minimize_scalar(f, bounds=(lo2, hi2), method='bounded', options=dict(xatol=1e-12))
        sup = max(H[j], -res.fun)
        loc = [(round(ag[i], 3), round(H[i], 6)) for i in range(1, len(ag) - 1) if H[i] >= H[i - 1] and H[i] >= H[i + 1] and H[i] > 1e-7]
        val -= m * sup; info.append((m, ivs, round(float(res.x), 4), round(float(sup), 7), loc[:6]))
    return val / 4, info


if INIT != 'none':
    d0 = np.load(INIT)
    theta = np.interp(knots, d0[:, 0], d0[:, -1])
else:
    theta = (knots * 0.6) ** 2 + 0.2
for beta in ((3e3, 3e4, 3e5) if INIT != 'none' else (300.0, 3000.0, 3e4, 3e5)):
    res = minimize(negL, theta, args=(beta,), jac=True, method='L-BFGS-B', options=dict(maxiter=1500, gtol=1e-12, ftol=1e-15))
    theta = res.x
    v, info = exact(theta)
    print(f'beta {beta:g}: smoothed {-res.fun/4:.6f}  exact dual {v:.6f}', flush=True)
for g in info:
    print('  group', g)
print('FINAL dual lower bound (per-dim, numerically evaluated, fine radial rule): %.6f' % v)
np.save(os.environ.get('BOUNDS_OUT', '.') + '/capdual3_theta_' + '_'.join(specs).replace(':', '-') + '.npy', np.c_[knots, theta])
print('RESULT', json.dumps({'dual_lower_bound': v, 'knots_file': os.environ.get('BOUNDS_OUT', '.') + '/capdual3_theta_'
                         + '_'.join(specs).replace(':', '-') + '.npy'}))
