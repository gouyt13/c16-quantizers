"""Re-evaluate the dual cap bound for lambda(r) := linear interpolation of a saved node solution,
using a fine composite Gauss-Legendre radial rule with the chi_4 density (independent quadrature).
usage: capdual_check.py LAMFILE.npy N NPANEL
"""
import sys
import json
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar

dat = np.load(sys.argv[1]); Ncw = int(sys.argv[2]); NP = int(sys.argv[3])
rk, lk = dat[:, 0], dat[:, -1]
z, w = leggauss(8)
edges = np.linspace(0, 12, NP + 1)
r = np.concatenate([(a + b) / 2 + (b - a) / 2 * z for a, b in zip(edges[:-1], edges[1:])])
wr = np.concatenate([(b - a) / 2 * w for a, b in zip(edges[:-1], edges[1:])]) * r ** 3 * np.exp(-r * r / 2) / 2
print('radial rule mass', wr.sum(), ' E R^2', wr @ r ** 2)
lam = np.interp(r, rk, lk)          # constant extrapolation outside node range


def area(th):
    return (th - np.sin(th) * np.cos(th)) / np.pi


def Kth(th):
    return area(th) - 2 / (3 * np.pi) * np.sin(th) ** 3


def H(a):
    if a > 0:
        cs = (r * r + a * a - lam) / (2 * r * a)
    else:
        cs = np.where(lam > r * r, -1.0, 1.0)
    th = np.arccos(np.clip(cs, -1, 1))
    val = area(th) * (lam - (r - a) ** 2) - 2 * r * a * Kth(th)
    return wr @ np.maximum(val, 0.0)


ag = np.linspace(0, 6, 2401)
Hs = np.array([H(a) for a in ag])
j = Hs.argmax()
res = minimize_scalar(lambda a: -H(a), bounds=(ag[max(j - 2, 0)], ag[min(j + 2, len(ag) - 1)]), method='bounded',
                      options=dict(xatol=1e-12))
sup = max(Hs[j], -res.fun)
# list local maxima of H on the grid
loc = [(round(ag[i], 4), round(Hs[i], 6)) for i in range(1, len(ag) - 1) if Hs[i] >= Hs[i - 1] and Hs[i] >= Hs[i + 1] and Hs[i] > 1e-6]
print('local maxima of H(a):', loc)
L = (wr @ lam - Ncw * sup) / 4
print(f'sup_a H = {sup:.8f} at a = {res.x:.5f};  dual bound (fine radial rule) = {L:.6f}')
print('RESULT', json.dumps({'sup_H': sup, 'argsup_norm': float(res.x), 'dual_lower_bound': L}))
