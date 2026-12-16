"""Decompose the cap-relaxation gap at C16(rho*,gamma*):
exact D vs cap bound with C16's actual per-shell areas vs cap bound with optimized areas.
"""
from pathlib import Path
import sys
import json
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capbound as cb

a, b = 1.697850223658, np.sqrt(2) * 1.208009659531
n = 32
z, w = leggauss(n)
edges = np.linspace(0, np.pi / 3, 3)
th = np.concatenate([(l + h) / 2 + (h - l) * z / 2 for l, h in zip(edges[:-1], edges[1:])])
wt = np.concatenate([(h - l) * w / 2 for l, h in zip(edges[:-1], edges[1:])])
T1, T2 = np.meshgrid(th, th, indexing='ij')
c1 = np.cos(np.pi / 3 - T1).ravel(); c2 = np.cos(np.pi / 3 - T2).ravel()
d1 = np.cos(T1).ravel(); d2 = np.cos(T2).ravel()
aw = (np.outer(wt, wt) / (np.pi / 3) ** 2).ravel()
zp, wp = leggauss(48)
sw = np.arctan(c1 / c2)
nodes = []
for lo, hi in ((np.zeros_like(sw), sw), (sw, np.full_like(sw, np.pi / 2))):
    for k in range(4):
        l = lo + (hi - lo) * k / 4; h = lo + (hi - lo) * (k + 1) / 4
        psi = (l + h)[None, :] / 2 + zp[:, None] * (h - l)[None, :] / 2
        W = wp[:, None] * (h - l)[None, :] / 2 * np.sin(2 * psi) * aw[None, :]
        hA = np.maximum(np.cos(psi) * c1, np.sin(psi) * c2)
        hP = (np.cos(psi) * d1 + np.sin(psi) * d2) / np.sqrt(2)
        nodes.append((W.ravel(), hA.ravel(), hP.ravel()))
W = np.concatenate([x[0] for x in nodes]); hA = np.concatenate([x[1] for x in nodes]); hP = np.concatenate([x[2] for x in nodes])
print('angular weight total', W.sum())
rs, wr = cb.rs, cb.wr
exact = 0.0; act = 0.0
for r, wgt in zip(rs, wr):
    sA = 2 * a * hA * r - a * a; sP = 2 * b * hP * r - b * b
    win = np.argmax(np.stack([np.zeros_like(sA), sA, sP]), 0)
    err = r * r - np.maximum(0, np.maximum(sA, sP))
    exact += wgt * (W @ err)
    al = [W[win == g].sum() for g in range(3)]
    # cap bound with actual group areas (each codeword in a group gets area al_g / n_g)
    val = al[0] * r * r
    for g, (ng, ag) in enumerate(((6, a), (9, b)), start=1):
        if al[g] > 0:
            # invert area(theta) = al/ng
            t = brentq(lambda x: cb.area(x) - al[g] / ng, 0, np.pi)
            val += al[g] * (r - ag) ** 2 + 2 * r * ag * ng * cb.Kfun(t)
    act += wgt * val
print(f'exact D (this rule) = {exact/4:.6f}')
print(f'cap bound with actual per-shell areas = {act/4:.6f}')
print(f'cap bound with optimized areas at C16 norms = {cb.bound([0] + [a]*6 + [b]*9):.6f}')
print('RESULT', json.dumps({'distortion_this_rule': exact / 4, 'cap_bound_actual_areas': act / 4,
                         'cap_bound_optimized_areas': cb.bound([0] + [a] * 6 + [b] * 9)}))
