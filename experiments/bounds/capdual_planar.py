"""Dual function of the shell-wise relaxation (Theorem thm:cap) for sixteen points in the plane.

For X ~ N(0, I_2), R = |X| and every codebook C of K points,
    E min_c |X - c|^2 >= E lambda(R) - K sup_{a >= 0} H(a),   H(a) = E_R h(lambda(R), R, a),
    h(lambda, r, a) = (2 r a / pi) (sin(theta) - c theta),  c = (r^2 + a^2 - lambda) / (2 r a),
    theta = arccos(c) clipped to [0, pi].
lambda is piecewise linear on equally spaced knots and constant beyond the last knot. The knot
values maximize the right-hand side (a concave problem; the supremum is smoothed and the
smoothing is annealed). This script is a floating-point optimization. The bound is certified for
the stored knots by experiments/certified/c/cap_dual_certified.c.

Writes results/bounds/bounds_cap_dual_lambda_2d.txt and results/bounds/bounds_planar_dual.json.
Usage: python experiments/bounds/capdual_planar.py
"""
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import RESULTS, write  # noqa: E402

K = 16
RMAX, NK, NP = 8.0, 81, 400            # knots 0, 0.1, ..., 8; radial rule: 6 Gauss nodes on 400 panels
AMAX, ASTEP = 4.0, 0.005               # grid of codeword norms for the supremum

z, w = leggauss(6)
edges = np.linspace(0, RMAX, NP + 1)
r = np.concatenate([(a + b) / 2 + (b - a) / 2 * z for a, b in zip(edges[:-1], edges[1:])])
wr = np.concatenate([(b - a) / 2 * w for a, b in zip(edges[:-1], edges[1:])]) * r * np.exp(-r * r / 2)
knots = np.linspace(0, RMAX, NK)
B = np.maximum(0, 1 - np.abs(r[:, None] - knots[None, :]) / (knots[1] - knots[0]))   # hat functions
ag = np.linspace(0, AMAX, int(round(AMAX / ASTEP)) + 1)


def h_alpha(lam, a):
    """lam: (nr,), a: (na,) -> h (na, nr) and the arc fraction alpha = dh / dlambda (na, nr)."""
    A, Rr, L = a[:, None], r[None, :], lam[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        cs = (Rr * Rr + A * A - L) / (2 * Rr * A)
    cs = np.where(A > 0, cs, np.where(L > Rr * Rr, -1.0, 1.0))
    th = np.arccos(np.clip(cs, -1, 1))
    # theta = pi where cs <= -1: the value is then -2 r a cs = lambda - r^2 - a^2 (whole circle)
    val = np.where(A > 0, 2 * Rr * A * (np.sin(th) - cs * th) / np.pi, np.maximum(L - Rr * Rr, 0.0))
    return val, th / np.pi


def neg_dual(theta, beta):
    lam = B @ theta
    hv, al = h_alpha(lam, ag)
    H = hv @ wr
    M = H.max()
    e = np.exp(beta * (H - M))
    p = e / e.sum()
    val = wr @ lam - K * (M + np.log(e.sum()) / beta)
    g = B.T @ wr - K * (B.T @ (wr * (p @ al)))
    return -val, -g


def exact(theta):
    lam = B @ theta
    H = h_alpha(lam, ag)[0] @ wr
    j = H.argmax()
    f = lambda a: -(h_alpha(lam, np.array([a]))[0] @ wr)[0]
    res = minimize_scalar(f, bounds=(ag[max(j - 2, 0)], ag[min(j + 2, len(ag) - 1)]), method="bounded",
                          options=dict(xatol=1e-12))
    sup = max(H[j], -res.fun)
    loc = [(round(float(ag[i]), 3), round(float(H[i]), 7)) for i in range(1, len(ag) - 1)
           if H[i] >= H[i - 1] and H[i] >= H[i + 1] and H[i] > 1e-7]
    return (wr @ lam - K * sup) / 2, float(sup), float(res.x), loc


def main():
    theta = 0.35 + np.maximum(knots - 2.0, 0.0) ** 2
    log = []
    for beta in (300.0, 3e3, 3e4, 3e5, 3e6):
        res = minimize(neg_dual, theta, args=(beta,), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=3000, gtol=1e-13, ftol=1e-16))
        theta = res.x
        v, sup, arg, loc = exact(theta)
        log.append({"beta": beta, "smoothed": -res.fun / 2, "dual_lower_bound": v})
        print(f"beta {beta:g}: smoothed {-res.fun / 2:.7f}  dual {v:.7f}  sup H {sup:.8f} at a = {arg:.4f}", flush=True)
    print("local maxima of H:", loc[:12])
    path = RESULTS / "bounds" / "bounds_cap_dual_lambda_2d.txt"
    np.savetxt(path, np.c_[knots, theta], fmt="%.15e",
               header="dual function lambda(r), plane: piecewise linear through (knot, value); constant beyond the last knot")
    write("bounds/bounds_planar_dual.json", {
        "experiment": "bounds_planar_dual", "K": K, "dimension": 2,
        "knots": NK, "rmax": RMAX, "radial_panels": NP, "norm_grid": [0.0, AMAX, ASTEP],
        "annealing": log, "sup_H": sup, "argsup_norm": arg, "local_maxima_of_H": loc[:12],
        "dual_lower_bound_per_dim": v, "knots_file": "bounds_cap_dual_lambda_2d.txt"})


if __name__ == "__main__":
    main()
