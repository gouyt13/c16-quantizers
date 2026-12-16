"""Floating-point dual lower bound (Lemma lem:dual) for K-point codebooks of N(0, I_p), any p >= 2
(exploratory; not used by the paper, not certified).

For every codebook C of K points and every lambda,
    E min_c |X - c|^2 >= E lambda(R) - K sup_{t >= 0} W(t),   W(t) = E (lambda(|X|) - |X - t e_1|^2)_+ .
With X = R V and u = V_1 (density c_p (1 - u^2)^((p-3)/2) on [-1, 1]),
    W(t) = E_R [2 R t G_p(z)],  z = (R^2 + t^2 - lambda(R)) / (2 R t),  G_p(z) = E (u - z)_+ ,
    G_p(z) = c_p (1 - z^2)^((p-1)/2) / (p - 1) - z S_p(z) on [-1, 1],  S_p(z) = P(u > z),
    G_p(z) = -z for z <= -1 and 0 for z >= 1;  dW / dlambda(r) = S_p(z).
lambda is piecewise linear on equally spaced knots on [0, RMAX] and zero beyond RMAX (the radial
rule stops there). The certified bound (experiments/certified/c/cap_dual_certified.c) reads the same
knots with lambda constant beyond the last knot, as the paper states; weak duality holds for that
function, and the header "zero beyond the last knot" of the stored files describes this float model. The knot values maximize the bound: a concave problem; the supremum over t is
smoothed and the smoothing is annealed, as in experiments/bounds/capdual_planar.py. The reported
value uses the exact supremum (fine grid of t plus a local refinement) and a Monte Carlo check of
W at the maximizer.

Usage: python dual_bound.py --p 8 --K 16 --out DIR [--rmax 9 --spacing 0.1 --tmax 7]
Writes DIR/dual_p{p}_K{K}.json and DIR/dual_p{p}_K{K}_lambda.txt.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betainc, gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "certified"))
from envmeta import environment  # noqa: E402


class Dual:
    def __init__(self, p, K, rmax, spacing, panels, tmax, tstep, table=False):
        self.p, self.K = p, K
        # table: S_p(cos(angle)) by linear interpolation on a fine grid of angles (optimization only)
        self.ang = np.linspace(0, math.pi, 400001) if table else None
        if table:
            c = np.cos(self.ang)
            half = 0.5 * betainc((p - 1) / 2, 0.5, np.sin(self.ang) ** 2)
            self.tab = np.where(c >= 0, half, 1 - half)
        z, w = leggauss(6)
        e = np.linspace(0, rmax, panels + 1)
        self.r = np.concatenate([(a + b) / 2 + (b - a) / 2 * z for a, b in zip(e[:-1], e[1:])])
        logdens = (p - 1) * np.log(self.r) - self.r ** 2 / 2 - (p / 2 - 1) * math.log(2) - gammaln(p / 2)
        self.wr = np.concatenate([(b - a) / 2 * w for a, b in zip(e[:-1], e[1:])]) * np.exp(logdens)
        self.knots = np.linspace(0, rmax, int(round(rmax / spacing)) + 1)
        self.B = np.maximum(0, 1 - np.abs(self.r[:, None] - self.knots[None, :]) / spacing)
        self.cp = math.exp(gammaln(p / 2) - gammaln((p - 1) / 2)) / math.sqrt(math.pi)
        self.tmax, self.tstep = tmax, tstep
        self.tg = np.linspace(0, tmax, int(round(tmax / tstep)) + 1)

    def surv(self, z):
        """S_p(z) = P(u > z) for z in [-1, 1]."""
        if self.ang is not None:
            return np.interp(np.arccos(z), self.ang, self.tab)
        half = 0.5 * betainc((self.p - 1) / 2, 0.5, 1 - z * z)
        return np.where(z >= 0, half, 1 - half)

    def w_alpha(self, lam, t):
        """lam (nr,), t (nt,) -> integrand of W (nt, nr) and dW/dlambda (nt, nr)."""
        T, R, L = t[:, None], self.r[None, :], lam[None, :]
        d = 2 * R * T
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (R * R + T * T - L) / d
        z = np.where(T > 0, z, np.where(L > R * R, -2.0, 2.0))
        zc = np.clip(z, -1, 1)
        S = self.surv(zc)
        G = self.cp * (1 - zc * zc) ** ((self.p - 1) / 2) / (self.p - 1) - zc * S
        val = np.where(z <= -1, L - R * R - T * T, np.where(z >= 1, 0.0, d * G))
        return val, S

    def W(self, lam, t):
        return self.w_alpha(lam, np.atleast_1d(np.asarray(t, float)))[0] @ self.wr

    def neg_smooth(self, theta, beta):
        lam = self.B @ theta
        val, al = self.w_alpha(lam, self.tg)
        H = val @ self.wr
        M = H.max()
        e = np.exp(beta * (H - M))
        q = e / e.sum()
        f = self.wr @ lam - self.K * (M + math.log(e.sum()) / beta)
        g = self.B.T @ self.wr - self.K * (self.B.T @ (self.wr * (q @ al)))
        return -f, -g

    def exact(self, theta):
        lam = self.B @ theta
        H = self.W(lam, self.tg)
        j = int(H.argmax())
        lo, hi = self.tg[max(j - 2, 0)], self.tg[min(j + 2, len(self.tg) - 1)]
        res = minimize_scalar(lambda t: -self.W(lam, t)[0], bounds=(lo, hi), method="bounded",
                              options=dict(xatol=1e-12))
        sup = max(float(H[j]), -float(res.fun))
        loc = [(round(float(self.tg[i]), 3), float(H[i])) for i in range(1, len(H) - 1)
               if H[i] >= H[i - 1] and H[i] >= H[i + 1] and H[i] > 1e-9]
        mean = float(self.wr @ lam)
        return dict(mean_lambda=mean, sup_W=sup, argsup=float(res.x), W_at_tmax=float(H[-1]),
                    local_maxima=loc[:12], bound_total=mean - self.K * sup,
                    bound_per_dim=(mean - self.K * sup) / self.p)


def mc_check(dual, theta, t, n=1 << 24, seed=0):
    """Monte Carlo value of W(t) for the final lambda; independent of the formula for G_p."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(16):
        X = rng.standard_normal((n // 16, dual.p))
        R = np.linalg.norm(X, axis=1)
        lam = np.where(R <= dual.knots[-1], np.interp(R, dual.knots, theta), 0.0)
        vals.append(np.maximum(lam - (R * R - 2 * t * X[:, 0] + t * t), 0.0))
    v = np.concatenate(vals)
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--rmax", type=float, default=9.0)
    ap.add_argument("--spacing", type=float, default=0.1)
    ap.add_argument("--panels", type=int, default=1500, help="radial panels of the reported value")
    ap.add_argument("--tmax", type=float, default=7.0)
    ap.add_argument("--tstep", type=float, default=0.005)
    ap.add_argument("--opt-panels", type=int, default=200)
    ap.add_argument("--opt-tmax", type=float, default=4.0)
    ap.add_argument("--opt-tstep", type=float, default=0.01)
    ap.add_argument("--init-radius", type=float, default=1.8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # Every lambda gives a valid bound, so the optimization may use a coarser rule than the report.
    D = Dual(a.p, a.K, a.rmax, a.spacing, a.panels, a.tmax, a.tstep)
    O = Dual(a.p, a.K, a.rmax, a.spacing, a.opt_panels, a.opt_tmax, a.opt_tstep, table=True)
    s = a.init_radius
    theta = np.maximum(D.knots ** 2 - 2 * s * s * D.knots / math.sqrt(a.p) + s * s, 0.05)
    log, best = [], None
    for beta in (300.0, 3e3, 3e4, 3e5, 3e6):
        res = minimize(O.neg_smooth, theta, args=(beta,), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=3000, maxfun=4500, gtol=1e-13, ftol=1e-16))
        theta = res.x
        ex = D.exact(theta)
        log.append(dict(beta=beta, iterations=int(res.nit), smoothed_per_dim=-float(res.fun) / a.p,
                        bound_per_dim=ex["bound_per_dim"]))
        print(f"p={a.p} K={a.K} beta {beta:g}: nit {res.nit}  smoothed {-res.fun / a.p:.7f}  "
              f"bound {ex['bound_per_dim']:.7f}  sup W {ex['sup_W']:.8f} at t = {ex['argsup']:.4f}", flush=True)
        if best is None or ex["bound_total"] > best[0]["bound_total"]:
            best = (ex, theta.copy())
    ex, theta = best
    mc, se = mc_check(D, theta, ex["argsup"])
    print(f"Monte Carlo W(argsup) = {mc:.7f} +- {se:.7f}; quadrature {ex['sup_W']:.7f}")
    print("local maxima of W:", ex["local_maxima"])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"dual_p{a.p}_K{a.K}"
    np.savetxt(out / f"{stem}_lambda.txt", np.c_[D.knots, theta], fmt="%.15e",
               header="lambda(r): piecewise linear through (knot, value); zero beyond the last knot")
    with open(out / f"{stem}.json", "w") as f:
        json.dump({"environment": environment(), "experiment": "k16_family_dual_bound",
                   "note": "floating point, not certified", "p": a.p, "K": a.K,
                   "rmax": a.rmax, "knot_spacing": a.spacing, "radial_panels": a.panels,
                   "norm_grid": [0.0, a.tmax, a.tstep],
                   "optimization": {"radial_panels": a.opt_panels, "norm_grid": [0.0, a.opt_tmax, a.opt_tstep]},
                   "annealing": log, **ex, "mc_W_at_argsup": [mc, se],
                   "knots_file": f"{stem}_lambda.txt"}, f, indent=1)
    print(f"wrote {out / (stem + '.json')}")


if __name__ == "__main__":
    main()
