"""Second-order check of the regular simplex (K = 3..16) and the cross-polytope (p = 2..8) as Lloyd
fixed points of N(0, I) (floating point, not a proof). Its eigenvalues are the independent
floating-point check with which Appendix sec:k16-cert compares the least eigenvalues of the enclosed
Hessian (floating-point estimates, not certified).

Validation of the facet formula (facet_hessian.py):
  - u^T H u = 2 along the scaling direction u = C / s (exact for every s, since
    D(s u) = E|X|^2 - 2 s E max<X, u_i> + s^2 for equal-norm codebooks), also off the critical radius;
  - H R = 0 for the rotation directions R (rotation invariance at a critical point);
  - Monte Carlo central differences of the gradient g_i = 2 (m_i c_i - mu_i) against H v;
  - the square (cross-polytope, p = 2) has a zero eigenvalue modulo rotations (rhombus direction).
Then the eigenvalues modulo rotations: simplex in R^(K-1) and in R^K, cross-polytope in R^p.

Usage: python hessian_check.py   (numpy, scipy; a few minutes on 16 cores)
Writes results/numerics/k16_family/hessian.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "certified"))
from envmeta import environment  # noqa: E402

import facet_hessian as fh  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/numerics/k16_family/hessian.json"


def case(name, C, m, fac, s, R, P=None):
    H = fh.assemble(C, m, fac)
    u = (C / s).ravel()
    ev, rank = fh.reduced_eigs(H, R, P)
    K = len(C)
    return H, dict(name=name, K=K, radius=s, symmetry_defect=float(np.abs(H - H.T).max()),
                   scaling_uHu=float(u @ H @ u), rotation_residual=float(np.abs(H @ R).max()) if R.size else 0.0,
                   rotation_dim=rank, n_eigenvalues=len(ev), min_eigenvalue=float(ev.min()),
                   min_eigenvalue_over_2m=float(ev.min() * K / 2), max_eigenvalue=float(ev.max()),
                   distinct_eigenvalues=sorted(set(np.round(ev, 9).tolist())))


def mc_check(C, H, rng, plane, chunks=40, n=1 << 22, h=0.02):
    """Central differences of the Monte Carlo gradient (common samples) against H v."""
    K, d = C.shape
    v = rng.standard_normal(C.shape)
    if plane:
        v -= v.mean(1, keepdims=True)
    v /= np.linalg.norm(v)

    def grad(Cc, X):
        a = (-2 * X @ Cc.T + (Cc ** 2).sum(1)).argmin(1)
        mass = np.bincount(a, minlength=K) / len(X)
        mu = np.zeros((K, d))
        np.add.at(mu, a, X)
        return (2 * (mass[:, None] * Cc - mu / len(X))).ravel()

    acc = np.zeros(K * d)
    for _ in range(chunks):
        X = rng.standard_normal((n, d))
        if plane:   # projection onto (1,...,1)^perp: standard Gaussian there
            X -= X.mean(1, keepdims=True)
        acc += grad(C + h * v, X) - grad(C - h * v, X)
    fd = acc / chunks / (2 * h)
    Hv = H @ v.ravel()
    return dict(max_abs_difference=float(np.abs(fd - Hv).max()), max_abs_Hv=float(np.abs(Hv).max()),
                vHv=float(v.ravel() @ Hv), v_fd=float(v.ravel() @ fd), samples=chunks * n, step=h)


def main():
    t0 = time.time()
    res = dict(simplex=[], cross=[], mc_checks={}, off_critical_scaling={})
    rng = np.random.default_rng(3)
    for K in range(3, 17):
        C, m, fac, s = fh.simplex(K)
        B = fh.hyperplane_basis(K)
        H, r_in = case(f"simplex K={K} in R^{K - 1}", C, m, fac, s, fh.rotation_modes(C, B), fh.block_mask(K, B))
        _, r_full = case(f"simplex K={K} in R^{K}", C, m, fac, s, fh.rotation_modes(C))
        res["simplex"] += [r_in, r_full]
        print(r_in["name"], r_in["min_eigenvalue"], "|", r_full["name"], r_full["min_eigenvalue"], flush=True)
        if K == 3:
            res["mc_checks"]["triangle"] = mc_check(C, H, rng, plane=True)
        if K == 5:
            res["mc_checks"]["simplex K=5 in R^5"] = mc_check(C, H, rng, plane=False)
    for p in range(2, 9):
        C, m, fac, s = fh.cross(p)
        H, r = case(f"cross-polytope p={p}", C, m, fac, s, fh.rotation_modes(C))
        res["cross"].append(r)
        print(r["name"], r["min_eigenvalue"], flush=True)
        if p == 3:
            res["mc_checks"]["cross-polytope p=3"] = mc_check(C, H, rng, plane=False)
    C, m, fac, s = fh.cross(3, 1.3)
    u = (C / s).ravel()
    res["off_critical_scaling"] = dict(case="cross-polytope p=3, s=1.3", uHu=float(u @ fh.assemble(C, m, fac) @ u))
    print(json.dumps(res["mc_checks"], indent=1), flush=True)
    res["exact_value_of_scaling_uHu"] = 2.0
    res["seconds"] = round(time.time() - t0, 1)
    res["environment"] = environment()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
