"""Deliverable 3 (part 1): C16 family optimum and unconstrained Hessian for the exact finite-D
block marginal f_{4,D} (law of sqrt(D) times four coordinates of a uniform unit vector in R^D).

For each D: Newton on the two family stationarity equations with the exact gradient and
Hessian (exact.py with SphereLaw(D)), then the 64 x 64 Hessian at the family optimum for two
quadrature rules, eigenvalues on the complement of the rotation tangent space, and the exact
identities (translation / scaling via cell integrals of rho', rotation).

Writes results/numerics/numerics_finite_d_family_D<D>.json (one file per D; one process per D).
"""

import argparse
import time

import numpy as np

from experiments.numerics.common import GAMMA_START, RHO_START, Log, family_basis, write
from experiments.numerics.exact import (Geometry, SphereLaw, derivative_law, evaluate, identity_residuals,
                                   rotation_basis)

RULES = {"coarse": dict(eta=1.0, ntri=6, nt=16), "medium": dict(eta=0.7, ntri=8, nt=20)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 64, 200, 768])
    a = ap.parse_args()
    log = Log("finite_d_%s.log" % "_".join(map(str, a.dims)))
    A, B = family_basis()
    J = np.stack([A.ravel(), B.ravel()], 1)
    out = {}
    th0 = np.array([RHO_START, GAMMA_START])
    for D in sorted(a.dims, reverse=True):
        law = SphereLaw(D)
        th = th0.copy()
        hist = []
        for it in range(12):
            C = th[0] * A + th[1] * B
            r = evaluate(C, hessian=True, law=law, **RULES["medium"])
            gth = J.T @ r["grad"].ravel()
            Hth = J.T @ r["H"] @ J
            step = -np.linalg.solve(Hth, gth)
            if np.abs(step).max() > 0.1:
                step *= 0.1 / np.abs(step).max()
            hist.append({"rho": th[0], "gamma": th[1], "D": r["D"], "family_gradient": gth.tolist(),
                         "family_hessian_eigs": np.linalg.eigvalsh(Hth).tolist(), "step": step.tolist()})
            log("D=%d newton %d" % (D, it), hist[-1])
            th = th + step
            if np.abs(step).max() < 1e-13:
                break
        th0 = th.copy()  # warm start for the next (smaller) D
        C = th[0] * A + th[1] * B
        geo = Geometry(C)
        Q = rotation_basis(C)
        Z = np.linalg.svd(np.eye(64) - Q @ Q.T)[0][:, :58]
        res = {"rho": th[0], "gamma": th[1], "newton": hist, "rules": {}}
        for name, st in RULES.items():
            t0 = time.time()
            r = evaluate(C, hessian=True, law=law, geometry=geo, **st)
            rd = evaluate(C, hessian=False, law=derivative_law(law), geometry=geo, **st)
            w = np.linalg.eigvalsh(Z.T @ r["H"] @ Z)
            res["rules"][name] = {
                "settings": st, "D": r["D"], "max_abs_gradient": float(np.abs(r["grad"]).max()),
                "max_centroid_residual": float(np.abs(r["M"] / r["P"][:, None] - C).max()),
                "sum_P_minus_1": float(r["P"].sum() - 1.0),
                "sum_SS_minus_I": float(np.abs(r["SS"].sum(0) - np.eye(4)).max()),
                "identities": identity_residuals(C, r, rd),
                "rotation_block_norm": float(np.abs(r["H"] @ Q).max()),
                "eigenvalues_58": w.tolist(), "cell_mass": r["P"].tolist(),
                "n_facets": r["n_facets"], "seconds": time.time() - t0}
            log("D=%d %s D %.12f grad %.1e ident %s lambda [%.8f, %.8f]" % (
                D, name, r["D"], res["rules"][name]["max_abs_gradient"], res["rules"][name]["identities"], w[0], w[-1]))
        e1 = np.array(res["rules"]["coarse"]["eigenvalues_58"])
        e2 = np.array(res["rules"]["medium"]["eigenvalues_58"])
        res["eigenvalue_rule_difference"] = float(np.abs(e1 - e2).max())
        out["D%d" % D] = res
    write("numerics/numerics_finite_d_family_%s.json" % "_".join("D%d" % d for d in a.dims), {
        "experiment": "numerics_finite_d_family",
        "source": "exact f_{4,D}: rho(r^2) = c_D (1 - r^2/D)^((D-6)/2), c_D = (D-2)(D-4)/(4 pi^2 D^2)",
        "method": "exact.py with SphereLaw(D); Newton on (rho, gamma); Hessian on complement of rotations",
        "results": out})
    log("done")


if __name__ == "__main__":
    main()
