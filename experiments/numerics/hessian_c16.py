"""Deliverable 1: gradient, Hessian and local optimality of C16(rho*, gamma*) in the
unconstrained 64-parameter problem F(C) = (1/4) E min_i ||X - c_i||^2, X ~ N(0, I_4).

Stages
  1. Refine (rho*, gamma*) by Newton on the two family stationarity equations, using the
     exact (deterministic quadrature) gradient and Hessian of experiments/numerics/exact.py.
  2. Exact gradient (centroid condition) and Hessian at the refined point for three
     quadrature settings; exact identities (translation, scaling, rotation); eigenvalues on
     the complement of the 6-dim rotation tangent space; symmetry-group commutation;
     linearized Lloyd contraction rate.
  3. Independent Monte Carlo checks (C++ ray estimator, analytic chi_4 radial integrals,
     random directions): centroid residuals with CIs, and common-random-number central
     differences of the ray gradient along one eigenvector per eigenvalue cluster, the six
     rotation generators and random directions.

Writes results/numerics/numerics_hessian_c16.json.
"""

import argparse
import time

import numpy as np

from experiments.numerics.common import (GAMMA_START, GAMMA_V1, RHO_START, RHO_V1, D_START,
                                    Log, ci95, family_basis, symmetry_group, write)
from experiments.numerics.exact import Geometry, evaluate, identity_residuals, rotation_basis
from experiments.numerics import kern

SETTINGS = {"coarse": dict(eta=1.0, ntri=6, nt=16), "medium": dict(eta=0.7, ntri=8, nt=20),
            "fine": dict(eta=0.5, ntri=10, nt=24)}


def clusters(w, rel=1e-7, abs_=1e-10):
    out = []
    for x in w:
        if out and abs(x - out[-1][-1]) <= max(abs_, rel * abs(x)):
            out[-1].append(x)
        else:
            out.append([x])
    return out


def representation(G, K=16):
    mats = []
    for R, perm in G:
        M = np.zeros((4 * K, 4 * K))
        for i in range(K):
            M[4 * perm[i]:4 * perm[i] + 4, 4 * i:4 * i + 4] = R
        mats.append(M)
    return mats


def ray_grad(C, seed, nchunks, chunk):
    r = kern.ray_eval(C, seed, nchunks, chunk)
    g = 0.5 * (r["P"][:, :, None] * C[None] - r["M"])  # per chunk (nchunks, K, 4)
    return r, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd-chunks", type=int, default=1 << 14)
    ap.add_argument("--fd-chunk", type=int, default=1 << 16)
    ap.add_argument("--fd-steps", type=float, nargs="+", default=[1e-3, 2e-3])
    ap.add_argument("--fd-random", type=int, default=4)
    ap.add_argument("--skip-fd", action="store_true")
    a = ap.parse_args()
    log = Log("hessian_c16.log")
    A, B = family_basis()
    J = np.stack([A.ravel(), B.ravel()], 1)

    # Stage 1: refine the family stationary point with the exact gradient (medium rule).
    th = np.array([RHO_START, GAMMA_START])
    newton = []
    for it in range(4):
        C = th[0] * A + th[1] * B
        r = evaluate(C, hessian=True, **SETTINGS["medium"])
        gth = J.T @ r["grad"].ravel()
        Hth = J.T @ r["H"] @ J
        step = -np.linalg.solve(Hth, gth)
        newton.append({"rho": th[0], "gamma": th[1], "D": r["D"], "family_gradient": gth.tolist(),
                       "max_abs_codeword_gradient": float(np.abs(r["grad"]).max()),
                       "step": step.tolist()})
        log("newton", it, newton[-1])
        th = th + step
        if np.abs(step).max() < 1e-14:
            break
    rho, gam = th
    C = rho * A + gam * B
    log("refined rho*, gamma* =", repr(rho), repr(gam))

    # Stage 2: exact gradient and Hessian at the refined point.
    geo = Geometry(C)
    Q = rotation_basis(C)
    Pc = np.eye(64) - Q @ Q.T
    G = symmetry_group()
    reps = representation(G)
    exact = {}
    Hs = {}
    for name, st in SETTINGS.items():
        t0 = time.time()
        r = evaluate(C, hessian=True, geometry=geo, **st)
        H = r["H"]
        Hs[name] = H
        w_all = np.linalg.eigvalsh(0.5 * (H + H.T))
        # eigenvalues on the complement of the rotation tangent space
        Z = np.linalg.svd(Pc)[0][:, :58]  # orthonormal basis of the complement
        w58, V58 = np.linalg.eigh(Z.T @ H @ Z)
        cent = r["M"] / r["P"][:, None] - C
        # linearized Lloyd map I - 2 P^-1 H: spectrum of the similar matrix 2 P^-1/2 H P^-1/2
        mu = np.linalg.eigvalsh(2.0 * np.diag(np.repeat(r["P"], 4) ** -0.5) @ H @ np.diag(np.repeat(r["P"], 4) ** -0.5))
        mu_nz = np.sort(mu)[6:]
        exact[name] = {
            "settings": st, "seconds": time.time() - t0, "D": r["D"],
            "sum_P_minus_1": float(r["P"].sum() - 1.0),
            "sum_SS_minus_I": float(np.abs(r["SS"].sum(0) - np.eye(4)).max()),
            "sum_M": float(np.abs(r["M"].sum(0)).max()),
            "cell_mass": r["P"].tolist(),
            "max_abs_gradient": float(np.abs(r["grad"]).max()),
            "max_centroid_residual": float(np.abs(cent).max()),
            "identities": identity_residuals(C, r),
            "asymmetry": float(np.abs(H - H.T).max()),
            "rotation_block_norm": float(np.abs(H @ Q).max()),
            "all_eigenvalues": w_all.tolist(),
            "eigenvalues_58": w58.tolist(),
            "symmetry_commutator": float(max(np.abs(R @ H @ R.T - H).max() for R in reps)),
            "lloyd_linearization_rates": (1.0 - mu_nz).tolist(),
            "n_facets": r["n_facets"], "neighbors": r["neighbors"],
            "min_facet_chebyshev_radius": float(min(r["cheb_radii"])),
        }
        log(name, "D", r["D"], "grad", exact[name]["max_abs_gradient"], "ident", exact[name]["identities"],
            "lambda_min", w58[0], "lambda_max", w58[-1], "t", exact[name]["seconds"])
        if name == "fine":
            V_fine, w_fine = V58, w58
            Z_fine = Z
            H_fine = H
    dH = {"coarse_vs_fine": float(np.linalg.norm(Hs["coarse"] - Hs["fine"], 2)),
          "medium_vs_fine": float(np.linalg.norm(Hs["medium"] - Hs["fine"], 2))}
    dw = {"coarse_vs_fine": float(np.abs(np.array(exact["coarse"]["eigenvalues_58"]) - w_fine).max()),
          "medium_vs_fine": float(np.abs(np.array(exact["medium"]["eigenvalues_58"]) - w_fine).max())}
    cl = clusters(list(w_fine))
    log("eigenvalue clusters", [(round(c[0], 10), len(c)) for c in cl])

    # Sensitivity of the spectrum to the radii: formal rounded parameters (medium rule).
    Cf = RHO_V1 * A + GAMMA_V1 * B
    rf = evaluate(Cf, hessian=True, **SETTINGS["medium"])
    Zf = np.linalg.svd(np.eye(64) - rotation_basis(Cf) @ rotation_basis(Cf).T)[0][:, :58]
    wf = np.linalg.eigvalsh(Zf.T @ rf["H"] @ Zf)
    formal = {"rho": RHO_V1, "gamma": GAMMA_V1, "D": rf["D"],
              "max_abs_gradient": float(np.abs(rf["grad"]).max()),
              "eigenvalues_58": wf.tolist(),
              "max_eigenvalue_shift_vs_refined": float(np.abs(wf - np.array(exact["medium"]["eigenvalues_58"])).max())}
    log("formal", formal["D"], formal["max_abs_gradient"], formal["max_eigenvalue_shift_vs_refined"])

    out = {
        "experiment": "numerics_hessian_c16",
        "objective": "F(C) = (1/4) E min_i ||X - c_i||^2, X ~ N(0, I_4); C in R^{16x4}",
        "method": {
            "geometry": "Voronoi diagram clipped to |x_l| <= 9; facets and box faces as 3D polytopes "
                        "(scipy linprog Chebyshev centre + qhull)",
            "integration": "signed cone decompositions with analytic radial integrals (incomplete gamma) "
                           "and adaptive collapsed Gauss-Legendre rules on boundary triangles",
            "hessian": "H_ii = P_i I/2 - sum_j (1/2L_ij) int_Fij (x-c_i)(x-c_i)^T phi; "
                       "H_ij = (1/2L_ij) int_Fij (x-c_i)(x-c_j)^T phi",
            "settings": SETTINGS,
        },
        "refinement": {"start": [RHO_START, GAMMA_START], "start_D": D_START, "newton": newton,
                       "rho_star": rho, "gamma_star": gam},
        "exact": exact,
        "quadrature_error": {"hessian_spectral_norm_differences": dH, "eigenvalue_differences": dw},
        "eigenvalue_clusters_fine": [{"value": float(np.mean(c)), "multiplicity": len(c),
                                      "spread": float(max(c) - min(c))} for c in cl],
        "formal_parameters": formal,
    }

    # Stage 3: Monte Carlo checks with the C++ ray estimator.
    if not a.skip_fd:
        nchunks, chunk = a.fd_chunks, a.fd_chunk
        ndir = nchunks * chunk
        seed = 20261106
        t0 = time.time()
        r0, g0 = ray_grad(C, seed, nchunks, chunk)
        dvals = r0["d"]
        cent = (r0["M"].mean(0) / r0["P"].mean(0)[:, None]) - C
        grad_ci = [[ci95(g0[:, i, l]) for l in range(4)] for i in range(16)]
        zmax = max(abs(grad_ci[i][l]["mean"]) / grad_ci[i][l]["se"] for i in range(16) for l in range(4))
        mc = {"directions": ndir, "seed": seed, "D": ci95(dvals),
              "D_minus_exact": float(dvals.mean() - exact["fine"]["D"]),
              "max_abs_centroid_residual": float(np.abs(cent).max()),
              "gradient_max_abs_mean": float(max(abs(grad_ci[i][l]["mean"]) for i in range(16) for l in range(4))),
              "gradient_max_abs_z": float(zmax),
              "gradient_typical_se": float(np.median([grad_ci[i][l]["se"] for i in range(16) for l in range(4)])),
              "seconds": time.time() - t0}
        log("ray MC at C16*", mc)
        rng = np.random.default_rng(7)
        dirs = []
        for k, c in enumerate(cl):
            idx = int(np.searchsorted(w_fine, c[0] - 1e-15))
            dirs.append(("eig%02d" % k, Z_fine @ V_fine[:, idx], float(w_fine[idx])))
        Qr = rotation_basis(C)
        for k in range(6):
            dirs.append(("rot%d" % k, Qr[:, k], 0.0))
        for k in range(a.fd_random):
            v = rng.standard_normal(64)
            v /= np.linalg.norm(v)
            dirs.append(("rand%d" % k, v, float(v @ H_fine @ v)))
        fd = []
        for name, v, lam in dirs:
            for h in a.fd_steps:
                if not name.startswith("eig") and h != a.fd_steps[0]:
                    continue
                if name.startswith("eig") and h != a.fd_steps[0] and name not in ("eig00", "eig01"):
                    continue
                t1 = time.time()
                _, gp = ray_grad(C + h * v.reshape(16, 4), seed, nchunks, chunk)
                _, gm = ray_grad(C - h * v.reshape(16, 4), seed, nchunks, chunk)
                hv = (gp - gm).reshape(nchunks, 64) / (2.0 * h)   # per-chunk H v estimates
                rq = hv @ v
                hv_mean = hv.mean(0)
                exact_hv = H_fine @ v
                row = {"direction": name, "h": h, "exact_rayleigh": lam,
                       "fd_rayleigh": ci95(rq),
                       "max_abs_Hv_difference": float(np.abs(hv_mean - exact_hv).max()),
                       "typical_Hv_se": float(np.median(hv.std(0, ddof=1) / np.sqrt(nchunks))),
                       "seconds": time.time() - t1}
                fd.append(row)
                log("fd", name, h, lam, row["fd_rayleigh"]["mean"], row["fd_rayleigh"]["ci95"],
                    row["max_abs_Hv_difference"], row["typical_Hv_se"])
        out["monte_carlo"] = {"ray_at_c16": mc, "finite_differences": fd,
                              "protocol": "common random directions for +h and -h; chunk = %d directions "
                                          "is the CI unit" % chunk}
    write("numerics/numerics_hessian_c16.json", out)
    log("done")


if __name__ == "__main__":
    main()
