"""Optimum of the D3-symmetric families of sixteen-point planar quantizers.

For the Gaussian source and the exact two-coordinate marginal at several D: the optimum of
each D3 family (T5, T3S1, T1S2) by Nelder-Mead from random starts followed by Newton on
the exact family gradient, and at finite D also Newton continued from the Gaussian
optimum; the spectrum of the full 32 x 32 Hessian at each Gaussian family optimum; for the
best family the symmetry
group, and the loss of using the Gaussian optimum at finite D. The
Pages-Printems grid 16_2_nopti is evaluated when data/pages_printems/16_2_nopti exists.

Writes results/numerics/planar_optimum.json.
Usage: python -m experiments.numerics.planar.optimum [--workers 18]
"""

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize

from experiments.numerics.planar.exact import Evaluator
from experiments.numerics.planar.family import FAMILIES, codebook, newton, symmetry_group
from experiments.common import ROOT, write

SEED = 20261113
DIMS = [None, 16, 64, 128, 200, 256, 768, 1536]
STARTS = 24


def fit(job):
    family, D, ss = job
    rng = np.random.default_rng(ss)
    a, b = FAMILIES[family]
    radii = np.sort(rng.uniform(0.5, 2.4, a + b))
    sign = rng.choice([-1.0, 1.0], a)
    p = list(sign * radii[:a])
    for r in radii[a:]:
        ph = rng.uniform(0.05, 1.0)
        p += [r * np.cos(ph), r * np.sin(ph)]
    ev = Evaluator(D)
    r = minimize(lambda q: ev(codebook(family, q))[0], p, method="Nelder-Mead",
                 options={"xatol": 1e-9, "fatol": 1e-15, "maxiter": 8000, "maxfev": 12000})
    p, val, g, H = newton(ev, family, r.x)
    return dict(family=family, D=D, params=p.tolist(), distortion=float(val),
                max_abs_family_gradient=float(abs(g).max()),
                family_hessian_eigenvalues=np.linalg.eigvalsh(H).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    jobs = [(f, D) for D in DIMS for f in FAMILIES for _ in range(STARTS)]
    seeds = np.random.SeedSequence(SEED).spawn(len(jobs))
    with Pool(a.workers) as pool:
        fits = pool.map(fit, [(f, D, s) for (f, D), s in zip(jobs, seeds)], chunksize=1)
    best = {}
    for r in fits:
        k = (r["family"], r["D"])
        if k not in best or r["distortion"] < best[k]["distortion"]:
            best[k] = r
    g = best[("T3S1", None)]
    for D in DIMS[1:]:
        p, val, gr, H = newton(Evaluator(D), "T3S1", g["params"])
        if val < best[("T3S1", D)]["distortion"]:
            best[("T3S1", D)] = dict(family="T3S1", D=D, params=p.tolist(), distortion=float(val),
                                     max_abs_family_gradient=float(abs(gr).max()),
                                     family_hessian_eigenvalues=np.linalg.eigvalsh(H).tolist(),
                                     start="gaussian optimum")
    ev = Evaluator()
    for f in FAMILIES:
        # negative eigenvalues of the 32 x 32 Hessian make a family optimum a saddle point
        r = best[(f, None)]
        r["full_hessian_eigenvalues"] = np.linalg.eigvalsh(ev.hessian(codebook(f, r["params"]))).tolist()
    out = {"experiment": "planar_optimum", "seed_root": SEED, "starts_per_family": STARTS,
           "families": [best[k] for k in sorted(best, key=lambda k: (k[1] or 0, k[0]))]}
    C = codebook("T3S1", g["params"])
    w = np.linalg.eigvalsh(ev.hessian(C))
    rots, refl = symmetry_group(C)
    out["gaussian_optimum"] = dict(family="T3S1", params=g["params"], distortion=g["distortion"],
                                   codebook=C.tolist(), radii=sorted(np.hypot(*C.T).tolist()),
                                   full_hessian_eigenvalues=w.tolist(), rotations=rots,
                                   reflection_axes=refl)
    out["finite_d_loss_of_gaussian_optimum"] = {
        str(D): Evaluator(D)(C)[0] - best[("T3S1", D)]["distortion"] for D in DIMS if D}
    grid = ROOT / "data" / "pages_printems" / "16_2_nopti"
    if grid.exists():
        G = np.loadtxt(grid)[:-1, 1:3]
        out["pages_printems_16_2"] = dict(distortion=float(ev(G)[0]),
                                          max_abs_gradient=float(abs(ev(G)[1]).max()))
    write("numerics/planar_optimum.json", out)
    for r in out["families"]:
        print(r["family"], r["D"], round(r["distortion"], 12))


if __name__ == "__main__":
    main()
