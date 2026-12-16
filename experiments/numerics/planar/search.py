"""Multistart search for sixteen-point quantizers of N(0, I_2).

Starts: Gaussian points, k-means++ seeds on a Gaussian sample, and perturbed ring
structures. Each start is minimized by L-BFGS on the exact distortion and gradient
(experiments/numerics/planar/exact.py). Distinct minima are identified by distortion.

Writes results/numerics/planar_search.json.
Usage: python -m experiments.numerics.planar.search [--starts 1000] [--workers 20]
"""

import argparse
import os
import time
from collections import Counter
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize

from experiments.numerics.planar.exact import Evaluator
from experiments.numerics.planar.family import symmetry_group
from experiments.common import write

K = 16
SEED = 20261112
RINGS = [(1, 5, 10), (1, 6, 9), (5, 11), (1, 7, 8), (4, 12), (1, 4, 11), (1, 3, 12),
         (1, 3, 3, 3, 6), (1, 6, 3, 6), (3, 13), (6, 10), (1, 4, 4, 7), (1, 5, 5, 5), (2, 7, 7)]
EV = Evaluator()


def start(kind, rng):
    if kind == "gauss":
        return 1.2 * rng.standard_normal((K, 2))
    if kind == "kpp":
        X = rng.standard_normal((20000, 2))
        C = [X[rng.integers(len(X))]]
        for _ in range(K - 1):
            d = ((X[:, None] - np.array(C)[None]) ** 2).sum(-1).min(1)
            C.append(X[rng.choice(len(X), p=d / d.sum())])
        return np.array(C)
    pts, r = [], 0.0
    for n in RINGS[int(kind[4:])]:
        if n == 1 and r == 0.0:
            pts.append([0.0, 0.0]); r = 0.6
            continue
        r += 0.8 + 0.3 * rng.random()
        ph = 2 * np.pi * rng.random()
        pts += [[r * np.cos(ph + 2 * np.pi * k / n), r * np.sin(ph + 2 * np.pi * k / n)]
                for k in range(n)]
    return np.array(pts) + 0.05 * rng.standard_normal((K, 2))


def run(job):
    kind, ss = job
    rng = np.random.default_rng(ss)
    z = start(kind, rng).ravel()
    r = minimize(lambda v: tuple(t.ravel() if i else t for i, t in enumerate(EV(v.reshape(K, 2)))),
                 z, jac=True, method="L-BFGS-B",
                 options={"maxiter": 5000, "gtol": 1e-11, "ftol": 1e-16, "maxcor": 30})
    C = r.x.reshape(K, 2)
    D, G = EV(C)
    return dict(kind=kind, D=float(D), max_abs_gradient=float(abs(G).max()), iterations=int(r.nit),
                codebook=C.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    kinds = ["gauss"] * a.starts + ["kpp"] * a.starts
    kinds += [f"ring{i}" for i in range(len(RINGS)) for _ in range(a.starts // 10)]
    seeds = np.random.SeedSequence(SEED).spawn(len(kinds))
    t = time.time()
    with Pool(a.workers) as pool:
        out = pool.map(run, list(zip(kinds, seeds)), chunksize=4)
    conv = [o for o in out if o["max_abs_gradient"] < 1e-7]
    counts = Counter(round(o["D"], 10) for o in conv)
    minima = []
    for D, n in sorted(counts.items())[:8]:
        rep = min((o for o in conv if round(o["D"], 10) == D), key=lambda o: o["max_abs_gradient"])
        rots, refl = symmetry_group(rep["codebook"])
        minima.append(dict(D=D, runs=n, rotations=rots, reflection_axes=refl,
                           codebook=rep["codebook"]))
    for o in out:
        o.pop("codebook")
    write("numerics/planar_search.json", {
        "experiment": "planar_search", "seed_root": SEED, "starts": len(out),
        "converged": len(conv), "seconds": time.time() - t, "minima": minima, "runs": out})
    for m in minima:
        print(m["D"], m["runs"], m["rotations"], m["reflection_axes"])


if __name__ == "__main__":
    main()
