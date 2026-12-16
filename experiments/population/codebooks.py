"""Codebooks at one and two bits per dimension and their population distortion.

Settings (block size p, K codewords, b = log2(K) / p bits per dimension):
  b = 1: p = 1, K = 2: symmetric two-level centroid +-E|X| (TurboQuant_MSE at b = 1).
         p = 2, K = 4: Lloyd (BlockQuant-style).
         p = 4, K = 16: Lloyd, C16-4D and the official RSLM1 table.
  b = 2: p = 1, K = 4: Lloyd (scalar Lloyd-Max, TurboQuant_MSE at b = 2).
         p = 2, K = 16: Lloyd (BlockQuant-style), C16-2D and the official RSLM2 table.
Lloyd codebooks: for each (source, setting) one training sample shared by all Forgy starts;
the start with the lowest training MSE is kept.

Sources: Gaussian limit N(0, I_p), and the exact scaled marginal of a uniform unit vector in
R^{D_p}, D_p = ceil(d / p) * p for the target dimension d (--dim; 200 for GloVe).

Every codebook is evaluated on fresh i.i.d. holdout replicates (raw centroids); codebooks
of the same (b, p) share the replicates, and Lloyd and RSLM tables are rotated (not
rescaled) toward the C16 code of that setting to reduce the variance of paired differences.

Writes results/population/codebooks.json (codebooks, Lloyd runs, alignments) and
results/population/codebooks_holdout.csv (one row per codebook and holdout replicate).
"""

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from c16.align import align
from c16.codebooks import RSLM1, RSLM2, c16, c16_2d
from c16.lloyd import assign, lloyd
from c16.sources import mean_abs_coordinate, sample
from experiments.common import write, write_csv

# (bits, p, K) of the Lloyd baselines; the b = 1, p = 1 codebook is closed form.
LLOYD = ((1, 2, 4), (1, 4, 16), (2, 1, 4), (2, 2, 16))
HOLDOUT_COLUMNS = ["source", "bits", "p", "D", "codebook", "replicate", "mse"]
STRUCTURED = {(1, 4): ("c16", c16, "rslm1", RSLM1), (2, 2): ("c16_2d", c16_2d, "rslm2", RSLM2)}


def padded_dim(d, p):
    return None if d is None else -(-d // p) * p


def lloyd_name(b, p):
    if p == 1:
        return f"lloyd_max_b{b}"
    return f"lloyd_p{p}" if b == 1 else f"lloyd_p{p}_b{b}"


def fit(args):
    data_seed, init_seed, D, p, K, n_train, tol, max_iter = args
    X = sample(np.random.default_rng(data_seed), n_train, D, p)
    rng = np.random.default_rng(init_seed)
    C0 = X[rng.choice(n_train, K, replace=False)]
    C, f, it, capped, reseeds = lloyd(X, C0, rng, tol, max_iter)
    return {"codebook": C.tolist(), "train_mse": f, "iterations": it, "capped": capped,
            "reseeds": reseeds}


def holdout(args):
    seed, D, p, n, books = args
    rng = np.random.default_rng(seed)
    tot = np.zeros(len(books))
    for s in range(0, n, 1 << 20):
        X = sample(rng, min(1 << 20, n - s), D, p)
        for b, C in enumerate(books):
            tot[b] += assign(X, C)[1].sum()
    return tot / (p * n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=1 << 22)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--holdout-reps", type=int, default=16)
    ap.add_argument("--holdout-n", type=int, default=1 << 24)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--dim", type=int, default=200)
    a = ap.parse_args()
    SOURCES = {"gaussian": None, f"sphere_D{a.dim}": a.dim}

    root = np.random.SeedSequence(20261108)
    fit_ss, hold_ss = root.spawn(2)
    jobs, keys = [], []
    for (name, D), sss in zip(SOURCES.items(), fit_ss.spawn(len(SOURCES))):
        for (b, p, K), ps in zip(LLOYD, sss.spawn(len(LLOYD))):
            data_ss, init_ss = ps.spawn(2)
            for st in init_ss.spawn(a.starts):
                jobs.append((data_ss, st, padded_dim(D, p), p, K, a.n_train, a.tol, a.max_iter))
                keys.append((name, b, p))
    with Pool(a.workers) as pool:
        fits = pool.map(fit, jobs)

        out, rows = {}, []
        for (name, D), hss in zip(SOURCES.items(), hold_ss.spawn(len(SOURCES))):
            out[name] = {}
            c1 = mean_abs_coordinate(D)
            groups = {(1, 1): {"lloyd_max_b1": np.array([[c1], [-c1]])}}
            original = dict(groups[(1, 1)])
            for b, p, K in LLOYD:
                runs = [f for f, k in zip(fits, keys) if k == (name, b, p)]
                best = min(runs, key=lambda r: r["train_mse"])
                n = lloyd_name(b, p)
                groups.setdefault((b, p), {})[n] = np.array(best["codebook"])
                original[n] = groups[(b, p)][n]
                out[name][f"{n}_fit"] = {
                    "runs": [{k: v for k, v in r.items() if k != "codebook"} for r in runs],
                    "selected_start": runs.index(best)}
            for (b, p), (cn, cf, rn, R) in STRUCTURED.items():
                C = cf()
                ln = lloyd_name(b, p)
                original[cn], original[rn] = C, R
                for n, B in ((ln, groups[(b, p)][ln]), (rn, R)):
                    al = align(B, C, starts=256, seed=1)
                    out[name][f"{n}_alignment_to_{cn}"] = {k: v for k, v in al.items() if k != "perm"}
                    groups[(b, p)][n] = B @ np.array(al["Q"]).T
                groups[(b, p)][cn] = C
            for ((b, p), bk), ss in zip(sorted(groups.items()), hss.spawn(len(groups))):
                names = list(bk)
                vals = np.array(pool.map(holdout, [(s, padded_dim(D, p), p, a.holdout_n, [bk[n] for n in names])
                                                   for s in ss.spawn(a.holdout_reps)]))
                for i, n in enumerate(names):
                    out[name][n] = {"bits": b, "p": p, "D": padded_dim(D, p), "codebook": original[n].tolist()}
                    rows += [{"source": name, "bits": b, "p": p, "D": padded_dim(D, p), "codebook": n,
                              "replicate": r, "mse": float(v)} for r, v in enumerate(vals[:, i])]
                print(name, b, p, {n: round(float(vals[:, i].mean()), 6) for i, n in enumerate(names)}, flush=True)

    protocol = {**vars(a), "seed_root": 20261108, "init": "Forgy",
                "selection": "lowest training MSE among starts on a shared training sample",
                "stop": "relative decrease <= tol or max_iter",
                "metric": "raw-centroid MSE per dimension on fresh holdout replicates",
                "pairing": "all codebooks of one (source, bits, p, replicate) quantize the same points"}
    write("population/codebooks.json", {"experiment": "codebooks", "protocol": protocol, "results": out})
    write_csv("population/codebooks_holdout", HOLDOUT_COLUMNS, rows,
              {"experiment": "codebooks_holdout", "protocol": protocol, "codebooks": "codebooks.json"})


if __name__ == "__main__":
    main()
