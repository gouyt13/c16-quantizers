"""Dimension-specific C16 codes on the exact block marginal, paired with codebooks_holdout.csv.

The C16 codes use one set of Gaussian parameters for every dimension, whereas the Lloyd and
scalar baselines of codebooks.py are fitted to the exact marginal at D. For a like-for-like
comparison this script evaluates C16-4D and C16-2D with the parameters that minimize the
distortion at D (results/numerics/radii_finite_dim.json and results/numerics/planar_optimum.json) on the same
holdout replicates as codebooks.py: the seed streams of codebooks.py are replayed, so every
replicate draws the same points, and paired differences are formed with the per-replicate
values stored in results/population/codebooks_holdout.csv. The planar code is rotated (not rescaled) toward
C16-2D before evaluation, which leaves its distortion unchanged and reduces paired variance.

Writes results/population/codebooks_dimension_specific.csv (same columns as
codebooks_holdout.csv) and its .meta.json.
Usage: python experiments/population/codebooks_dimension_specific.py [--workers 24]
"""

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from c16.align import align
from c16.codebooks import c16, c16_2d
from experiments.population.codebooks import HOLDOUT_COLUMNS, LLOYD, holdout, padded_dim
from experiments.common import RESULTS, write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    cb = json.load(open(RESULTS / "population" / "codebooks.json"))
    p = cb["protocol"]
    D = p["dim"]
    sources = {"gaussian": None, f"sphere_D{D}": D}
    name = f"sphere_D{D}"
    row4 = next(r for r in json.load(open(RESULTS / "numerics" / "radii_finite_dim.json"))["dims"] if r["D"] == D)
    rho, gamma = row4["evaluations"]["D_specific"]["rho"], row4["evaluations"]["D_specific"]["gamma"]
    fam2 = next(r for r in json.load(open(RESULTS / "numerics" / "planar_optimum.json"))["families"]
                if r["family"] == "T3S1" and r["D"] == D)
    C2 = c16_2d(fam2["params"])
    al = align(C2, c16_2d(), starts=256, seed=1)
    books = {(1, 4): ("c16_dspec", c16(rho, gamma), "c16"),
             (2, 2): ("c16_2d_dspec", C2 @ np.array(al["Q"]).T, "c16_2d")}

    # Replay the holdout seed streams of codebooks.py: groups are the sorted (bits, p) keys.
    groups = sorted({(1, 1)} | {(b, q) for b, q, _ in LLOYD})

    def stream(group):
        # SeedSequence.spawn advances a counter, so every use rebuilds the tree from the root
        _, hold_ss = np.random.SeedSequence(p["seed_root"]).spawn(2)
        hss = dict(zip(sources, hold_ss.spawn(len(sources))))[name]
        return dict(zip(groups, hss.spawn(len(groups))))[group]
    with open(RESULTS / "population" / "codebooks_holdout.csv") as f:
        stored = {(r["codebook"], int(r["replicate"])): float(r["mse"]) for r in csv.DictReader(f)
                  if r["source"] == name}
    params = {"c16_dspec": {"rho": rho, "gamma": gamma},
              "c16_2d_dspec": {"family_params": fam2["params"], "alignment_to_c16_2d": {
                  k: v for k, v in al.items() if k != "perm"}}}
    rows = []
    with Pool(a.workers) as pool:
        for (b, q), (key, B, ref) in books.items():
            # the replayed stream must reproduce the stored value of the fixed code exactly
            first = stream((b, q)).spawn(1)[0]
            refbook = c16() if ref == "c16" else c16_2d()
            check = holdout((first, padded_dim(D, q), q, p["holdout_n"], [refbook]))[0]
            if check != stored[ref, 0]:
                sys.exit(f"replayed replicate differs: {check!r} vs {stored[ref, 0]!r}")
            vals = pool.map(holdout, [(s, padded_dim(D, q), q, p["holdout_n"], [B])
                                      for s in stream((b, q)).spawn(p["holdout_reps"])])
            rows += [{"source": name, "bits": b, "p": q, "D": padded_dim(D, q), "codebook": key,
                      "replicate": r, "mse": float(v[0])} for r, v in enumerate(vals)]
            print(key, float(np.mean([v[0] for v in vals])), flush=True)
    write_csv("population/codebooks_dimension_specific", HOLDOUT_COLUMNS, rows, {
        "experiment": "codebooks_dimension_specific",
        "protocol": {"source": name, "holdout": "replicates of codebooks_holdout.csv (same seed streams)",
                     "codebooks_json_revision": cb["environment"]["git_revision"]},
        "params": params,
    })


if __name__ == "__main__":
    main()
