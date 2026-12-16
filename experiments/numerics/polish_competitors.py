"""Exact polishing of the best non-C16 competitors of the reduced finite-D searches.

For each results/numerics/numerics_search_D<D>.json: among clusters whose representative is far from
C16_D (alignment RMS > 0.3), take the best one by evaluation-sample MSE and the best one at
least 5e-4 higher (a different family); polish both by Newton on the exact f_{4,D} objective
(coarse rule) and report D, gradient, smallest Hessian eigenvalue on the complement of the
rotation orbit, and the difference to F(C16_D) from numerics_finite_d_family_D<D>.json.

Writes results/numerics/numerics_competitors_finite_d.json.
"""

import argparse
import json
import time
from functools import partial
from multiprocessing import Pool

import numpy as np

from experiments.numerics.common import ROOT, write
from experiments.numerics.exact import SphereLaw, evaluate, rotation_basis
from experiments.numerics.optim import match, newton_exact
from c16.codebooks import c16


def polish(job):
    D, cid, C, rho, gam = job
    t0 = time.time()
    try:
        Cp, hist, r = newton_exact(np.array(C), partial(evaluate, law=SphereLaw(D)),
                                   settings={"eta": 1.0, "ntri": 6, "nt": 16}, gtol=3e-10, max_iter=8)
        Q = rotation_basis(Cp)
        Z = np.linalg.svd(np.eye(64) - Q @ Q.T)[0][:, :58]
        w = np.linalg.eigvalsh(Z.T @ r["H"] @ Z)
        return {"D": D, "cluster": cid, "ok": True, "F": float(r["D"]),
                "max_abs_grad": float(np.abs(r["grad"]).max()), "min_eig58": float(w[0]),
                "norms": np.sort(np.linalg.norm(Cp, axis=1)).tolist(),
                "rms_to_c16_D": match(Cp, c16(rho, gam))[0], "newton": hist, "C": Cp.tolist(),
                "seconds": time.time() - t0}
    except Exception as e:
        return {"D": D, "cluster": cid, "ok": False, "error": repr(e), "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 64, 200, 768])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs, ref = [], {}
    for D in a.dims:
        s = json.load(open(ROOT / "results" / "numerics" / ("numerics_search_D%d.json" % D)))
        fam = json.load(open(ROOT / "results" / "numerics" / ("numerics_finite_d_family_D%d.json" % D)))["results"]["D%d" % D]
        ref[D] = {"rho": fam["rho"], "gamma": fam["gamma"], "F_c16": fam["rules"]["medium"]["D"]}
        far = sorted([c for c in s["clusters"] if c["align_to_c16_rms"] > 0.3], key=lambda c: c["f_eval_rep"])
        pick = far[:1]
        for c in far[1:]:
            if c["f_eval_rep"] - far[0]["f_eval_rep"] > 5e-4:
                pick.append(c)
                break
        for c in pick:
            jobs.append((D, c["id"], c["C"], fam["rho"], fam["gamma"]))
    with Pool(max(1, min(a.workers, len(jobs)))) as pool:
        out = pool.map(polish, jobs)
    for o in out:
        if o["ok"]:
            o["F_minus_c16_D"] = o["F"] - ref[o["D"]]["F_c16"]
        print({k: v for k, v in o.items() if k not in ("newton", "C", "norms")})
    write("numerics/numerics_competitors_finite_d.json", {
        "experiment": "numerics_competitors_finite_d", "reference": ref,
        "selection": "best cluster with alignment RMS > 0.3 to C16_D, and the best one >= 5e-4 higher",
        "results": out})


if __name__ == "__main__":
    main()
