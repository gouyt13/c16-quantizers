"""Follow-up of polished search configurations that are not verified local minima (Newton not
converged, or a negative Hessian eigenvalue on the complement of the rotation orbit).

For each such configuration: exact Hessian (coarse rule) -> most negative eigenvector v;
starts C +- 0.05 v (and C itself); gauge-fixed Lloyd on a fresh 2^22-point sample of the
source; Newton on the exact population objective; report the minimum reached (D, gradient,
smallest eigenvalue, alignment to the reference C16).

Writes results/numerics/numerics_followup_<tag>.json.
"""

import argparse
import json
from functools import partial
from multiprocessing import Pool

import numpy as np

from experiments.numerics import kern
from experiments.numerics.common import ROOT, write
from experiments.numerics.exact import evaluate, law_for, rotation_basis
from experiments.numerics.optim import lloyd_gauge, match, newton_exact
from c16.codebooks import c16
from c16.sources import sample


def eig58(H, C):
    Q = rotation_basis(C)
    Z = np.linalg.svd(np.eye(64) - Q @ Q.T)[0][:, :58]
    w, V = np.linalg.eigh(Z.T @ H @ Z)
    return w, Z @ V


def run(job):
    name, C0, D, seed, Cref = job
    S = kern.Sample(sample(np.random.default_rng(seed), 1 << 22, D or None))
    res = lloyd_gauge(S, C0, np.random.default_rng(seed + 1), max_pass=4000, tol=1e-8)
    Cp, hist, r = newton_exact(res["C"], partial(evaluate, law=law_for(D)),
                               settings={"eta": 1.0, "ntri": 6, "nt": 16}, gtol=3e-10, max_iter=10)
    w, _ = eig58(r["H"], Cp)
    return {"start": name, "lloyd_passes": res["passes"], "lloyd_capped": res["capped"],
            "D": float(r["D"]), "max_abs_grad": float(np.abs(r["grad"]).max()), "min_eig58": float(w[0]),
            "rms_to_ref": match(Cp, Cref)[0], "newton": hist, "C": Cp.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gauss")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    s = json.load(open(ROOT / "results" / "numerics" / ("numerics_search_%s.json" % a.tag)))
    D = s["protocol"]["D"]
    ref = s["protocol"]["reference"]
    Cref = c16(ref["rho"], ref["gamma"])
    todo = [p for p in s["polished"] if p["ok"] and (p["max_abs_grad"] > 1e-8 or p["eig58"][0] < 0)]
    jobs = []
    for p in todo:
        C = np.array(p["C"])
        r = evaluate(C, hessian=True, law=law_for(D), eta=1.0, ntri=6, nt=16)
        w, V = eig58(r["H"], C)
        v = V[:, 0].reshape(16, 4)
        base = "cluster%d_sample%d" % (p["cluster"], p["sample"])
        for k, (lab, C0) in enumerate((("self", C), ("plus", C + 0.05 * v), ("minus", C - 0.05 * v))):
            jobs.append((base + "_" + lab, C0, D, 20261111 + 10 * len(jobs), Cref))
    with Pool(max(1, min(a.workers, len(jobs)))) as pool:
        out = pool.map(run, jobs)
    for o in out:
        print({k: v for k, v in o.items() if k not in ("newton", "C")})
    write("numerics/numerics_followup_%s.json" % a.tag, {
        "experiment": "numerics_followup", "source_search": "numerics_search_%s.json" % a.tag,
        "selected": [{"cluster": p["cluster"], "sample": p["sample"], "D": p["D"],
                      "max_abs_grad": p["max_abs_grad"], "min_eig58": p["eig58"][0]} for p in todo],
        "protocol": "starts C, C +- 0.05 v_min; gauge-fixed Lloyd on fresh 2^22 samples; exact Newton",
        "results": out})


if __name__ == "__main__":
    main()
