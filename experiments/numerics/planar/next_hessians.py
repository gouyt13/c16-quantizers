"""Hessians of the next best end points of the planar search (Observation obs:planar), floating point.

For the end points 1, 2 and 3 of results/numerics/planar_search.json (the next best after
C16-2D; macros PlanarNextA/B/C), the Hessian of the distortion in all 32 coordinates by central
differences of the exact gradient (Evaluator.hessian, as for C16-2D in optimum.py), at the stored
representative codebook of each end point. Not a proof.

Usage: python -m experiments.numerics.planar.next_hessians
Writes results/numerics/planar_next_hessians.json.
"""
import json
import time

import numpy as np

from experiments.common import ROOT
from experiments.numerics.planar.exact import Evaluator

import sys
sys.path.insert(0, str(ROOT / "experiments" / "certified"))
from envmeta import environment  # noqa: E402


def main():
    t0 = time.time()
    minima = json.loads((ROOT / "results" / "numerics" / "planar_search.json").read_text())["minima"]
    ev = Evaluator()
    rows = []
    for k in (1, 2, 3):
        m = minima[k]
        C = np.asarray(m["codebook"], float)
        D, G = ev(C)
        w = np.linalg.eigvalsh(ev.hessian(C))
        rows.append(dict(index=k, D_search=m["D"], D=float(D), max_abs_gradient=float(abs(G).max()),
                         rotations=m["rotations"], eigenvalues=w.tolist()))
        print(k, f"D {D:.10f}", f"|grad| {abs(G).max():.1e}", "eigenvalues", np.round(w[:3], 8), "...",
              np.round(w[-1], 6), flush=True)
    out = dict(end_points=rows, seconds=time.time() - t0, environment=environment(),
               note="Floating-point Hessians (central differences of the exact gradient, h = 1e-6) "
                    "at the stored end points 1-3 of planar_search.json.")
    (ROOT / "results" / "numerics" / "planar_next_hessians.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
