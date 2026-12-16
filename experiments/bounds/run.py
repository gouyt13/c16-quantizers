"""Run the bounds of the paper and collect their results.

  capdual2.py,      dual function of the shell-wise cap relaxation (Theorem thm:cap),
  capdual3.py       optimized in two stages from the documented starting rules
  capdual_check.py  evaluation of the dual bound with a fine radial rule
  gap_decomp.py     cap bound at the C16-4D norms with the actual and the optimal shell areas
  pp_grid.py,       alignment and paired Monte Carlo distortion of the Pages-Printems
  paired_mc.py      16-point grid in four dimensions (needs fetch_pp_grid.sh)

Each script ends with a line `RESULT {json}`. Writes results/bounds/bounds.json, the dual knots
results/bounds/bounds_cap_dual_lambda.txt, and logs results/bounds/logs/bounds_<script>.log.
Usage: python experiments/bounds/run.py
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import RESULTS, write  # noqa: E402

GRID = ROOT / "data" / "pages_printems" / "16_4_nopti"


def run(script, *args, env=None):
    out = subprocess.run([sys.executable, str(HERE / script), *map(str, args)], capture_output=True,
                         text=True, env=env, check=True).stdout
    (RESULTS / "bounds" / "logs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "bounds" / "logs" / f"bounds_{Path(script).stem}.log").write_text(out)
    line = [l for l in out.splitlines() if l.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):]), {"command": [script, *map(str, args)]}


def main():
    if not GRID.exists():
        sys.exit(f"missing {GRID}; run experiments/bounds/fetch_pp_grid.sh first")
    work = ROOT / "build" / "bounds"
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, BOUNDS_OUT=str(work))
    out, cmds = {}, {}
    out["capdual2"], cmds["capdual2"] = {}, {"command": ["capdual2.py", "80", "16:0:6"]}
    subprocess.run([sys.executable, str(HERE / "capdual2.py"), "80", "16:0:6"], env=env, check=True,
                   stdout=open(RESULTS / "bounds" / "logs" / "bounds_capdual2.log", "w"))
    out["capdual3"], cmds["capdual3"] = run("capdual3.py", 61, 250, work / "capdual2_lam_16-0-6.npy", 0.01,
                                            "16:0:3.5", env=env)
    knots = work / "capdual3_theta_16-0-3.5.npy"
    np.savetxt(RESULTS / "bounds" / "bounds_cap_dual_lambda.txt", np.load(knots), fmt="%.15e",
               header="dual function lambda(r): piecewise linear through (knot, value); constant beyond the last knot")
    out["capdual_check"], cmds["capdual_check"] = run("capdual_check.py", knots, 16, 3000)
    out["gap_decomp"], cmds["gap_decomp"] = run("gap_decomp.py")
    align = work / "pp_align.json"
    out["pp_grid"], cmds["pp_grid"] = run("pp_grid.py", GRID, align)
    out["paired_mc"], cmds["paired_mc"] = run("paired_mc.py", GRID, align, 16, 24, 20261107)
    shutil.copy(align, RESULTS / "bounds" / "bounds_pp_alignment.json")
    write("bounds/bounds.json", {"experiment": "bounds", "commands": cmds, "results": out})


if __name__ == "__main__":
    main()
