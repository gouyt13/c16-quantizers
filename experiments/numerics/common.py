"""Shared helpers for experiments/numerics: logging, C16 family, symmetry group, statistics."""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy import stats

from c16.codebooks import U, c16
from experiments.common import write  # noqa: F401  (re-exported)

# Unrounded family minimum of the deterministic order-256 quadrature
# (experiments/numerics/radii, Gaussian order-256 rule); starting point for the exact refinement.
RHO_START = 1.6978502236580286
GAMMA_START = 1.2080096595307206
RHO_V1, GAMMA_V1 = 1.697850, 1.208010
D_START = 0.3415635450827226

LOGDIR = Path(os.environ.get("NUMERICS_LOGDIR", ROOT / "build" / "numerics" / "logs"))


class Log:
    def __init__(self, name):
        LOGDIR.mkdir(parents=True, exist_ok=True)
        self.path = LOGDIR / name
        self.f = open(self.path, "a")
        self.t0 = time.time()

    def __call__(self, *a):
        msg = "[%8.1fs %s] " % (time.time() - self.t0, time.strftime("%H:%M:%S")) + " ".join(str(x) for x in a)
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def family_basis():
    """C16(rho, gamma) = rho * A + gamma * B."""
    return c16(1.0, 0.0), c16(0.0, 1.0)


def ci95(v):
    v = np.asarray(v, dtype=float)
    m = v.mean()
    se = v.std(ddof=1) / np.sqrt(len(v))
    t = stats.t.ppf(0.975, len(v) - 1)
    return {"mean": float(m), "se": float(se), "ci95": [float(m - t * se), float(m + t * se)], "n": len(v)}


def symmetry_group():
    """The order-72 group of orthogonal maps preserving C16 (any rho, gamma), as
    (R (4x4), perm) with R c_i = c_{perm[i]}."""
    C = c16(1.3, 0.9)  # generic radii (rho != sqrt2 gamma)
    rot = np.array([[np.cos(2 * np.pi / 3), -np.sin(2 * np.pi / 3)],
                    [np.sin(2 * np.pi / 3), np.cos(2 * np.pi / 3)]])
    ref = np.diag([1.0, -1.0])
    d3 = []
    for k in range(3):
        Rk = np.linalg.matrix_power(rot, k)
        d3 += [Rk, Rk @ ref]
    swap = np.zeros((4, 4))
    swap[:2, 2:] = np.eye(2)
    swap[2:, :2] = np.eye(2)
    out = []
    for a in d3:
        for b in d3:
            R0 = np.zeros((4, 4))
            R0[:2, :2], R0[2:, 2:] = a, b
            for R in (R0, swap @ R0):
                Y = C @ R.T
                d = ((Y[:, None, :] - C[None, :, :]) ** 2).sum(-1)
                perm = d.argmin(1)
                assert np.allclose(d[np.arange(16), perm], 0.0, atol=1e-12)
                assert len(set(perm.tolist())) == 16
                out.append((R, perm))
    return out
