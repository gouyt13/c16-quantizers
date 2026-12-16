"""Distortion per dimension of sixteen-point codebooks of N(0, I_p) for p = 1, 2, 4, 8, 15, 16
(exploratory; not used by the paper).

  p = 1   16-level Lloyd-Max quantizer (exact Lloyd iteration with Gaussian integrals);
  p = 2   C16-2D, certified value (results/certified/certified_planar_optimum.json);
  p = 4   C16-4D, certified value (results/certified/certified_family_optimum.json);
  p = 8   cross-polytope {+-s e_i}, s = E max_i |X_i|, D = 1 - s^2 / 8 (one-dimensional integral);
  p = 15  regular simplex, s = E max of 16 N(0,1) / sqrt(15/16), D = 1 - s^2 / 15;
  p = 16  the same simplex, the sixteenth direction not coded: D = 1 - s^2 / 16.
Baselines at the same rate R = 4/p: the scalar Lloyd-Max quantizer for R = 2 and the sign code for
R = 1; for R < 1, sign codes on a fraction R of the coordinates and nothing on the rest,
D = 1 - R * 2/pi (PCA truncation plus sign codes on isotropic data). Shannon bound 2^(-2R).
The p = 8 and p = 15, 16 values are exact for these codebooks; whether they are optimal is open.

Usage: python rates.py   (numpy, scipy)
Writes results/numerics/k16_family/rates.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "certified"))
from envmeta import environment  # noqa: E402

import facet_hessian as fh  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


def lloyd_max(levels, iters=20000):
    c = np.linspace(-2.5, 2.5, levels)
    for _ in range(iters):
        b = np.concatenate([[-np.inf], (c[1:] + c[:-1]) / 2, [np.inf]])
        P = ndtr(b[1:]) - ndtr(b[:-1])
        c_new = (fh.phi(b[:-1]) - fh.phi(b[1:])) / P
        if np.max(np.abs(c_new - c)) < 1e-15:
            c = c_new
            break
        c = c_new
    b = np.concatenate([[-np.inf], (c[1:] + c[:-1]) / 2, [np.inf]])
    P = ndtr(b[1:]) - ndtr(b[:-1])
    return float(1 - (P * c * c).sum())   # centroid condition: D = E X^2 - sum P_i c_i^2


def main():
    load = lambda f: json.loads((REPO / "results" / f).read_text())
    d4 = load("certified/certified_family_optimum.json")["local"]["Dstar"]
    d2 = load("certified/certified_planar_optimum.json")["D_critical_point"]
    s8 = fh.emax_abs(8)
    s16 = fh.emax_normals(16) / math.sqrt(15 / 16)
    rows = [
        dict(p=1, code="16-level Lloyd-Max", D=lloyd_max(16)),
        dict(p=2, code="C16-2D (certified enclosure)", D=float(np.mean(d2)), enclosure=d2),
        dict(p=4, code="C16-4D (certified enclosure)", D=float(np.mean(d4)), enclosure=d4),
        dict(p=8, code="cross-polytope", D=1 - s8 ** 2 / 8, radius=s8),
        dict(p=15, code="regular simplex", D=1 - s16 ** 2 / 15, radius=s16),
        dict(p=16, code="regular simplex, one direction not coded", D=1 - s16 ** 2 / 16, radius=s16),
    ]
    for r in rows:
        R = 4 / r["p"]
        if R >= 4:
            base, name = None, None
        elif R == 2:
            base, name = lloyd_max(4), "4-level Lloyd-Max"
        else:
            base, name = 1 - min(R, 1) * 2 / math.pi, "sign codes on a fraction R of coordinates"
        r.update(rate=R, shannon=2 ** (-2 * R), gap_db=10 * math.log10(r["D"] / 2 ** (-2 * R)),
                 baseline=name, baseline_D=base, gain_over_baseline=None if base is None else 1 - r["D"] / base)
        print(f"p={r['p']:2d} R={R:.3f} D={r['D']:.9f} baseline={base} gap={r['gap_db']:.2f} dB", flush=True)
    out = REPO / "results/numerics/k16_family/rates.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(rows=rows, environment=environment()), indent=1))


if __name__ == "__main__":
    main()
