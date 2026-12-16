"""Eigenvalue multiplicities that the symmetry group forces on the Hessian at C16-4D (not a proof).

The group G of order 72 (Theorem thm:sym) acts on the 64 coordinates of a sixteen-point codebook:
g sends the perturbation of the codeword c to g times the perturbation of the codeword g c. The
Hessian of the distortion at C16-4D commutes with this action. On the complement of the six
rotation directions, a symmetric matrix that commutes with G has one eigenvalue for each
irreducible subrepresentation, with the dimension of that representation as multiplicity. This
script averages random symmetric matrices over G and counts the multiplicities of the eigenvalues
of the average on the complement. experiments/make_paper.py checks the count.

Usage: python -m experiments.numerics.hessian_multiplicities [--out results/numerics/numerics_hessian_multiplicities.json]
"""
import argparse
import json
from collections import Counter

import numpy as np

from c16.codebooks import c16
from experiments.numerics.exact import rotation_basis


def group():
    """The 72 matrices diag(A, B) and S diag(A, B), A, B in D_3."""
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    rot, ref = np.array([[c, -s], [s, c]]), np.diag([1.0, -1.0])
    d3 = [np.linalg.matrix_power(rot, j) @ (ref if f else np.eye(2)) for j in range(3) for f in (0, 1)]
    z, e = np.zeros((2, 2)), np.eye(2)
    swap = np.block([[z, e], [e, z]])
    return [t @ np.block([[a, z], [z, b]]) for a in d3 for b in d3 for t in (np.eye(4), swap)]


def action(g, C):
    """64 x 64 matrix of g on the coordinates of the codebook C; g must permute C."""
    P = np.zeros((64, 64))
    for i, ci in enumerate(C):
        d = np.linalg.norm(C - g @ ci, axis=1)
        j = int(np.argmin(d))
        assert d[j] < 1e-12
        P[4 * j:4 * j + 4, 4 * i:4 * i + 4] = g
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    ap.add_argument('--trials', type=int, default=3)
    ap.add_argument('--seed', type=int, default=20261125)
    args = ap.parse_args()
    C = c16()
    reps = [action(g, C) for g in group()]
    Q = rotation_basis(C)                               # 64 x 6, orthonormal
    comp = np.eye(64) - Q @ Q.T
    invariant = max(np.abs(comp @ P @ Q).max() for P in reps)
    rng = np.random.default_rng(args.seed)
    trials = []
    for _ in range(args.trials):
        M = rng.standard_normal((64, 64))
        M = M + M.T
        avg = sum(P @ M @ P.T for P in reps) / len(reps)
        ev = np.sort(np.linalg.eigvalsh(comp @ avg @ comp))
        ev = ev[np.abs(ev) > 1e-9]                      # drop the six rotation directions
        clusters = np.split(ev, np.where(np.diff(ev) > 1e-7)[0] + 1)
        count = Counter(len(c) for c in clusters)
        trials.append(dict(eigenvalues=len(ev), clusters=len(clusters),
                           multiplicities={str(k): int(v) for k, v in sorted(count.items())},
                           least_gap_between_clusters=float(min(np.diff([c.mean() for c in clusters]))),
                           largest_spread_in_a_cluster=float(max(c.max() - c.min() for c in clusters))))
        print(trials[-1], flush=True)
    out = dict(group_order=len(reps), rotation_directions_invariant_residual=float(invariant),
               seed=args.seed, trials=trials,
               note='Floating point. Random symmetric matrices averaged over G, restricted to the complement '
                    'of the rotation directions.')
    if args.out:
        json.dump(out, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
