"""Permutation + scale + rotation alignment of two codebooks of equal shape."""

import numpy as np
from scipy.linalg import svd
from scipy.optimize import linear_sum_assignment
from scipy.stats import special_ortho_group


def _procrustes(B, C, proper, scale):
    """Q (orthogonal, det=+1 if proper) and s minimizing ||B - s C Q||_F."""
    U, S, Vt = svd(C.T @ B)
    d = np.ones(len(S))
    if proper and np.linalg.det(U @ Vt) < 0:
        d[-1] = -1
    Q = (U * d) @ Vt
    s = (S * d).sum() / (C * C).sum() if scale else 1.0
    return Q, s


def align(B, C, starts=1024, seed=0, proper=True, scale=True, max_iter=200):
    """Best alignment B[perm] ~ s * C @ Q over random rotational starts.

    Returns dict with perm (B row for each C row), Q, s, and error statistics.
    """
    rng = np.random.default_rng(seed)
    best = None
    for t in range(starts):
        p = C.shape[1]
        Q = np.eye(p) if t == 0 else special_ortho_group.rvs(p, random_state=rng)
        s = np.sqrt((B * B).sum() / (C * C).sum()) if scale else 1.0
        prev = None
        for _ in range(max_iter):
            T = s * C @ Q
            cost = ((B[:, None, :] - T[None, :, :]) ** 2).sum(-1)
            rows, cols = linear_sum_assignment(cost)
            perm = np.empty(len(C), dtype=int)
            perm[cols] = rows
            if prev is not None and np.array_equal(perm, prev):
                break
            prev = perm
            Q, s = _procrustes(B[perm], C, proper, scale)
        f = ((B[perm] - s * C @ Q) ** 2).sum()
        if best is None or f < best[0] - 1e-15:
            best = (f, perm.copy(), Q.copy(), s)
    f, perm, Q, s = best
    R = B[perm] - s * C @ Q
    e = np.linalg.norm(R, axis=1)
    return {
        "perm": perm.tolist(),
        "Q": Q.tolist(),
        "scale": float(s),
        "rel_frobenius_error": float(np.sqrt(f / (B * B).sum())),
        "rms_codeword_error": float(np.sqrt((e ** 2).mean())),
        "max_codeword_error": float(e.max()),
        "starts": starts,
        "seed": seed,
    }
