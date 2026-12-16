"""Lloyd (k-means) codebook optimization on sampled blocks."""

import numpy as np


def assign(X, C):
    """Nearest-codeword index and squared error via scores 2 x.c - ||c||^2."""
    s = 2.0 * X @ C.T - (C * C).sum(1)
    a = s.argmax(1)
    return a, (X * X).sum(1) - s[np.arange(len(X)), a]


def lloyd(X, C, rng, tol, max_iter):
    """Run Lloyd from C until the relative decrease of the mean squared error per block
    is at most tol, or max_iter iterations. Empty cells are re-seeded at random points.

    Returns (C, mse_per_dim, iterations, capped, reseeds).
    """
    n, p = X.shape
    K = len(C)
    prev = np.inf
    reseeds = 0
    for it in range(1, max_iter + 1):
        a, e = assign(X, C)
        f = e.mean() / p
        cnt = np.bincount(a, minlength=K)
        newC = np.stack([np.bincount(a, weights=X[:, d], minlength=K) for d in range(p)], 1)
        empty = cnt == 0
        newC[~empty] /= cnt[~empty, None]
        if empty.any():
            reseeds += int(empty.sum())
            newC[empty] = X[rng.integers(0, n, empty.sum())]
        C = newC
        if not empty.any() and prev - f <= tol * f:
            return C, f, it, False, reseeds
        prev = f
    return C, f, max_iter, True, reseeds
