"""Block sources (paper Section 2.2)."""

import numpy as np
from scipy.special import gammaln


def sample(rng, n, D=None, p=4):
    """Draw n blocks of dimension p from N(0, I_p) (D=None) or from the exact marginal
    of p coordinates of a uniform unit vector in R^D, multiplied by sqrt(D)."""
    G = rng.standard_normal((n, p))
    if D is None:
        return G
    if D == p:
        r = np.full(n, np.sqrt(D))
    else:
        r = np.sqrt(D * rng.beta(p / 2.0, (D - p) / 2.0, size=n))
    return G * (r / np.linalg.norm(G, axis=1))[:, None]


def mean_abs_coordinate(D=None):
    """E|X| for one coordinate: sqrt(2/pi) for N(0,1), or sqrt(D) E|u_1| for u uniform on
    S^{D-1}. This is the symmetric two-level Lloyd-Max centroid (threshold 0)."""
    if D is None:
        return np.sqrt(2.0 / np.pi)
    return np.sqrt(D) * np.exp(gammaln(D / 2.0) - gammaln((D + 1) / 2.0)) / np.sqrt(np.pi)
