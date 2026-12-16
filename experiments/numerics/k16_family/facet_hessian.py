"""Hessian of the Gaussian distortion D(C) = E min_i |X - c_i|^2, X ~ N(0, I), at the regular simplex
and the cross-polytope (floating point, not a proof). It is the independent floating-point
implementation of Lemma lem:hessian with which Appendix sec:k16-cert compares the least eigenvalues of
the enclosed Hessian (floating-point estimates, not certified), through hessian_check.py.

Facet formula, with cell masses m_i, facets F_ik and the standard normal density phi:
  H_ii = 2 m_i I - 2 sum_k |c_k - c_i|^-1 int_{F_ik} (x - c_i)(x - c_i)^T phi dsigma,
  H_ik =         2 |c_k - c_i|^-1 int_{F_ik} (x - c_i)(x - c_k)^T phi dsigma      (k adjacent to i).
On each facet two coordinates tie at a common value t and the others are independent and
truncated, so the integrals of 1, x and x x^T over a facet are one-dimensional integrals in t.
All facets of one codebook are images of one facet under its symmetry group.

Codebooks:
  simplex(K): c_i = s (e_i - 1/K) / sqrt(1 - 1/K) in R^K, data N(0, I_K); nearest codeword = argmax
    of the coordinates. Restricted to perturbations in the hyperplane orthogonal to (1, ..., 1),
    it is the problem in R^(K-1) (there the extra coordinate only adds a constant to D).
  cross(p): c = +- s e_i in R^p; nearest codeword = largest |x_i| with its sign.
At the centroid radius s (default) the codebook is a Lloyd fixed point.

numpy and scipy only.
"""
import numpy as np
from scipy import integrate
from scipy.special import ndtr

SQ2 = np.sqrt(2.0)


def phi(t):
    return np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)


def _quadv(f, a, b):
    return integrate.quad_vec(f, a, b, epsabs=1e-14, epsrel=1e-13, limit=2000)[0]


def _unpack(v, d):
    return v[0], v[1:1 + d], v[1 + d:].reshape(d, d)


def simplex_facet(K):
    """Integrals of (1, x, x x^T) phi over the facet {x_0 = x_1 >= x_k} in R^K."""
    def f(t):
        P, ph = ndtr(t), phi(t)
        M0 = P ** (K - 2)
        M1 = np.zeros(K)
        M2 = np.zeros((K, K))
        M1[:2] = t * M0
        M2[:2, :2] = t * t * M0
        if K > 2:
            Pm = P ** (K - 3)
            M1[2:] = -ph * Pm
            M2[2:, :2] = -t * ph * Pm
            M2[:2, 2:] = -t * ph * Pm
            for k in range(2, K):
                M2[k, k] = (P - t * ph) * Pm
            if K > 3:
                off = ph * ph * P ** (K - 4)
                for k in range(2, K):
                    for l in range(2, K):
                        if k != l:
                            M2[k, l] = off
        return SQ2 * ph * ph * np.concatenate([[M0], M1, M2.ravel()])

    return _unpack(_quadv(f, -np.inf, np.inf), K)


def cross_facet(p):
    """Integrals of (1, x, x x^T) phi over the facet {x_0 = x_1 = t >= |x_k|} in R^p (t >= 0)."""
    def f(t):
        F, ph = 2 * ndtr(t) - 1, phi(t)
        M0 = F ** (p - 2)
        M1 = np.zeros(p)
        M2 = np.zeros((p, p))
        M1[:2] = t * M0
        M2[:2, :2] = t * t * M0
        if p > 2:
            Fm = F ** (p - 3)
            for k in range(2, p):
                M2[k, k] = (F - 2 * t * ph) * Fm
        return SQ2 * ph * ph * np.concatenate([[M0], M1, M2.ravel()])

    return _unpack(_quadv(f, 0, np.inf), p)


def _moved(base, perm_signs, d):
    """Facet moments mapped by the signed permutation sending coordinate a to perm[a] with sign."""
    M0, M1, M2 = base
    P = np.zeros((d, d))
    for a, (b, sg) in enumerate(perm_signs):
        P[b, a] = sg
    return M0, P @ M1, P @ M2 @ P.T


def emax_normals(K):
    """E max of K independent N(0, 1)."""
    f = lambda t: K * t * phi(t) * ndtr(t) ** (K - 1)
    return integrate.quad(f, -np.inf, np.inf, epsabs=1e-15, epsrel=1e-14, limit=500)[0]


def emax_abs(p):
    """E max_i |X_i| for X ~ N(0, I_p)."""
    f = lambda t: 1 - (2 * ndtr(t) - 1) ** p
    return integrate.quad(f, 0, np.inf, epsabs=1e-15, epsrel=1e-14, limit=500)[0]


def simplex(K, s=None):
    """Codebook, cell masses, facet moments {(i, k): (M0, M1, M2)} and radius s."""
    if s is None:
        s = emax_normals(K) / np.sqrt(1 - 1 / K)
    C = s * (np.eye(K) - 1 / K) / np.sqrt(1 - 1 / K)
    base = simplex_facet(K)
    fac = {}
    for i in range(K):
        for k in range(K):
            if i != k:
                perm = [i, k] + [x for x in range(K) if x not in (i, k)]
                fac[(i, k)] = _moved(base, [(b, 1) for b in perm], K)
    return C, np.full(K, 1 / K), fac, s


def cross(p, s=None):
    if s is None:
        s = emax_abs(p)
    idx = [(i, sg) for i in range(p) for sg in (1, -1)]
    C = np.array([sg * s * np.eye(p)[i] for i, sg in idx])
    base = cross_facet(p)
    fac = {}
    for a, (i, si) in enumerate(idx):
        for b, (j, sj) in enumerate(idx):
            if i != j:   # +-e_i and -+e_i share only the origin
                rest = [x for x in range(p) if x not in (i, j)]
                fac[(a, b)] = _moved(base, [(i, si), (j, sj)] + [(x, 1) for x in rest], p)
    return C, np.full(2 * p, 1 / (2 * p)), fac, s


def assemble(C, m, facets):
    K, d = C.shape
    H = np.zeros((K * d, K * d))
    for i in range(K):
        H[i * d:(i + 1) * d, i * d:(i + 1) * d] += 2 * m[i] * np.eye(d)
    for (i, k), (M0, M1, M2) in facets.items():
        ci, ck = C[i], C[k]
        L = np.linalg.norm(ck - ci)

        def S(a, b):
            return M2 - np.outer(M1, b) - np.outer(a, M1) + M0 * np.outer(a, b)

        H[i * d:(i + 1) * d, i * d:(i + 1) * d] -= 2 / L * S(ci, ci)
        H[i * d:(i + 1) * d, k * d:(k + 1) * d] += 2 / L * S(ci, ck)
    return H


def rotation_modes(C, B=None):
    """Orthonormal basis of {(A c_i)_i : A skew on span(B)} (B: orthonormal columns; default all)."""
    K, d = C.shape
    B = np.eye(d) if B is None else B
    r = B.shape[1]
    cols = [(C @ (np.outer(B[:, a], B[:, b]) - np.outer(B[:, b], B[:, a])).T).ravel()
            for a in range(r) for b in range(a + 1, r)]
    if not cols:
        return np.zeros((K * d, 0))
    U, sv, _ = np.linalg.svd(np.array(cols).T, full_matrices=False)
    return U[:, sv > 1e-10 * sv.max()]


def reduced_eigs(H, R, P=None):
    """Eigenvalues of H on the orthogonal complement of span(R) inside span(P)."""
    P = np.eye(H.shape[0]) if P is None else P
    U, sv, _ = np.linalg.svd(P.T @ R, full_matrices=True)
    rank = int((sv > 1e-9).sum())
    Q = P @ U[:, rank:]
    return np.linalg.eigvalsh(Q.T @ H @ Q), rank


def hyperplane_basis(K):
    U, _, _ = np.linalg.svd(np.eye(K) - 1 / K)
    return U[:, :K - 1]


def block_mask(K, B):
    d, r = B.shape
    P = np.zeros((K * d, K * r))
    for i in range(K):
        P[i * d:(i + 1) * d, i * r:(i + 1) * r] = B
    return P
