"""Initial 16-point configurations for the global search (random and structured).

Every generator takes a numpy Generator and returns a 16 x 4 array. `catalog(rng_train)`
returns (family, generator, copies) triples; structured generators randomize orientation
between shells / sub-blocks and add a small perturbation, so copies differ.
"""

import itertools
import json

import numpy as np
from scipy.stats import special_ortho_group

from experiments.numerics.common import ROOT, U, c16
from c16.codebooks import RSLM1

RHO_S, GAMMA_S = 1.6978502236580286, 1.2080096595307206


def rot4(rng):
    return special_ortho_group.rvs(4, random_state=rng)


def jitter(C, rng, s=0.02):
    return C + s * rng.standard_normal(C.shape)


def sphere_code(n, rng, iters=600, power=2.0):
    """n well-spread unit vectors in R^4 (Riesz-energy descent from a random start)."""
    if n == 0:
        return np.zeros((0, 4))
    X = rng.standard_normal((n, 4))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    if n == 1:
        return X
    lr = 0.05
    for _ in range(iters):
        D = X[:, None, :] - X[None, :, :]
        r2 = (D * D).sum(-1) + np.eye(n)
        F = (D / r2[..., None] ** (power / 2 + 1)).sum(1)
        F -= (F * X).sum(1, keepdims=True) * X
        X = X + lr * F / max(1.0, np.abs(F).max())
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X


def shells(counts, radii, rng, origin, total=16):
    """Origin (optional) plus shells of well-spread directions with independent rotations."""
    parts = [np.zeros((1, 4))] if origin else []
    for n, r in zip(counts, radii):
        parts.append(r * sphere_code(n, rng) @ rot4(rng).T)
    C = np.concatenate(parts)
    assert C.shape == (total, 4), C.shape
    return C


def random_shells(rng):
    n0 = int(rng.choice([0, 1, 1, 2]))
    rest = 16 - n0
    k = int(rng.integers(1, 4))
    cuts = np.sort(rng.choice(np.arange(1, rest), size=k - 1, replace=False)) if k > 1 else []
    counts = np.diff(np.r_[0, cuts, rest]).astype(int)
    radii = np.sort(rng.uniform(0.6, 2.4, size=k))
    if n0 == 2:
        a = rng.uniform(0.2, 0.6)
        v = rng.standard_normal(4)
        v /= np.linalg.norm(v)
        inner = np.stack([a * v, -a * v])
        return np.concatenate([inner, shells(counts, radii, rng, False, total=14)])
    return shells(counts, radii, rng, n0 == 1)


def simplex4():
    """Vertices of a regular 4-simplex inscribed in the unit sphere of R^4."""
    E = np.eye(5) - 1.0 / 5.0
    Q = np.linalg.svd(E)[2][:4]  # basis of the sum-zero hyperplane
    V = E @ Q.T
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def d4_roots():
    out = []
    for i, j in itertools.combinations(range(4), 2):
        for si in (1, -1):
            for sj in (1, -1):
                v = np.zeros(4)
                v[i], v[j] = si, sj
                out.append(v)
    return np.array(out) / np.sqrt(2.0)


def lattice_nearest(rng, kind):
    """16 points of a shifted, scaled lattice nearest to the origin."""
    if kind == "Z4":
        Bm = np.eye(4)
    elif kind == "D4":
        Bm = np.array([[1, 1, 0, 0], [1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1]], float)
    elif kind == "A4":
        Bm = np.linalg.cholesky(np.eye(4) + 0.5 * (np.ones((4, 4)) - np.eye(4)))
    else:  # D4* = Z4 + {0, (1/2)^4}
        Bm = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]])
    shift = rng.uniform(0, 1, 4) @ Bm if rng.random() < 0.7 else np.zeros(4)
    g = np.array(list(itertools.product(range(-3, 4), repeat=4)), float) @ Bm - shift
    nr = (g * g).sum(1) + 1e-9 * rng.random(len(g))
    P = g[np.argsort(nr)[:16]]
    scale = rng.uniform(0.75, 1.25) * 1.5 / np.sqrt((P * P).sum(1).mean())
    return (scale * P) @ rot4(rng).T


def c16_variant(rng, rho, gamma, sign=-1.0, twist=0.0):
    C = c16(rho, gamma)
    if sign > 0:
        C[7:] *= -1.0
    if twist:
        c, s = np.cos(twist), np.sin(twist)
        R = np.array([[c, -s], [s, c]])
        C[7:, 2:] = C[7:, 2:] @ R.T
    return C


def product2d(rng, left, right, theta):
    """Cartesian product of two 4-point planar quantizers (second rotated by theta)."""
    def planar(kind):
        if kind == "square":
            a = rng.uniform(0.7, 0.9)
            return np.array([[a, a], [a, -a], [-a, a], [-a, -a]])
        r = rng.uniform(1.4, 1.9)
        return np.vstack([np.zeros(2), r * U])
    L, Rr = planar(left), planar(right)
    c, s = np.cos(theta), np.sin(theta)
    Rr = Rr @ np.array([[c, -s], [s, c]]).T
    return np.array([np.r_[x, y] for x in L for y in Rr])


def catalog(sample_points):
    """List of (family, generator(rng) -> C0, copies). `sample_points` is a training subsample
    (used by Forgy and k-means++)."""
    X = sample_points

    def forgy(rng):
        return X[rng.choice(len(X), 16, replace=False)].astype(float)

    def kmeanspp(rng):
        idx = [int(rng.integers(len(X)))]
        d2 = ((X - X[idx[0]]) ** 2).sum(1)
        for _ in range(15):
            j = int(rng.choice(len(X), p=d2 / d2.sum()))
            idx.append(j)
            d2 = np.minimum(d2, ((X - X[j]) ** 2).sum(1))
        return X[idx].astype(float)

    def gauss(s):
        return lambda rng: s * rng.standard_normal((16, 4))

    def ball(r):
        def f(rng):
            V = rng.standard_normal((16, 4))
            V /= np.linalg.norm(V, axis=1, keepdims=True)
            return r * V * rng.random((16, 1)) ** 0.25
        return f

    def fixed_shells(counts, radii, origin, spread=0.1):
        return lambda rng: jitter(shells(counts, [r * (1 + spread * rng.uniform(-1, 1)) for r in radii],
                                         rng, origin), rng)

    cat = [("forgy", forgy, 1), ("kmeans++", kmeanspp, 1), ("gauss_s0.6", gauss(0.6), 1),
           ("gauss_s1.0", gauss(1.0), 1), ("gauss_s1.4", gauss(1.4), 1), ("ball_r1.6", ball(1.6), 1),
           ("ball_r2.2", ball(2.2), 1), ("random_shells", random_shells, 1)]
    # C16 family, perturbations, flipped / twisted variants
    for rho in (1.2, 1.5, 1.7, 2.0, 2.4):
        for gam in (0.8, 1.0, 1.2, 1.4, 1.7):
            cat.append(("c16_grid", (lambda r, g: lambda rng: jitter(c16_variant(rng, r, g), rng))(rho, gam), 1))
    for s in (0.01, 0.03, 0.1, 0.2, 0.3, 0.5):
        cat.append(("c16_perturb_%g" % s, (lambda s: lambda rng: jitter(c16(RHO_S, GAMMA_S), rng, s))(s), 4))
    for rho, gam in ((1.7, 1.2), (1.5, 1.0), (2.0, 1.4)):
        cat.append(("c16_flipped", (lambda r, g: lambda rng: jitter(c16_variant(rng, r, g, sign=1.0), rng))(rho, gam), 1))
    for tw in (np.pi / 12, np.pi / 6, np.pi / 3):
        cat.append(("c16_twisted", (lambda t: lambda rng: jitter(c16_variant(rng, RHO_S, GAMMA_S, twist=t), rng))(tw), 1))
    for r in (1.5, 1.7, 1.9):
        cat.append(("c16_one_shell", (lambda r: lambda rng: jitter(c16_variant(rng, r, r / np.sqrt(2)), rng))(r), 1))
    # products of planar 4-point quantizers (tesseract = square x square)
    for left, right in (("square", "square"), ("square", "tri"), ("tri", "tri")):
        for th in (0.0, np.pi / 6, np.pi / 4, np.pi / 3):
            cat.append(("product_%s_%s" % (left, right),
                        (lambda l, r, t: lambda rng: jitter(product2d(rng, l, r, t), rng))(left, right, th), 1))
    # lattices
    for kind in ("Z4", "D4", "A4", "D4*"):
        cat.append(("lattice_%s" % kind, (lambda k: lambda rng: jitter(lattice_nearest(rng, k), rng))(kind), 3))
    R24 = d4_roots()

    def cell24_subset(rng):
        keep = rng.choice(24, 16, replace=False)
        return jitter(rng.uniform(1.4, 1.9) * R24[keep] @ rot4(rng).T, rng)

    def cell24_origin(rng):
        keep = rng.choice(24, 15, replace=False)
        return jitter(np.vstack([np.zeros(4), rng.uniform(1.5, 1.9) * R24[keep]]) @ rot4(rng).T, rng)

    def cross_halfcube(rng):
        r1, r2 = rng.uniform(1.0, 2.0, 2)
        cp = np.vstack([np.eye(4), -np.eye(4)])
        hc = np.array([s for s in itertools.product((1, -1), repeat=4) if np.prod(s) > 0], float) / 2.0
        return jitter(np.vstack([r1 * cp, r2 * hc]), rng)

    def origin_cross_7(rng):
        cp = np.vstack([np.eye(4), -np.eye(4)]) * rng.uniform(1.3, 1.9)
        return jitter(np.vstack([np.zeros(4), cp, rng.uniform(1.5, 2.1) * sphere_code(7, rng)]), rng)

    def simplex_1_5_10(rng, sgn):
        V = simplex4()
        mids = np.array([V[i] + V[j] for i, j in itertools.combinations(range(5), 2)])
        mids /= np.linalg.norm(mids, axis=1, keepdims=True)
        r1, r2 = rng.uniform(1.0, 1.9), rng.uniform(1.4, 2.2)
        return jitter(np.vstack([np.zeros(4), r1 * V, sgn * r2 * mids]) @ rot4(rng).T, rng)

    cat += [("d4_24cell_subset16", cell24_subset, 4), ("d4_origin_plus_15", cell24_origin, 4),
            ("cross8_halfcube8", cross_halfcube, 3), ("origin_cross8_7", origin_cross_7, 2),
            ("simplex_1_5_10", lambda rng: simplex_1_5_10(rng, 1.0), 2),
            ("simplex_1_5_10_neg", lambda rng: simplex_1_5_10(rng, -1.0), 2)]
    # shell structures n0 + n1 (+ n2)
    for counts, radii, origin in (([16], [1.45], False), ([16], [1.65], False), ([15], [1.7], True),
                                  ([15], [1.85], True), ([5, 10], [1.0, 1.9], True),
                                  ([6, 9], [1.7, 1.7], True), ([6, 9], [1.4, 1.95], True),
                                  ([4, 11], [1.1, 1.9], True), ([7, 8], [1.3, 2.0], True),
                                  ([8, 7], [1.4, 2.1], True), ([3, 12], [0.9, 1.85], True),
                                  ([4, 12], [0.7, 1.8], False), ([5, 11], [0.8, 1.85], False),
                                  ([6, 10], [0.9, 1.9], False), ([8, 8], [1.1, 1.9], False),
                                  ([3, 13], [0.6, 1.75], False), ([2, 5, 8], [0.5, 1.4, 2.1], True)):
        name = "shells_%s%s" % ("1+" if origin else "", "+".join(map(str, counts)))
        cat.append((name, fixed_shells(counts, radii, origin), 3))

    def two_plus_14(rng):
        a = rng.uniform(0.2, 0.6)
        v = rng.standard_normal(4)
        v /= np.linalg.norm(v)
        return jitter(np.vstack([a * v, -a * v, rng.uniform(1.6, 1.9) * sphere_code(14, rng)]), rng)

    cat.append(("shells_2+14", two_plus_14, 3))
    # existing tables: official RSLM1 and the stored Lloyd p = 4 codebook
    books = json.load(open(ROOT / "results" / "population" / "codebooks.json"))["results"]["gaussian"]
    lloyd4 = np.array(books["lloyd_p4"]["codebook"])
    cat.append(("rslm1_table", lambda rng: jitter(RSLM1.copy(), rng, 0.01), 1))
    cat.append(("lloyd_p4_table", lambda rng: jitter(lloyd4.copy(), rng, 0.01), 1))
    return cat
