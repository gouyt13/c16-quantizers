"""Exact population distortion of a finite codebook in the plane.

Source: X = R u with u uniform on the circle and R either Rayleigh (X ~ N(0, I_2)) or the
radius of two coordinates of sqrt(D) times a uniform unit vector in R^D,
R^2 / D ~ Beta(1, (D - 2) / 2).

Each Voronoi cell is clipped to the square [-L, L]^2 (mass outside is below 1e-40) and
integrated as a signed fan of triangles with apex at the origin. Along an edge the radial
integrals are closed-form in R(theta), the distance from the origin to the edge line in
direction theta, and the angular integral uses a Gauss-Legendre rule. Distortion is per
dimension, Delta(C) = E ||X - Q_C(X)||^2 / 2.
"""

from math import pi, sqrt

import numpy as np
from scipy.special import beta as beta_fn
from scipy.special import betainc
from scipy.special import erf

L = 14.0


class Gaussian:
    """Radial moments F_k(R) = E[R^k; R <= r] of the Rayleigh law."""

    def moments(self, R):
        g = np.exp(-R * R / 2)
        return 1 - g, -R * g + sqrt(pi / 2) * erf(R / sqrt(2)), 2 - (R * R + 2) * g


class Sphere:
    """Radial moments of the two-coordinate marginal of sqrt(D) * uniform on S^{D-1}."""

    def __init__(self, D):
        if D <= 2:
            raise ValueError("D must exceed 2")
        self.D = D
        self.b = (D - 2) / 2

    def moments(self, R):
        s = np.clip(R * R / self.D, 0.0, 1.0)
        b = self.b
        out = []
        for k in (0, 1, 2):
            a = 1 + k / 2
            scale = self.D ** (k / 2) * beta_fn(a, b) / beta_fn(1, b)
            out.append(scale * betainc(a, b, s))
        return tuple(out)


def law_for(D):
    return Gaussian() if D is None else Sphere(D)


def _clip(poly, n, d):
    out = []
    m = len(poly)
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        fa, fb = n @ a - d, n @ b - d
        if fa <= 0:
            out.append(a)
        if fa * fb < 0:
            out.append(a + fa / (fa - fb) * (b - a))
    return out


def cells(C):
    """Voronoi cells of the codebook C (K x 2), clipped to [-L, L]^2."""
    square = [np.array(p, float) for p in ((-L, -L), (L, -L), (L, L), (-L, L))]
    res = []
    for i, c in enumerate(C):
        P = square
        for j, e in enumerate(C):
            if j != i and P:
                P = _clip(P, e - c, (e @ e - c @ c) / 2)
        res.append(np.array(P))
    return res


class Evaluator:
    def __init__(self, D=None, nodes=48):
        self.law = law_for(D)
        self.x, self.w = np.polynomial.legendre.leggauss(nodes)

    def _edge(self, A, B):
        """Signed integrals of (1, x, |x|^2) times the density over the triangle (0, A, B)."""
        cross = A[0] * B[1] - A[1] * B[0]
        if abs(cross) <= 1e-15 * np.hypot(*A) * np.hypot(*B):
            return 0.0, np.zeros(2), 0.0          # edge on a line through the origin
        ta, tb = np.arctan2(A[1], A[0]), np.arctan2(B[1], B[0])
        dt = (tb - ta + pi) % (2 * pi) - pi
        th = ta + (self.x + 1) / 2 * dt
        w = self.w * dt / 2 / (2 * pi)
        e = B - A
        n = np.array([e[1], -e[0]]) / np.hypot(e[0], e[1])
        u = np.stack([np.cos(th), np.sin(th)], 1)
        R = (n @ A) / (u @ n)
        f0, f1, f2 = self.law.moments(R)
        return w @ f0, (w * f1) @ u, w @ f2

    def stats(self, C):
        """Cell masses p, first moments m and second moments s of |X|^2 per cell."""
        C = np.asarray(C, float)
        p = np.zeros(len(C)); m = np.zeros((len(C), 2)); s = np.zeros(len(C))
        for i, P in enumerate(cells(C)):
            for k in range(len(P)):
                a, b, c = self._edge(P[k], P[(k + 1) % len(P)])
                p[i] += a; m[i] += b; s[i] += c
        return p, m, s

    def __call__(self, C):
        """Per-dimension distortion and its gradient with respect to the codewords."""
        C = np.asarray(C, float)
        p, m, s = self.stats(C)
        D = (s.sum() - 2 * np.einsum("ij,ij", C, m) + (p * (C * C).sum(1)).sum()) / 2
        return D, p[:, None] * C - m

    def hessian(self, C, h=1e-6):
        """Hessian of the distortion in all 2K coordinates by central differences of the
        exact gradient."""
        z = np.asarray(C, float).ravel()
        n = len(z)
        H = np.zeros((n, n))
        for i in range(n):
            e = np.zeros(n); e[i] = h
            H[:, i] = (self((z + e).reshape(-1, 2))[1].ravel()
                       - self((z - e).reshape(-1, 2))[1].ravel()) / (2 * h)
        return (H + H.T) / 2
