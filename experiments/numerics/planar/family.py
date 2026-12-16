"""D3-symmetric sixteen-point codebooks in the plane.

D3 is the symmetry group of the triangle with vertices u_j = (cos(2 pi j/3), sin(2 pi j/3)).
Its orbits in the plane are the origin, triangles {s u_j} (s != 0; s < 0 gives the
opposite triangle) and generic six-point orbits {R_j (x, +-y)}. A D3-invariant set of
sixteen points is therefore the origin plus a triangles and b six-point orbits with
3a + 6b = 15. Each family is linear in its parameters: one signed radius per triangle and
one point (x, y) per six-point orbit.
"""

import numpy as np

U = np.array([[np.cos(2 * np.pi * j / 3), np.sin(2 * np.pi * j / 3)] for j in range(3)])
ROT = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
       for a in (0.0, 2 * np.pi / 3, 4 * np.pi / 3)]
FLIP = np.diag([1.0, -1.0])

# Families by orbit structure: number of triangles a, number of six-point orbits b.
FAMILIES = {"T5": (5, 0), "T3S1": (3, 1), "T1S2": (1, 2)}


def codebook(family, params):
    """Codebook (16 x 2) of a family; params = (s_1..s_a, x_1, y_1, ..., x_b, y_b)."""
    a, b = FAMILIES[family]
    params = np.asarray(params, float)
    pts = [np.zeros(2)]
    for s in params[:a]:
        pts += [s * u for u in U]
    for k in range(b):
        q = params[a + 2 * k:a + 2 * k + 2]
        for R in ROT:
            pts += [R @ q, R @ FLIP @ q]
    return np.array(pts)


def jacobian(family):
    """Constant matrix J with codebook(family, p).ravel() = J @ p."""
    a, b = FAMILIES[family]
    n = a + 2 * b
    return np.column_stack([codebook(family, np.eye(n)[i]).ravel() for i in range(n)])


def objective(ev, family):
    """Distortion and gradient as functions of the family parameters."""
    J = jacobian(family)

    def f(p):
        D, G = ev(codebook(family, p))
        return D, J.T @ G.ravel()
    return f


def newton(ev, family, p, steps=8, h=1e-6):
    """Newton iteration on the family parameters with a central-difference Hessian of the
    exact family gradient."""
    f = objective(ev, family)
    p = np.asarray(p, float)
    for _ in range(steps):
        D, g = f(p)
        n = len(p)
        H = np.zeros((n, n))
        for i in range(n):
            e = np.zeros(n); e[i] = h
            H[:, i] = (f(p + e)[1] - f(p - e)[1]) / (2 * h)
        H = (H + H.T) / 2
        p = p - np.linalg.solve(H, g)
    D, g = f(p)
    return p, D, g, H


def symmetry_group(C, tol=1e-7):
    """Rotation orders and reflection axes (degrees mod 180) that map C onto itself."""
    C = np.asarray(C, float)

    def same(A):
        d = np.sqrt(((A[:, None] - C[None]) ** 2).sum(-1))
        return d.min(1).max() < tol
    rots = [n for n in range(2, len(C) + 1)
            if same(C @ np.array([[np.cos(2 * np.pi / n), -np.sin(2 * np.pi / n)],
                                   [np.sin(2 * np.pi / n), np.cos(2 * np.pi / n)]]).T)]
    th = np.arctan2(C[:, 1], C[:, 0])
    cand = {round(np.degrees((t1 + t2) / 2 + k) % 180, 9) for t1 in th for t2 in th
            for k in (0.0, np.pi / 2)}
    refl = []
    for phi in sorted(cand):
        a = np.radians(2 * phi)
        if same(C @ np.array([[np.cos(a), np.sin(a)], [np.sin(a), -np.cos(a)]]).T):
            refl.append(phi)
    return rots, sorted(set(np.round(refl, 6)))
