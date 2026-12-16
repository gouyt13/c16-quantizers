"""Deterministic population objective, gradient and Hessian of a 4D quantizer.

F(C) = (1/4) E min_i ||X - c_i||^2 for an arbitrary codebook C (K x 4, distinct rows) and a
rotation-invariant source with density phi(x) = rho(|x|^2): GaussLaw (N(0, I_4)) or
SphereLaw(D) (exact law of sqrt(D) times four coordinates of a uniform unit vector in R^D,
rho(r^2) = c_D (1 - r^2/D)_+^((D-6)/2), c_D = (D-2)(D-4)/(4 pi^2 D^2)).

Geometry. The Voronoi diagram is clipped to the box |x_l| <= B (Gaussian mass outside the box
is below 1e-17 for B = 9). Every facet F_ij (cells i, j) and every box face of a cell is a
3D convex polytope in a hyperplane {x = p + E z}, p = h n the foot point of the origin and
E an orthonormal in-plane basis. Polytopes are built with an LP (Chebyshev centre) and
qhull (HalfspaceIntersection + ConvexHull); facets with Chebyshev radius below `tol` are
treated as empty (measure zero).

Integration. A 3D polytope integral is a signed sum of cones from the in-plane origin z = 0
over the boundary triangles: int_F f dz = sum_T d_T int_T int_0^1 f(t w) t^2 dt dA(w), with
d_T the signed distance of z = 0 from the plane of T. Boundary triangles are subdivided until
diam(T) <= eta * max(dist(0, T), 1) and integrated with a collapsed Gauss-Legendre rule.
* Facet moments for the Hessian (in-plane density radial about z = 0): the t-integral is
  analytic, law.R3(k, s, h) = int_0^1 t^(2+k) rho(h^2 + t^2 s) dt (incomplete gamma / beta).
* Cell integrals P_i = int_{V_i} phi, M_i = int_{V_i} x phi, SS_i = int_{V_i} x x^T phi,
  T_i = int_{V_i} x |x|^2 phi use a 4D cone from the origin over every facet / box face of
  V_i (analytic radial integral law.R4(m, |q|^2) = int_0^1 t^(3+m) rho(t^2 |q|^2) dt), then the
  3D cone above with Gauss-Legendre in t (panels split at the Gaussian knee and, for SphereLaw,
  at the support boundary |q|^2 = D).

Formulas (L = |c_j - c_i|, n = (c_j - c_i)/L, a = L/2, x = m + y on F_ij, m midpoint):
  grad_i = (P_i c_i - M_i)/2
  H_ii   = P_i I/2 - sum_j (1/(2L)) int_{F_ij} (x - c_i)(x - c_i)^T phi dsigma
  H_ij   =           (1/(2L)) int_{F_ij} (x - c_i)(x - c_j)^T phi dsigma      (j != i)
"""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.special import beta as Beta
from scipy.special import betainc, erf

TWO_PI = 2.0 * np.pi


def Ik_many(ks, s):
    """{k: I_k(s)} for several k >= 0 sharing one exp/erf evaluation.
    Series for s/2 < 1; otherwise I_k = gamma_lower((k+1)/2, a) / (2 a^((k+1)/2)), a = s/2,
    with gamma_lower by upward recurrence from gamma(1, a) or gamma(1/2, a)."""
    a = 0.5 * np.asarray(s, dtype=float)
    out = {k: np.empty_like(a) for k in ks}
    small = a < 1.0
    if small.any():
        x = a[small]
        term = np.ones_like(x)
        tots = {k: term / (k + 1) for k in ks}
        for n in range(1, 21):
            term = term * (-x) / n
            for k in ks:
                tots[k] += term / (k + 2 * n + 1)
        for k in ks:
            out[k][small] = tots[k]
    big = ~small
    if big.any():
        x = a[big]
        e = np.exp(-x)
        sx = np.sqrt(x)
        kmax = max(ks)
        # integer orders m = 1, 2, ... (odd k) and half-integer orders (even k)
        gi = {1.0: 1.0 - e}
        m = 1.0
        while m + 1 <= 0.5 * (kmax + 1) + 1e-9:
            gi[m + 1] = m * gi[m] - x ** m * e
            m += 1
        gh = {0.5: np.sqrt(np.pi) * erf(sx)}
        m = 0.5
        while m + 1 <= 0.5 * (kmax + 1) + 1e-9:
            gh[m + 1] = m * gh[m] - x ** m * e
            m += 1
        for k in ks:
            sp = 0.5 * (k + 1)
            g = gi[sp] if k % 2 == 1 else gh[sp]
            out[k][big] = g / (2.0 * x ** sp)
    return out


class GaussLaw:
    """N(0, I_4): rho(r^2) = (2 pi)^-2 exp(-r^2 / 2)."""
    name = "gaussian"
    D = None

    def R4(self, ms, s):
        I = Ik_many(tuple(3 + m for m in ms), s)
        return {m: TWO_PI ** -2 * I[3 + m] for m in ms}

    def R3(self, ks, s, h):
        I = Ik_many(tuple(2 + k for k in ks), s)
        c = TWO_PI ** -2 * np.exp(-0.5 * h * h)
        return {k: c * I[2 + k] for k in ks}

    def knee(self, h):
        return None


class SphereLaw:
    """sqrt(D) x (four coordinates of a uniform unit vector in R^D), D > 6:
    rho(r^2) = c (1 - r^2/D)_+^a with a = (D-6)/2, c = (D-2)(D-4)/(4 pi^2 D^2).
    `a` and `c` may be overridden (e.g. for the derivative law rho')."""

    def __init__(self, D, a=None, c=None):
        self.D = D
        self.a = (D - 6) / 2.0 if a is None else a
        self.c = (D - 2.0) * (D - 4.0) / (4.0 * np.pi ** 2 * D * D) if c is None else c
        self.name = "sphere_D%d" % D

    def _J(self, n, y):
        """int_0^1 t^n (1 - t^2 y)_+^a dt for y >= 0 (vectorized)."""
        p = 0.5 * (n + 1)
        b = self.a + 1.0
        y = np.asarray(y, dtype=float)
        out = np.empty_like(y)
        small = y < 1e-3
        if small.any():
            # binomial series, |a y| <= 0.4 for D <= 800
            yy = y[small]
            term = np.ones_like(yy)
            tot = term / (n + 1)
            for k in range(1, 40):
                term = term * (-(self.a - k + 1) * yy / k)
                tot = tot + term / (n + 1 + 2 * k)
            out[small] = tot
        big = ~small
        if big.any():
            yb = y[big]
            out[big] = 0.5 * yb ** -p * Beta(p, b) * betainc(p, b, np.minimum(yb, 1.0))
        return out

    def R4(self, ms, s):
        y = np.asarray(s, dtype=float) / self.D
        return {m: self.c * self._J(3 + m, y) for m in ms}

    def R3(self, ks, s, h):
        Dp = self.D - h * h
        if Dp <= 0:
            return {k: np.zeros_like(np.asarray(s, dtype=float)) for k in ks}
        pref = self.c * (Dp / self.D) ** self.a
        y = np.asarray(s, dtype=float) / Dp
        return {k: pref * self._J(2 + k, y) for k in ks}

    def knee(self, h):
        return self.D - h * h


GAUSS = GaussLaw()


def law_for(D):
    return GAUSS if not D else SphereLaw(D)


def tri_rule(n):
    """Collapsed Gauss-Legendre rule on the reference triangle; weights sum to 1."""
    z, w = leggauss(n)
    z = 0.5 * (z + 1.0)
    w = 0.5 * w
    xi, eta = np.meshgrid(z, z, indexing="ij")
    wx, we = np.meshgrid(w, w, indexing="ij")
    u = xi.ravel()
    v = ((1.0 - xi) * eta).ravel()
    ww = 2.0 * (wx * we * (1.0 - xi)).ravel()
    return u, v, ww


def polytope(A, b, tol):
    """3D polytope {z : A z <= b}: (triangles (m,3,3), signed plane distances d (m,),
    Chebyshev radius) or None if its Chebyshev radius is below tol."""
    norms = np.linalg.norm(A, axis=1)
    res = linprog(np.r_[0.0, 0.0, 0.0, -1.0], A_ub=np.c_[A, norms], b_ub=b,
                  bounds=[(None, None)] * 3 + [(0, None)], method="highs")
    if res.status != 0 or res.x[3] < tol:
        return None
    zc = res.x[:3]
    hs = HalfspaceIntersection(np.c_[A, -b], zc)
    V = hs.intersections
    hull = ConvexHull(V)
    tris = V[hull.simplices]
    d = -hull.equations[:, 3]
    return tris, d, float(res.x[3])


def refine(tris, d, h, eta, maxlev=14):
    """Split triangles 1 -> 4 until diam <= eta * max(sqrt(h^2 + dist^2), 1), where dist is a
    lower bound on the distance from z = 0 to the triangle."""
    out_t, out_d = [], []
    cur, cd = tris, d
    for _ in range(maxlev):
        e = np.stack([np.linalg.norm(cur[:, 1] - cur[:, 0], axis=1),
                      np.linalg.norm(cur[:, 2] - cur[:, 1], axis=1),
                      np.linalg.norm(cur[:, 0] - cur[:, 2], axis=1)], 1)
        diam = e.max(1)
        vmin = np.linalg.norm(cur, axis=2).min(1)
        lb = np.maximum(np.abs(cd), vmin - diam)
        scale = np.maximum(np.sqrt(h * h + lb * lb), 1.0)
        ok = diam <= eta * scale
        out_t.append(cur[ok])
        out_d.append(cd[ok])
        bad, bd = cur[~ok], cd[~ok]
        if not len(bad):
            break
        m01 = 0.5 * (bad[:, 0] + bad[:, 1])
        m12 = 0.5 * (bad[:, 1] + bad[:, 2])
        m20 = 0.5 * (bad[:, 2] + bad[:, 0])
        cur = np.concatenate([np.stack([bad[:, 0], m01, m20], 1), np.stack([m01, bad[:, 1], m12], 1),
                              np.stack([m20, m12, bad[:, 2]], 1), np.stack([m01, m12, m20], 1)])
        cd = np.tile(bd, 4)
    else:
        out_t.append(cur)
        out_d.append(cd)
    return np.concatenate(out_t), np.concatenate(out_d)


def cone_nodes(tris, d, rule):
    """Points w (N,3) and weights (N,) with int_F f dz = sum_k wt_k int_0^1 f(t w_k) t^2 dt."""
    u, v, ww = rule
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    W = a[:, None, :] + u[None, :, None] * (b - a)[:, None, :] + v[None, :, None] * (c - a)[:, None, :]
    wt = (d * area)[:, None] * ww[None, :]
    return W.reshape(-1, 3), wt.ravel()


class Geometry:
    """Clipped Voronoi geometry of a codebook."""

    def __init__(self, C, B=9.0, tol=1e-9):
        C = np.asarray(C, dtype=float)
        self.C, self.B, self.tol = C, B, tol
        K = len(C)
        sq = (C * C).sum(1)
        self.facets = []   # (i, j, n, h, p, E, polytope)
        self.boxfaces = []  # (i, p, E, h, polytope)
        for i in range(K):
            for j in range(i + 1, K):
                diff = C[j] - C[i]
                L = np.linalg.norm(diff)
                n = diff / L
                h = (sq[j] - sq[i]) / (2.0 * L)
                p = h * n
                E = np.linalg.svd(n[None, :])[2][1:].T  # 4x3, orthonormal, E^T n = 0
                ks = [k for k in range(K) if k != i and k != j]
                G = 2.0 * (C[ks] - C[i])
                A = np.concatenate([G @ E, E, -E])
                b = np.concatenate([sq[ks] - sq[i] - G @ p, B - p, B + p])
                poly = polytope(A, b, tol)
                if poly is not None:
                    self.facets.append((i, j, n, h, p, E, L, poly))
        I4 = np.eye(4)
        for i in range(K):
            ks = [k for k in range(K) if k != i]
            G = 2.0 * (C[ks] - C[i])
            for l in range(4):
                others = [m for m in range(4) if m != l]
                E = I4[:, others]
                for sgn in (1.0, -1.0):
                    p = sgn * B * I4[l]
                    A = np.concatenate([G @ E, np.eye(3), -np.eye(3)])
                    b = np.concatenate([sq[ks] - sq[i] - G @ p, np.full(3, B), np.full(3, B)])
                    poly = polytope(A, b, tol)
                    if poly is not None:
                        self.boxfaces.append((i, p, E, B, poly))

    def neighbors(self):
        return [(f[0], f[1]) for f in self.facets]


def _cell_contrib(p, E, h, poly, eta, rule, nt, law=None):
    """Integrals over a 3D polytope F in the hyperplane q = p + E z (|p| = |h|) of
    psi(q) R4(deg psi, |q|^2) for psi = 1, q, q q^T, q |q|^2.
    Returns (c0, c1 (4,), c2 (4,4), c3 (4,))."""
    law = law or GAUSS
    tris, d = refine(poly[0], poly[1], h, eta)
    W, wt = cone_nodes(tris, d, rule)
    r = np.linalg.norm(W, axis=1)
    EW = W @ E.T  # (N, 4) in-plane node directions in R^4
    zt, wtt = nt
    rr = np.maximum(r, 1e-300)
    # Gauss-Legendre panels in t, split where the Gaussian factor starts to decay and (finite D)
    # where q leaves the support |q|^2 <= D.
    cuts = [np.clip(2.0 * max(abs(h), 1.0) / rr, 0.0, 1.0)]
    kn = law.knee(h)
    if kn is not None:
        cuts.append(np.clip(np.sqrt(max(kn, 0.0)) / rr, 0.0, 1.0))
    cuts = np.sort(np.stack(cuts), axis=0)
    edges = [np.zeros_like(r)] + list(cuts) + [np.ones_like(r)]
    c0, c1, c2, c3 = 0.0, np.zeros(4), np.zeros((4, 4)), np.zeros(4)
    for lo, hi in zip(edges[:-1], edges[1:]):
        half = 0.5 * (hi - lo)
        T = 0.5 * (hi + lo)[:, None] + half[:, None] * zt[None, :]   # (N, nt)
        Wt = (wt * half)[:, None] * wtt[None, :] * T * T
        s = h * h + (T * r[:, None]) ** 2
        I = law.R4((0, 1, 2, 3), s)
        c0 += (Wt * I[0]).sum()
        i4 = Wt * I[1]
        c1 += p * i4.sum() + EW.T @ (i4 * T).sum(1)
        i5 = Wt * I[2]
        a0, a1, a2 = i5.sum(), (i5 * T).sum(1), (i5 * T * T).sum(1)
        pe = np.outer(p, EW.T @ a1)
        c2 += a0 * np.outer(p, p) + pe + pe.T + (EW * a2[:, None]).T @ EW
        i6 = Wt * I[3] * s
        c3 += p * i6.sum() + EW.T @ (i6 * T).sum(1)
    return c0, c1, c2, c3


def _facet_moments(poly, h, eta, rule, law=None):
    """In-plane moments of phi restricted to the facet: (mu0, mu1 (3,), mu2 (3,3))."""
    law = law or GAUSS
    tris, d = refine(poly[0], poly[1], 0.0, eta)
    W, wt = cone_nodes(tris, d, rule)
    s = (W * W).sum(1)
    I = law.R3((0, 1, 2), s, h)
    w2, w3, w4 = wt * I[0], wt * I[1], wt * I[2]
    return w2.sum(), W.T @ w3, (W * w4[:, None]).T @ W


def evaluate(C, hessian=True, B=9.0, tol=1e-9, eta=0.5, ntri=8, nt=24, geometry=None, law=None):
    """Return dict with D, cell integrals P (K,), M (K,4), SS (K,4,4) = int x x^T phi,
    T (K,4) = int x |x|^2 phi, grad (K,4), and H (4K x 4K) if requested."""
    C = np.asarray(C, dtype=float)
    K = len(C)
    g = geometry if geometry is not None else Geometry(C, B, tol)
    rule = tri_rule(ntri)
    tnodes = leggauss(nt)  # on [-1, 1]; mapped to each t-panel in _cell_contrib
    P, M, SS, T = np.zeros(K), np.zeros((K, 4)), np.zeros((K, 4, 4)), np.zeros((K, 4))
    for (i, j, n, h, p, E, L, poly) in g.facets:
        c0, c1, c2, c3 = _cell_contrib(p, E, h, poly, eta, rule, tnodes, law)
        # Outward normal of V_i is n (signed distance h); of V_j it is -n (distance -h).
        for cell, sgn in ((i, h), (j, -h)):
            P[cell] += sgn * c0
            M[cell] += sgn * c1
            SS[cell] += sgn * c2
            T[cell] += sgn * c3
    for (i, p, E, h, poly) in g.boxfaces:
        c0, c1, c2, c3 = _cell_contrib(p, E, h, poly, eta, rule, tnodes, law)
        P[i] += h * c0
        M[i] += h * c1
        SS[i] += h * c2
        T[i] += h * c3
    S = np.trace(SS, axis1=1, axis2=2)
    sq = (C * C).sum(1)
    D = 0.25 * (S - 2.0 * (C * M).sum(1) + sq * P).sum()
    grad = 0.5 * (P[:, None] * C - M)
    out = {"D": D, "P": P, "M": M, "S": S, "SS": SS, "T": T, "grad": grad,
           "n_facets": len(g.facets), "n_boxfaces": len(g.boxfaces), "neighbors": g.neighbors(),
           "cheb_radii": [f[7][2] for f in g.facets]}
    if hessian:
        H = np.zeros((4 * K, 4 * K))
        for i in range(K):
            H[4 * i:4 * i + 4, 4 * i:4 * i + 4] += 0.5 * P[i] * np.eye(4)
        fac = []
        for (i, j, n, h, p, E, L, poly) in g.facets:
            mu0, mu1, mu2 = _facet_moments(poly, h, eta, rule, law)
            m = 0.5 * (C[i] + C[j])
            w0 = E.T @ (p - m)
            Y0 = mu0
            Y1 = E @ (w0 * mu0 + mu1)
            Y2 = E @ (np.outer(w0, w0) * mu0 + np.outer(w0, mu1) + np.outer(mu1, w0) + mu2) @ E.T
            a = 0.5 * L
            nn = np.outer(n, n)
            cross = np.outer(Y1, n)
            Aii = Y2 + a * (cross + cross.T) + a * a * Y0 * nn
            Ajj = Y2 - a * (cross + cross.T) + a * a * Y0 * nn
            Aij = Y2 - a * cross + a * cross.T - a * a * Y0 * nn
            si, sj = slice(4 * i, 4 * i + 4), slice(4 * j, 4 * j + 4)
            H[si, si] -= Aii / (2.0 * L)
            H[sj, sj] -= Ajj / (2.0 * L)
            H[si, sj] += Aij / (2.0 * L)
            H[sj, si] += Aij.T / (2.0 * L)
            fac.append({"i": i, "j": j, "mass": float(mu0), "cheb": poly[2]})
        out["H"] = H
        out["facet_masses"] = fac
    return out


def derivative_law(law):
    """Law object whose rho is rho' (derivative of rho with respect to r^2)."""
    if isinstance(law, SphereLaw):
        return SphereLaw(law.D, a=law.a - 1.0, c=-law.a * law.c / law.D)
    return None


def identity_residuals(C, r, rd=None):
    """Exact identities for the Hessian of a quantizer of a radial density phi = rho(|x|^2)
    (no stationarity assumed), with primes denoting cell integrals of rho'(|x|^2):
      translation  sum_j H_ij        = c_i M'_i^T - SS'_i
      scaling      sum_j H_ij c_j    = 5 grad_i + c_i S'_i - T'_i
      rotation     H (A C)           = A grad      for skew A  (zero at a stationary point).
    For the Gaussian rho' = -rho/2, so the primed integrals follow from r; otherwise pass
    rd = evaluate(C, hessian=False, law=derivative_law(law)).
    Returns the maximum absolute residual of each."""
    C = np.asarray(C, dtype=float)
    K = len(C)
    H = r["H"]
    Hb = H.reshape(K, 4, K, 4)
    if rd is None:
        Mp, SSp, Sp, Tp = -0.5 * r["M"], -0.5 * r["SS"], -0.5 * r["S"], -0.5 * r["T"]
    else:
        Mp, SSp, Sp, Tp = rd["M"], rd["SS"], rd["S"], rd["T"]
    trans = Hb.sum(2) - (C[:, :, None] * Mp[:, None, :] - SSp)
    scal = np.einsum("iajb,jb->ia", Hb, C) - (5.0 * r["grad"] + C * Sp[:, None] - Tp)
    rot = 0.0
    for a in range(4):
        for b in range(a + 1, 4):
            A = np.zeros((4, 4))
            A[a, b], A[b, a] = 1.0, -1.0
            res = H @ (C @ A.T).ravel() - (r["grad"] @ A.T).ravel()
            rot = max(rot, np.abs(res).max())
    return {"translation": float(np.abs(trans).max()), "scaling": float(np.abs(scal).max()),
            "rotation": float(rot)}


def rotation_basis(C):
    """Orthonormal basis (4K x 6) of the tangent space of the SO(4) orbit at C."""
    C = np.asarray(C, dtype=float)
    vs = []
    for a in range(4):
        for b in range(a + 1, 4):
            A = np.zeros((4, 4))
            A[a, b], A[b, a] = 1.0, -1.0
            vs.append((C @ A.T).ravel())
    Q, _ = np.linalg.qr(np.array(vs).T)
    return Q
