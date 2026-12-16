"""Cap-relaxation lower bound (numerical exploration only).

For any codebook with norms a_1..a_16:
E[||X-Q||^2 | R=r] >= Phi(r;a) = min_{alpha in simplex} sum_i alpha_i (r-a_i)^2 + 2 r a_i K(alpha_i),
K(alpha) = int_{cap of normalized area alpha} (1 - <v,e>) dsigma(v) on S^3.
Hence D*_16 >= (1/4) inf_a E_R Phi(R; a).  Here we only evaluate/minimize numerically.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize, brentq


def radial_rule(npanel=300, order=8, rmax=12.0):
    """Composite Gauss-Legendre rule for E f(R), R ~ chi_4 (density r^3 e^{-r^2/2} / 2) on [0, rmax].
    Phi(r; a) has kinks in r, so a single Gauss rule converges slowly; panels keep the error small."""
    z, w = leggauss(order)
    edges = np.linspace(0, rmax, npanel + 1)
    r = np.concatenate([(lo + hi) / 2 + (hi - lo) / 2 * z for lo, hi in zip(edges[:-1], edges[1:])])
    wt = np.concatenate([(hi - lo) / 2 * w for lo, hi in zip(edges[:-1], edges[1:])])
    return r, wt * r ** 3 * np.exp(-r * r / 2) / 2


rs, wr = radial_rule()


def area(theta):
    return (theta - np.sin(theta) * np.cos(theta)) / np.pi


def Kfun(theta):
    return area(theta) - 2 / (3 * np.pi) * np.sin(theta) ** 3


def phi_r(r, a):
    a = np.asarray(a)
    pos = a > 1e-12
    ap = a[pos]
    nzero = (~pos).sum()

    def th(lam):
        cs = (r * r + ap * ap - lam) / (2 * r * ap)
        return np.arccos(np.clip(cs, -1, 1))

    def tot(lam):
        return area(th(lam)).sum()
    lam_hi = (r + ap.max()) ** 2 + 1 if len(ap) else 0
    if nzero > 0 and tot(r * r) <= 1:
        lam = r * r
        t = th(lam)
        al = area(t)
        rest = 1 - al.sum()
        return np.sum(al * (r - ap) ** 2 + 2 * r * ap * Kfun(t)) + rest * r * r
    lam = brentq(lambda L: tot(L) - 1, 0.0, lam_hi, xtol=1e-13)
    t = th(lam)
    return np.sum(area(t) * (r - ap) ** 2 + 2 * r * ap * Kfun(t))


def bound(a):
    return sum(w * phi_r(r, a) for r, w in zip(rs, wr)) / 4


if __name__ == '__main__':
    C16_norms = [0] + [1.69785] * 6 + [np.sqrt(2) * 1.20801] * 9
    print('cap-relaxed value at C16 norms:', bound(C16_norms))
    for k0 in (0, 1, 2):
        best = None
        for a in np.linspace(1.2, 2.4, 25):
            v = bound([0] * k0 + [a] * (16 - k0))
            if best is None or v < best[0]:
                best = (v, a)
        print(f'{k0} at origin, {16-k0} at common norm: best {best}')
    rng = np.random.default_rng(1)
    results = []
    for s in range(12):
        x0 = np.abs(rng.normal(1.7, 0.6, 16))
        r = minimize(lambda z: bound(np.abs(z)), x0, method='Powell', options=dict(maxiter=20000, xtol=1e-6, ftol=1e-10))
        results.append((r.fun, np.sort(np.abs(r.x))))
        print(f'start {s}: value {r.fun:.6f} norms {np.round(np.sort(np.abs(r.x)), 3)}', flush=True)
    print('best relaxed lower-bound value found (numerical):', min(r[0] for r in results))
