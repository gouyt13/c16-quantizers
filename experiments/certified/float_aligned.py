"""Floating-point references for the two G-invariant families (not rigorous).

family 'c16'     : {0} u {(a u_j,0),(0,a u_j)} u {(-b/sqrt2)(u_j,u_k)}
family 'aligned' : {0} u {(a u_j,0),(0,a u_j)} u {(+b/sqrt2)(u_j,u_k)}
D_mc: explicit 16-codeword nearest-neighbour Monte Carlo (independent of any folding).
D_quad: folded-angle tensor Gauss-Legendre (psi split at the axis switch) with the analytic
chi_4 radial gain; slow algebraic convergence where regime surfaces cross the grid.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erfc

S2 = np.sqrt(2.0)
U = np.array([[1.0, 0.0], [-0.5, np.sqrt(3) / 2], [-0.5, -np.sqrt(3) / 2]])


def codebook(a, b, family):
    sgn = -1.0 if family == 'c16' else 1.0
    C = [np.zeros(4)]
    C += [np.r_[a * u, 0, 0] for u in U] + [np.r_[0, 0, a * u] for u in U]
    C += [sgn * b / S2 * np.r_[u, w] for u in U for w in U]
    return np.array(C)


def D_mc(a, b, family, n=2 ** 22, reps=8, seed=20261106):
    C = codebook(a, b, family)
    c2 = (C * C).sum(1)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        X = rng.standard_normal((n, 4))
        s = 2 * X @ C.T - c2
        vals.append(((X * X).sum(1) - s.max(1)).mean() / 4)
    v = np.array(vals)
    return v.mean(), v.std(ddof=1) / np.sqrt(reps)


def Psi(t):
    return 0.75 * np.sqrt(2 * np.pi) * erfc(t / S2) + 0.5 * t * np.exp(-t * t / 2)


def gain(a, b, hA, hP):
    """E max(0, 2 a hA R - a^2, 2 b hP R - b^2) for R ~ chi_4."""
    sA, sP = 2 * a * hA, 2 * b * hP
    RA, RP = a / (2 * hA), b / (2 * hP)
    out = np.where(RA <= RP, sA * Psi(RA), sP * Psi(RP))
    ds = sP - sA
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (b * b - a * a) / ds
        extraA = np.where((RA <= RP) & (ds > 0), ds * Psi(np.where(ds > 0, r, 0)), 0.0)
        r2 = (a * a - b * b) / (-ds)
        extraP = np.where((RA > RP) & (ds < 0), -ds * Psi(np.where(ds < 0, r2, 0)), 0.0)
    return out + extraA + extraP


def D_quad(a, b, family, n=200):
    z, w = leggauss(n)
    th = (z + 1) * np.pi / 6
    wt = w * np.pi / 6
    T1, T2 = np.meshgrid(th, th, indexing='ij')
    W12 = np.outer(wt, wt)
    c1, c2 = np.cos(np.pi / 3 - T1), np.cos(np.pi / 3 - T2)
    d1, d2 = (np.cos(T1), np.cos(T2)) if family == 'c16' else (c1, c2)
    sw = np.arctan(c1 / c2)
    tot = 0.0
    for lo, hi in ((np.zeros_like(sw), sw), (sw, np.full_like(sw, np.pi / 2))):
        for zi, wi in zip(z, w):
            psi = (lo + hi) / 2 + zi * (hi - lo) / 2
            ca, sa = np.cos(psi), np.sin(psi)
            hA = np.maximum(ca * c1, sa * c2)
            hP = (ca * d1 + sa * d2) / S2
            tot += np.sum(W12 * wi * (hi - lo) / 2 * np.sin(2 * psi) * gain(a, b, hA, hP))
    return 1 - tot / 4 * (3 / np.pi) ** 2


def _tails(t):
    """Pr(R >= t) and E[R; R >= t] for R ~ chi_4 (t may be +inf)."""
    t = np.asarray(t, float)
    fin = np.isfinite(t)
    tt = np.where(fin, t, 0.0)
    pr = np.where(fin, np.exp(-tt * tt / 2) * (1 + tt * tt / 2), 0.0)
    er = np.where(fin, Psi(tt) + tt * pr, 0.0)                      # Psi(t) = E(R - t)_+
    return pr, er


def gain_grad(a, b, hA, hP):
    """(d/da, d/db) of gain(a, b, hA, hP): E[(2 hA R - 2a) 1{axis wins}], E[(2 hP R - 2b) 1{product wins}]."""
    sA, sP = 2 * a * hA, 2 * b * hP
    RA, RP = a / (2 * hA), b / (2 * hP)
    ds = sP - sA
    inf = np.full_like(RA, np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        cross = np.where(ds != 0, (b * b - a * a) / ds, np.inf)       # radius where the two scores meet
    first_A = RA <= RP
    # axis range [A0, A1) and product range [P0, P1)
    A0 = np.where(first_A, RA, np.where(ds < 0, cross, inf))
    A1 = np.where(first_A, np.where(ds > 0, cross, inf), inf)
    P0 = np.where(first_A, np.where(ds > 0, cross, inf), RP)
    P1 = np.where(first_A, inf, np.where(ds < 0, cross, inf))
    pa0, ea0 = _tails(A0); pa1, ea1 = _tails(A1)
    pp0, ep0 = _tails(P0); pp1, ep1 = _tails(P1)
    ga = 2 * hA * (ea0 - ea1) - 2 * a * (pa0 - pa1)
    gb = 2 * hP * (ep0 - ep1) - 2 * b * (pp0 - pp1)
    return ga, gb


def DG_quad(a, b, n=200):
    """Distortion and gradient of the aligned family, with the psi integral split at the axis switch
    and where h_P / h_A equals a / b or b / a, so that the integrand is smooth on every piece."""
    z, w = leggauss(n)
    th = (z + 1) * np.pi / 6
    wt = w * np.pi / 6
    T1, T2 = np.meshgrid(th, th, indexing='ij')
    W12 = np.outer(wt, wt)
    c1, c2 = np.cos(np.pi / 3 - T1), np.cos(np.pi / 3 - T2)
    sw = np.arctan(c1 / c2)
    tot, ga, gb = 0.0, 0.0, 0.0
    # half 1: psi in [0, sw], hA = cos(psi) c1, kappa = (1 + tan(psi) c2 / c1) / sqrt2
    # half 2: psi in [sw, pi/2], hA = sin(psi) c2, kappa = (cot(psi) c1 / c2 + 1) / sqrt2
    cuts1 = [np.zeros_like(sw), sw]
    cuts2 = [sw, np.full_like(sw, np.pi / 2)]
    for kap in (a / b, b / a):
        u = S2 * kap - 1
        p1 = np.arctan(np.clip(u, 0, None) * c1 / c2)                 # tan(psi) = u c1 / c2
        cuts1.append(np.clip(p1, 0, sw))
        p2 = np.arctan2(c1, np.clip(u, 1e-300, None) * c2)            # cot(psi) = u c2 / c1
        cuts2.append(np.clip(p2, sw, np.pi / 2))
    for cuts in (cuts1, cuts2):
        C = np.sort(np.stack(cuts), axis=0)
        for k in range(C.shape[0] - 1):
            lo, hi = C[k], C[k + 1]
            for zi, wi in zip(z, w):
                psi = (lo + hi) / 2 + zi * (hi - lo) / 2
                ca, sa = np.cos(psi), np.sin(psi)
                hA = np.maximum(ca * c1, sa * c2)
                hP = (ca * c1 + sa * c2) / S2
                wgt = W12 * wi * (hi - lo) / 2 * np.sin(2 * psi)
                tot += np.sum(wgt * gain(a, b, hA, hP))
                g1, g2 = gain_grad(a, b, hA, hP)
                ga += np.sum(wgt * g1); gb += np.sum(wgt * g2)
    f = (3 / np.pi) ** 2 / 4
    return 1 - tot * f, (-ga * f, -gb * f)


if __name__ == '__main__':
    for fam in ('c16', 'aligned'):
        for a, b in ((1.69785, 1.7083841254823229), (1.2, 2.0), (2.0, 1.2)):
            print(fam, a, b, 'quad', D_quad(a, b, fam), 'mc', D_mc(a, b, fam, n=2 ** 20, reps=4))
