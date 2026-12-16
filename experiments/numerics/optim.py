"""Local optimizers: gauge-fixed, over-relaxed Lloyd on a stored sample, Newton on the
exact population objective, and invariant fingerprints / clustering of configurations."""

import numpy as np

from c16.align import align


def rot_tangent(C):
    """(4K x 6) matrix whose columns A C (A a basis of skew 4x4 matrices) span the tangent
    space of the SO(4) orbit at C."""
    vs = []
    for a in range(4):
        for b in range(a + 1, 4):
            A = np.zeros((4, 4))
            A[a, b], A[b, a] = 1.0, -1.0
            vs.append((C @ A.T).ravel())
    return np.array(vs).T


def lloyd_gauge(S, C0, rng, max_pass=3000, tol=1e-8, omega=1.8, nthreads=1):
    """Gauge-fixed, over-relaxed Lloyd on sample S.

    A sample objective is not rotation invariant, so plain Lloyd drifts slowly along the
    (population-flat) SO(4) orbit, fitting sample anisotropy. Here each Lloyd displacement d
    is replaced by its W-orthogonal projection d_perp onto the complement of the rotation
    tangent space (W = diag(cell counts)), which minimizes the fixed-assignment quadratic
    model on that complement, so f(x + d_perp) <= f(x). The step x + w d_perp uses an adaptive
    over-relaxation w <= omega; a step that increases the sample objective or empties a cell is
    replaced by x + d_perp (w reset to 1). Empty cells are re-seeded at random sample points.
    Stops when max |d_perp| < tol ('converged') or after max_pass assignment passes ('capped').

    Returns dict(C, f, passes, capped, reseeds, backtracks, max_dperp, max_d)."""
    K = len(C0)
    n = S.n
    x = np.array(C0, dtype=float)
    cnt, sm, sse = S.stats(x, nthreads)
    f = sse / (4.0 * n)
    passes, reseeds, back = 1, 0, 0
    w = 1.0
    capped = True
    dmax = dpmax = np.nan
    while passes < max_pass:
        empty = cnt == 0
        if empty.any():
            reseeds += int(empty.sum())
            idx = rng.integers(0, n, int(empty.sum()))
            x[empty] = S.buf.reshape(4, n)[:, idx].T.astype(float)
            cnt, sm, sse = S.stats(x, nthreads)
            f = sse / (4.0 * n)
            passes += 1
            w = 1.0
            continue
        d = (sm / cnt[:, None] - x).ravel()
        T = rot_tangent(x)
        Wd = np.repeat(cnt.astype(float), 4)
        WT = T * Wd[:, None]
        coef = np.linalg.lstsq(T.T @ WT, WT.T @ d, rcond=None)[0]
        dp = d - T @ coef
        dmax, dpmax = np.abs(d).max(), np.abs(dp).max()
        if dpmax < tol:
            capped = False
            break
        cand = x + (w * dp).reshape(K, 4)
        c2, s2, e2 = S.stats(cand, nthreads)
        passes += 1
        f2 = e2 / (4.0 * n)
        if w > 1.0 and ((c2 == 0).any() or f2 > f):
            back += 1
            w = 1.0
            cand = x + dp.reshape(K, 4)
            c2, s2, e2 = S.stats(cand, nthreads)
            passes += 1
            f2 = e2 / (4.0 * n)
        else:
            w = min(omega, w + 0.1)
        x, cnt, sm, f = cand, c2, s2, f2
    return {"C": x, "f": float(f), "passes": passes, "capped": capped, "reseeds": reseeds,
            "backtracks": back, "max_dperp": float(dpmax), "max_d": float(dmax)}


def fingerprint(C):
    """O(4)- and permutation-invariant: sorted norms and sorted pairwise distances."""
    C = np.asarray(C, dtype=float)
    nr = np.sort(np.linalg.norm(C, axis=1))
    i, j = np.triu_indices(len(C), 1)
    pd = np.sort(np.linalg.norm(C[i] - C[j], axis=1))
    return np.concatenate([nr, pd])


def match(A, B, starts=128, seed=0):
    """Best permutation + orthogonal (det +-1) alignment, no scaling: RMS codeword error."""
    al = align(np.asarray(A), np.asarray(B), starts=starts, seed=seed, proper=False, scale=False)
    return al["rms_codeword_error"], al


def newton_exact(C, evaluate, log=None, max_iter=8, gtol=1e-12, settings=None, trust=0.05):
    """Newton iterations on the exact population objective, restricted to the complement of
    the rotation tangent space, with a step-length cap. Returns (C, history, last result)."""
    from experiments.numerics.exact import rotation_basis
    settings = settings or {}
    hist = []
    for it in range(max_iter):
        r = evaluate(C, hessian=True, **settings)
        g = r["grad"].ravel()
        Q = rotation_basis(C)
        Z = np.linalg.svd(np.eye(C.size) - Q @ Q.T)[0][:, :C.size - 6]
        Hz = Z.T @ r["H"] @ Z
        w, V = np.linalg.eigh(Hz)
        gz = Z.T @ g
        hist.append({"iter": it, "D": float(r["D"]), "max_abs_grad": float(np.abs(g).max()),
                     "min_eig": float(w[0]), "max_eig": float(w[-1])})
        if log:
            log("  newton", hist[-1])
        if np.abs(g).max() < gtol:
            return C, hist, r
        # Newton on positive-curvature modes; gradient step on the others.
        coef = np.where(w > 1e-8, -(V.T @ gz) / np.maximum(w, 1e-8), -(V.T @ gz) / max(w[-1], 1e-3))
        step = Z @ (V @ coef)
        nrm = np.abs(step).max()
        if nrm > trust:
            step *= trust / nrm
        C = C + step.reshape(C.shape)
    r = evaluate(C, hessian=True, **settings)
    g = r["grad"].ravel()
    hist.append({"iter": max_iter, "D": float(r["D"]), "max_abs_grad": float(np.abs(g).max())})
    return C, hist, r
