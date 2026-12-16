"""Independent RQMC check of the finite-D gain (D-specific radii versus C16-Gaussian-v1)
on the exact block marginal.

Points: 5-dimensional scrambled Sobol; four inverse-normal coordinates give the direction
G/|G|, the fifth gives s = F^{-1}_{Beta(2,(D-4)/2)}(u), and X = sqrt(D s) G/|G|.
Assignment is exhaustive over the 16 codewords. Differences are paired; the unit is a
scramble. The D-specific radii are read from results/numerics/radii_finite_dim.json; writes
results/numerics/radii_rqmc_D<D>.json.

Usage: python experiments/numerics/radii/crosscheck_rqmc_dim.py D [scrambles] [log2_points] [workers]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.stats import qmc, norm, beta, t as student_t

P = Path(__file__).resolve().parent
RESULTS = P.parents[2] / 'results' / 'numerics'
sys.path.insert(0, str(P.parents[2]))
from c16.codebooks import c16  # noqa: E402

CHUNK = 1 << 20

SEED_ROOT = 20261108


def ci(x):
    x = np.asarray(x); n = len(x); se = x.std(ddof=1) / np.sqrt(n)
    h = student_t.ppf(0.975, n - 1) * se
    return dict(mean=float(x.mean()), se=float(se), ci95=[float(x.mean() - h), float(x.mean() + h)])


def configs(D):
    row = next(r for r in json.loads((RESULTS / 'radii_finite_dim.json').read_text())['dims'] if r['D'] == D)
    e = row['evaluations']
    return {k: (e[k]['rho'], e[k]['gamma']) for k in ('D_specific', 'gaussian_v1')}, \
        {k: e[k]['mse_order256'] for k in ('D_specific', 'gaussian_v1')}


def one_scramble(args):
    index, m, D, cfg = args
    seed = np.random.SeedSequence([SEED_ROOT, D]).spawn(index + 1)[index]
    engine = qmc.Sobol(5, scramble=True, bits=30, seed=np.random.default_rng(seed))
    books = {k: c16(*v) for k, v in cfg.items()}
    sums = {k: 0.0 for k in books}
    n = 1 << m
    for _ in range(max(n // CHUNK, 1)):
        U = engine.random(min(CHUNK, n)) + 2.0 ** -31
        G = norm.ppf(U[:, :4])
        r = np.sqrt(D * beta.ppf(U[:, 4], 2.0, (D - 4) / 2.0))
        X = G * (r / np.linalg.norm(G, axis=1))[:, None]
        x2 = np.sum(X * X, axis=1)
        for k, C in books.items():
            s = (2.0 * X @ C.T - np.sum(C * C, axis=1)).max(axis=1)
            sums[k] += np.sum(x2 - s)
    return dict(scramble=index, mse={k: v / (4 * n) for k, v in sums.items()})


def main():
    D = int(sys.argv[1])
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    m = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    cfg, det = configs(D)
    begin = time.time()
    with Pool(workers) as pool:
        rows = pool.map(one_scramble, [(i, m, D, cfg) for i in range(R)])
    get = lambda k: np.array([r['mse'][k] for r in rows])
    summary = {k: ci(get(k)) for k in cfg}
    summary['gaussian_v1_minus_D_specific'] = ci(get('gaussian_v1') - get('D_specific'))
    deterministic = dict(det, gaussian_v1_minus_D_specific=det['gaussian_v1'] - det['D_specific'])
    out = dict(D=D, configs=cfg, scrambles=R, points_per_scramble=1 << m, seed_root=[SEED_ROOT, D],
               summary=summary, deterministic_order256=deterministic, per_scramble=rows, seconds=time.time() - begin)
    (RESULTS / f'radii_rqmc_D{D}.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(summary=summary, deterministic=deterministic, seconds=out['seconds']), indent=2))


if __name__ == '__main__':
    main()
