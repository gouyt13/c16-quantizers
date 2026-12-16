"""C16-family radii for the exact finite-D block marginal, and the loss of the
dimension-independent Gaussian choice.

For each D: nine L-BFGS-B starts at order 24, stationarity solves (hybr) at single-panel
orders 96..256 and a two-panel order-128 rule, a numerical shell Hessian, and same-rule
(order 256) evaluations of the D-specific solution, its six-decimal rounding and the
C16-Gaussian-v1 radii.

Writes results/numerics/radii_finite_dim.json. Usage: python experiments/numerics/radii/finite_dim.py [workers]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json, platform, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, scipy
from scipy.optimize import minimize, root
from population import SQRT2
from population_dim import PopulationD

P = Path(__file__).resolve().parent
RESULTS = P.parents[2] / 'results' / 'numerics'
DIMS = [16, 64, 128, 200, 256, 768, 1536, None]
V1 = (1.697850, 1.208010)
GAUSS_START = [1.6978502236580286, 1.7083836439860502]  # order-256 Gaussian solution (shell radii)


def shell(rho, gamma):
    return np.array([rho, SQRT2 * gamma])


def stationary(f, start):
    r = root(lambda x: f(x)[1], start, method='hybr', options={'xtol': 1e-9, 'maxfev': 60})
    v, g = f(r.x)
    return dict(shell_radii=r.x.tolist(), rho=float(r.x[0]), gamma=float(r.x[1] / SQRT2), mse=float(v),
                gradient=g.tolist(), success=bool(r.success), evaluations=int(r.nfev))


def run(D):
    begin = time.time(); out = dict(D=D)
    f = PopulationD(24, D)
    coarse = []
    for a in [1., 1.7, 2.5]:
        for b in [1., 1.7, 2.5]:
            r = minimize(f, [a, b], jac=True, method='L-BFGS-B', bounds=[(.25, 4), (.25, 4)],
                         options={'gtol': 1e-10, 'ftol': 1e-15, 'maxiter': 200, 'maxls': 40})
            coarse.append(dict(start=[a, b], shell_radii=r.x.tolist(), mse=float(r.fun), message=str(r.message)))
    out['coarse'] = coarse
    start = min(coarse, key=lambda c: c['mse'])['shell_radii']
    ladder = []
    for n in [96, 128, 192, 256]:
        row = stationary(PopulationD(n, D), start); row.update(order=n, panels=1)
        ladder.append(row); start = row['shell_radii']
        print(D, json.dumps(row), flush=True)
    comp = stationary(PopulationD(128, D, panels=2), start); comp.update(order=128, panels=2)
    ladder.append(comp); print(D, json.dumps(comp), flush=True)
    out['ladder'] = ladder
    best = np.array(ladder[3]['shell_radii'])
    f128 = PopulationD(128, D); h = 1e-4
    H = np.column_stack([(f128(best + np.eye(2)[i] * h)[1] - f128(best - np.eye(2)[i] * h)[1]) / (2 * h) for i in range(2)])
    out['shell_hessian_eigenvalues'] = np.linalg.eigvalsh((H + H.T) / 2).tolist()
    rho6, gam6 = np.round([ladder[3]['rho'], ladder[3]['gamma']], 6)
    f256 = PopulationD(256, D); fc = PopulationD(128, D, panels=2)
    configs = {'D_specific': best, 'D_specific_rounded6': shell(rho6, gam6),
               'gaussian_v1': shell(*V1)}
    ev = {}
    for k, ab in configs.items():
        v, g = f256(ab); vc, _ = fc(ab)
        ev[k] = dict(rho=float(ab[0]), gamma=float(ab[1] / SQRT2), mse_order256=float(v),
                     mse_composite128=float(vc), shell_gradient_order256=g.tolist())
    out['evaluations'] = ev
    out['gain_D_specific_vs_v1'] = ev['gaussian_v1']['mse_order256'] - ev['D_specific']['mse_order256']
    out['seconds'] = time.time() - begin
    return out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    with Pool(workers) as pool:
        rows = pool.map(run, DIMS, chunksize=1)
    data = dict(dims=rows, protocol=dict(source='exact marginal of 4 coordinates of sqrt(D) x uniform unit vector in R^D (D=None: N(0,I4))',
                                         radial='analytic incomplete-beta tails (population_dim.py)',
                                         v1=V1),
                environment=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform()))
    (RESULTS / 'radii_finite_dim.json').write_text(json.dumps(data, indent=2) + '\n')
    for r in rows:
        e = r['evaluations']
        print(f"D={r['D']}: rho={r['ladder'][3]['rho']:.7f} gamma={r['ladder'][3]['gamma']:.7f} "
              f"mse_D={e['D_specific']['mse_order256']:.12f} mse_v1={e['gaussian_v1']['mse_order256']:.12f} "
              f"gain={r['gain_D_specific_vs_v1']:.3e}")


if __name__ == '__main__':
    main()
