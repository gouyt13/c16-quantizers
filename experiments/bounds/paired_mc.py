"""Paired Monte Carlo: per-dimension Gaussian MSE of a 16x4 codebook B vs C16 (rotated by Q).

usage: paired_mc.py GRIDFILE ALIGNJSON REPS LOG2N SEED
GRIDFILE: Pages-Printems format (weights, 4 coords, ...; last row = totals) or .npy 16x4.
"""
from pathlib import Path
import sys, json
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c16.codebooks import c16


def mse_per_sample(X, C):
    # squared distance to nearest codeword, per sample (total over 4 coords)
    cn = (C * C).sum(1)
    d = (X * X).sum(1)[:, None] - 2.0 * X @ C.T + cn[None, :]
    return np.maximum(d.min(1), 0.0)


path, ajson, reps, log2n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
if path.endswith('.npy'):
    B = np.load(path)
else:
    G = np.loadtxt(path)
    B = G[:-1, 1:5]
Q = np.array(json.load(open(ajson))['Q'])
C = c16(1.697850, 1.208010) @ Q
ss = np.random.SeedSequence(seed)
chunk = 1 << 21
nchunks = (1 << log2n) // chunk
mb, mc, md = [], [], []
for child in ss.spawn(reps):
    rng = np.random.default_rng(child)
    sb = sc = 0.0
    n = 0
    for _ in range(nchunks):
        X = rng.standard_normal((chunk, 4))
        eb = mse_per_sample(X, B)
        ec = mse_per_sample(X, C)
        sb += eb.sum(); sc += ec.sum(); n += chunk
    mb.append(sb / n / 4); mc.append(sc / n / 4); md.append((sb - sc) / n / 4)
mb, mc, md = map(np.array, (mb, mc, md))
from scipy import stats
t = stats.t.ppf(0.975, reps - 1)
for name, v in (('grid', mb), ('C16', mc), ('grid-C16', md)):
    print(f'{name}: mean {v.mean():.9e}  95% half-width {t * v.std(ddof=1) / np.sqrt(reps):.3e}')
print('RESULT', json.dumps({name: {'mean': float(v.mean()), 'half_width95': float(t * v.std(ddof=1) / np.sqrt(reps))}
                         for name, v in (('grid', mb), ('C16', mc), ('grid_minus_C16', md))}))
