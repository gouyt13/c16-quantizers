from pathlib import Path
import sys, json
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c16.codebooks import c16, RSLM1
from c16.align import align

G = np.loadtxt(sys.argv[1])
w, B = G[:-1, 0], G[:-1, 1:5]
print('sum weights', w.sum(), 'stated total distortion', G[-1, 5], 'per dim', G[-1, 5] / 4)
print('check sum w*local', (w * G[:-1, 5]).sum())
nrm = np.linalg.norm(B, axis=1)
order = np.argsort(nrm)
print('norms sorted', np.round(nrm[order], 4))
print('weights sorted by norm', np.round(w[order], 5))
print('weighted mean of codewords', (w[:, None] * B).sum(0))
C = c16(1.697850, 1.208010)
res = align(B, C, starts=256, seed=1)
print({k: v for k, v in res.items() if k not in ('Q', 'perm')})
nz = order[1:]
U = B[nz] / nrm[nz, None]
Gm = U @ U.T
vals = np.sort(Gm[np.triu_indices(15, 1)])
print('inner products rounded to 2 decimals:', np.unique(np.round(vals, 2), return_counts=True))
json.dump({'perm': res['perm'], 'Q': res['Q'], 'scale': res['scale']}, open(sys.argv[2], 'w'))
print('RESULT', json.dumps({**{k: v for k, v in res.items() if k not in ('Q', 'perm')},
                         'stated_distortion_per_dim': G[-1, 5] / 4, 'norms_sorted': nrm[order].tolist()}))
