"""Multi-start Lloyd search for K-point quantizers of N(0, I_p) on the GPU (exploratory).

For each (p, K) the program runs many Lloyd iterations from k-means++ starts on a fixed set of
Gaussian training samples, keeps the best codebooks, and evaluates them on fresh samples. The
results are numerical observations (Monte Carlo), not certified values.

Usage (environment with CUDA PyTorch):
    python lloyd_gpu.py --p 2 --K 64 --restarts 64 --out ../../../results/numerics/gpu_search
Writes <out>/lloyd_p{p}_K{K}.npz (best codebooks, train/test distortion) and appends one row per
run to <out>/lloyd.csv; the run's metadata goes to <out>/lloyd_p{p}_K{K}.meta.json.
"""
import argparse
import csv
import datetime
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ELEMS = 1 << 27          # elements of the (B, m, K) distance tensor per GPU chunk


def gaussian_chunks(n, p, seed, device, chunk=1 << 20):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    done = 0
    while done < n:
        m = min(chunk, n - done)
        yield torch.randn(m, p, generator=g, device=device, dtype=torch.float32)
        done += m


def assign(X, C):
    """Nearest codeword for each row of X (chunk) and each codebook of C (B, K, p).
    Returns (idx (B, m), dist (B, m)) with dist the squared distance."""
    c2 = (C * C).sum(-1)                                   # (B, K)
    G = torch.einsum("mp,bkp->bmk", X, C)                  # (B, m, K)
    D = c2[:, None, :] - 2 * G
    val, idx = D.min(-1)
    return idx, val + (X * X).sum(-1)[None, :]


def kmeanspp(X, K, B, gen):
    """B independent k-means++ seedings from the sample matrix X (n, p)."""
    n = X.shape[0]
    out = []
    for _ in range(B):
        first = torch.randint(n, (1,), generator=gen, device=X.device)
        C = X[first]
        dmin = ((X - C[0]) ** 2).sum(-1)
        for _ in range(K - 1):
            j = torch.multinomial(dmin / dmin.sum(), 1, generator=gen)
            C = torch.cat([C, X[j]], 0)
            dmin = torch.minimum(dmin, ((X - X[j]) ** 2).sum(-1))
        out.append(C)
    return torch.stack(out)                                # (B, K, p)


def lloyd(C, n_train, seed, iters, tol, device):
    """Batched Lloyd on the same training samples for every codebook in C (B, K, p)."""
    B, K, p = C.shape
    hist = []
    for it in range(iters):
        sums = torch.zeros(B, K, p, dtype=torch.float64, device=device)
        cnt = torch.zeros(B, K, dtype=torch.float64, device=device)
        tot = torch.zeros(B, dtype=torch.float64, device=device)
        for X in gaussian_chunks(n_train, p, seed, device, max(1 << 12, ELEMS // (B * K))):
            idx, dist = assign(X, C)
            tot += dist.double().sum(-1)
            cnt.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float64))
            Xd = X.double()
            for b in range(B):
                sums[b].index_add_(0, idx[b], Xd)
        D = (tot / n_train / p).cpu().numpy()
        nz = cnt > 0
        newC = torch.where(nz[..., None], sums / cnt.clamp(min=1)[..., None], C.double()).float()
        C = newC
        hist.append(D)
        if it > 5 and np.all((hist[-2] - D) <= tol * D):
            break
    return C, hist[-1], it + 1


def evaluate(C, n_test, seed, device):
    B, K, p = C.shape
    tot = torch.zeros(B, dtype=torch.float64, device=device)
    tot2 = torch.zeros(B, dtype=torch.float64, device=device)
    for X in gaussian_chunks(n_test, p, seed, device, max(1 << 12, ELEMS // (B * K))):
        _, dist = assign(X, C)
        d = dist.double()
        tot += d.sum(-1)
        tot2 += (d * d).sum(-1)
    mean = tot / n_test
    var = tot2 / n_test - mean ** 2
    return (mean / p).cpu().numpy(), (var.sqrt() / math.sqrt(n_test) / p).cpu().numpy()


def git_revision():
    try:
        here = Path(__file__).resolve().parent
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", str(here)], cwd=here,
                                    capture_output=True, text=True).stdout.strip())
        return rev, dirty
    except Exception as e:
        return f"unavailable: {e}", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--restarts", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8, help="codebooks per Lloyd batch")
    ap.add_argument("--n-train", type=int, default=0, help="default: max(2^22, 2^14 K)")
    ap.add_argument("--n-test", type=int, default=1 << 26)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--keep", type=int, default=4, help="best codebooks to store")
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = torch.device("cuda")
    p, K = a.p, a.K
    n_train = a.n_train or max(1 << 22, (1 << 14) * K)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gen = torch.Generator(device=device)
    gen.manual_seed(a.seed + 7)
    seed_sub = next(gaussian_chunks(min(n_train, max(50 * K, 1 << 16)), p, a.seed + 1, device))
    books, train = [], []
    done = 0
    while done < a.restarts:
        B = min(a.batch, a.restarts - done)
        C0 = kmeanspp(seed_sub, K, B, gen)
        C, D, its = lloyd(C0, n_train, a.seed + 2, a.iters, a.tol, device)
        books.append(C.cpu().numpy())
        train.append(D)
        done += B
        print(f"p={p} K={K} restarts {done}/{a.restarts} best train {np.min(np.concatenate(train)):.7f} "
              f"its {its} {time.time() - t0:.0f}s", flush=True)
    books = np.concatenate(books)
    train = np.concatenate(train)
    order = np.argsort(train)[: a.keep]
    best = torch.tensor(books[order], device=device)
    test, se = evaluate(best, a.n_test, a.seed + 3, device)
    R = math.log2(K) / p
    np.savez(out / f"lloyd_p{p}_K{K}.npz", codebooks=books[order], train=train[order], test=test, se=se,
             all_train=train)
    row = dict(p=p, K=K, rate=R, restarts=a.restarts, n_train=n_train, n_test=a.n_test,
               best_train=float(train[order[0]]), best_test=float(test[0]), se=float(se[0]),
               gap_db=10 * math.log10(test[0] / 2 ** (-2 * R)), distinct_train_values=int(len(np.unique(np.round(train, 5)))),
               seconds=round(time.time() - t0, 1))
    csv_path = out / "lloyd.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    rev, dirty = git_revision()
    meta = dict(argv=sys.argv, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                python=sys.version.split()[0], torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                platform=platform.platform(), git_revision=rev, git_dirty=dirty,
                protocol="k-means++ starts on a subsample; batched Lloyd on fixed float32 Gaussian training "
                         "samples; best codebooks re-evaluated on fresh samples; Monte Carlo, not certified")
    (out / f"lloyd_p{p}_K{K}.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
