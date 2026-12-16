"""ctypes wrapper for kern.cpp (built on first use into build/numerics/)."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(__file__).with_name("kern.cpp")
LIB = ROOT / "build" / "numerics" / "libkern.so"
FLAGS = ["-O3", "-march=native", "-mprefer-vector-width=512", "-fopenmp", "-fPIC", "-shared", "-std=c++17", "-Wall"]

_lib = None


def lib():
    global _lib
    if _lib is None:
        if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
            LIB.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["g++", *FLAGS, str(SRC), "-o", str(LIB)], check=True)
        L = ctypes.CDLL(str(LIB))
        P = np.ctypeslib.ndpointer
        L.lloyd_stats.argtypes = [P(np.float32, flags="C"), ctypes.c_int64, ctypes.c_int64,
                                  P(np.float64, flags="C"), ctypes.c_int, P(np.int64, flags="C"),
                                  P(np.float64, flags="C"), P(np.float64, flags="C"), ctypes.c_int]
        L.fresh_eval.argtypes = [ctypes.c_uint64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
                                 P(np.float64, flags="C"), ctypes.c_int, ctypes.c_int,
                                 P(np.float64, flags="C"), ctypes.c_int]
        L.ray_eval.argtypes = [ctypes.c_uint64, ctypes.c_int64, ctypes.c_int64, P(np.float64, flags="C"),
                               ctypes.c_int, ctypes.c_int, P(np.float64, flags="C"), ctypes.c_int]
        _lib = L
    return _lib


def soa(X):
    """(n, 4) array -> contiguous float32 SoA buffer of length 4n."""
    return np.ascontiguousarray(np.asarray(X, dtype=np.float32).T).ravel()


class Sample:
    """Stored float32 SoA sample for repeated Lloyd passes."""

    def __init__(self, X, chunk=1 << 16):
        self.n = len(X)
        self.buf = soa(X)
        self.chunk = chunk
        self.nchunks = (self.n + chunk - 1) // chunk

    def stats(self, C, nthreads=1):
        """Return counts (K,), sums (K, 4), sse (float) for codebook C."""
        C = np.ascontiguousarray(C, dtype=np.float64)
        K = len(C)
        cnt = np.zeros(self.nchunks * K, dtype=np.int64)
        sm = np.zeros(self.nchunks * K * 4)
        sse = np.zeros(self.nchunks)
        lib().lloyd_stats(self.buf, self.n, self.chunk, C.ravel(), K, cnt, sm, sse, nthreads)
        return (cnt.reshape(self.nchunks, K).sum(0), sm.reshape(self.nchunks, K, 4).sum(0),
                float(sse.sum()))


def fresh_eval(books, seed, nchunks, chunk=1 << 16, D=0, nthreads=24):
    """Per-chunk mean squared error per dimension, shape (nchunks, nb), on fresh points."""
    B = np.ascontiguousarray(np.asarray(books, dtype=np.float64))
    nb, K, _ = B.shape
    out = np.zeros(nchunks * nb)
    lib().fresh_eval(int(seed), nchunks, chunk, int(D), B.ravel(), nb, K, out, nthreads)
    return out.reshape(nchunks, nb) / (4.0 * chunk)


def ray_eval(C, seed, nchunks, chunk=1 << 14, second=False, nthreads=24):
    """Ray estimator (Gaussian source). Returns per-chunk arrays:
    d (nchunks,) chunk mean of d(V), P (nchunks, K), M (nchunks, K, 4), S (nchunks, K, 10)."""
    C = np.ascontiguousarray(C, dtype=np.float64)
    K = len(C)
    row = 2 + K + 4 * K + (10 * K if second else 0)
    out = np.zeros(nchunks * row)
    lib().ray_eval(int(seed), nchunks, chunk, C.ravel(), K, int(second), out, nthreads)
    out = out.reshape(nchunks, row) / chunk
    res = {"d": out[:, 0], "d2": out[:, 1], "P": out[:, 2:2 + K],
           "M": out[:, 2 + K:2 + 5 * K].reshape(nchunks, K, 4)}
    if second:
        res["S"] = out[:, 2 + 5 * K:].reshape(nchunks, K, 10)
    return res
