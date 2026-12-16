// Numerical kernels for analysis/numerics (loaded through ctypes by kern.py).
//
// * lloyd_stats : nearest-codeword assignment on a stored float32 sample (SoA layout),
//                 per-chunk counts, coordinate sums and squared errors.
// * fresh_eval  : fresh i.i.d. points (Gaussian, or the exact scaled 4-coordinate marginal of
//                 a uniform unit vector in R^D), paired squared errors of several codebooks.
// * ray_eval    : X = R V with V uniform on S^3 and R ~ chi_4; for every direction the upper
//                 envelope of the scores 2 t V.c_k - |c_k|^2 is integrated analytically in t,
//                 giving per-chunk sums of the distortion, cell masses, first and (optionally)
//                 second cell moments.
//
// Randomness is a per-chunk xoshiro256** stream seeded by splitmix64(seed, chunk index), so
// results do not depend on the number of threads. Every function writes per-chunk partial
// sums; reductions happen in Python in a fixed order.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

namespace {

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct Rng {
    uint64_t s[4];
    bool has_spare = false;
    double spare = 0.0;
    Rng(uint64_t seed, uint64_t stream) {
        uint64_t x = seed ^ (0xD1B54A32D192ED03ull * (stream + 1));
        for (int i = 0; i < 4; i++) s[i] = splitmix64(x);
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next() {
        const uint64_t r = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    inline double uniform() { return ((next() >> 11) + 0.5) * 0x1.0p-53; }  // (0, 1)
    inline double normal() {
        if (has_spare) { has_spare = false; return spare; }
        double u1 = uniform(), u2 = uniform();
        double r = std::sqrt(-2.0 * std::log(u1));
        double th = 6.283185307179586 * u2;
        spare = r * std::sin(th);
        has_spare = true;
        return r * std::cos(th);
    }
    // Marsaglia-Tsang, shape alpha >= 1, unit scale.
    inline double gamma(double alpha) {
        const double d = alpha - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
        for (;;) {
            double x = normal(), v = 1.0 + c * x;
            if (v <= 0.0) continue;
            v = v * v * v;
            double u = uniform();
            if (std::log(u) < 0.5 * x * x + d - d * v + d * std::log(v)) return d * v;
        }
    }
};

// Draw one 4D point: Gaussian (D == 0), radius 2 sphere (D == 4), or the scaled marginal.
inline void draw_point(Rng& g, int D, double* x) {
    for (int l = 0; l < 4; l++) x[l] = g.normal();
    if (D == 0) return;
    double g2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    double rest = (D > 4) ? 2.0 * g.gamma(0.5 * (D - 4)) : 0.0;  // chi^2_{D-4}
    double s = std::sqrt((double)D / (g2 + rest));
    for (int l = 0; l < 4; l++) x[l] *= s;
}

inline double best_score(const double* x, const double* C, const double* cc, int K, int* arg) {
    double best = -INFINITY;
    int bi = 0;
    for (int k = 0; k < K; k++) {
        const double* c = C + 4 * k;
        double s = 2.0 * (x[0] * c[0] + x[1] * c[1] + x[2] * c[2] + x[3] * c[3]) - cc[k];
        if (s > best) { best = s; bi = k; }
    }
    *arg = bi;
    return best;
}

}  // namespace

extern "C" {

// X: float32 SoA, X[l * n + i] is coordinate l of point i. Chunk c covers points
// [c * chunk, min(n, (c + 1) * chunk)). Output per chunk: counts (K), sums (K x 4), sse (1).
void lloyd_stats(const float* X, int64_t n, int64_t chunk, const double* C, int K,
                 int64_t* counts, double* sums, double* sse, int nthreads) {
    double cc[64];
    for (int k = 0; k < K; k++)
        cc[k] = C[4 * k] * C[4 * k] + C[4 * k + 1] * C[4 * k + 1] + C[4 * k + 2] * C[4 * k + 2] +
                C[4 * k + 3] * C[4 * k + 3];
    const int64_t nchunks = (n + chunk - 1) / chunk;
    const float *X0 = X, *X1 = X + n, *X2 = X + 2 * n, *X3 = X + 3 * n;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int64_t c = 0; c < nchunks; c++) {
        int64_t lo = c * chunk, hi = lo + chunk < n ? lo + chunk : n;
        int64_t* cnt = counts + c * K;
        double* sm = sums + c * 4 * K;
        int64_t acnt[4][64];
        double asum[4][256];
        std::memset(acnt, 0, sizeof(acnt));
        std::memset(asum, 0, sizeof(asum));
        double e = 0.0;
        const int BL = 256;
        double best[BL];
        int arg[BL];
        for (int64_t b0 = lo; b0 < hi; b0 += BL) {
            int m = (int)((hi - b0) < BL ? (hi - b0) : BL);
            {
                const double c0 = 2 * C[0], c1 = 2 * C[1], c2 = 2 * C[2], c3 = 2 * C[3], q = cc[0];
                for (int t = 0; t < m; t++) {
                    best[t] = c0 * X0[b0 + t] + c1 * X1[b0 + t] + c2 * X2[b0 + t] + c3 * X3[b0 + t] - q;
                    arg[t] = 0;
                }
            }
            for (int k = 1; k < K; k++) {
                const double c0 = 2 * C[4 * k], c1 = 2 * C[4 * k + 1], c2 = 2 * C[4 * k + 2],
                             c3 = 2 * C[4 * k + 3], q = cc[k];
                for (int t = 0; t < m; t++) {
                    double s = c0 * X0[b0 + t] + c1 * X1[b0 + t] + c2 * X2[b0 + t] + c3 * X3[b0 + t] - q;
                    bool better = s > best[t];
                    best[t] = better ? s : best[t];
                    arg[t] = better ? k : arg[t];
                }
            }
            for (int t = 0; t < m; t++) {
                double x0 = X0[b0 + t], x1 = X1[b0 + t], x2 = X2[b0 + t], x3 = X3[b0 + t];
                e += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 - best[t];
            }
            // Scatter into four interleaved accumulator copies to break store-load chains.
            for (int t = 0; t < m; t++) {
                int a = arg[t], r = t & 3;
                acnt[r][a]++;
                double* s = asum[r] + 4 * a;
                s[0] += X0[b0 + t]; s[1] += X1[b0 + t]; s[2] += X2[b0 + t]; s[3] += X3[b0 + t];
            }
        }
        for (int k = 0; k < K; k++) {
            cnt[k] = acnt[0][k] + acnt[1][k] + acnt[2][k] + acnt[3][k];
            for (int l = 0; l < 4; l++)
                sm[4 * k + l] = (asum[0][4 * k + l] + asum[1][4 * k + l]) +
                                (asum[2][4 * k + l] + asum[3][4 * k + l]);
        }
        sse[c] = e;
    }
}

// Per-chunk sums of squared errors for nb codebooks (books: nb x K x 4) on fresh points.
void fresh_eval(uint64_t seed, int64_t nchunks, int64_t chunk, int D, const double* books, int nb,
                int K, double* out, int nthreads) {
    double cc[64 * 64];
    for (int b = 0; b < nb; b++)
        for (int k = 0; k < K; k++) {
            const double* c = books + (b * K + k) * 4;
            cc[b * K + k] = c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int64_t c = 0; c < nchunks; c++) {
        Rng g(seed, (uint64_t)c);
        double acc[64];
        for (int b = 0; b < nb; b++) acc[b] = 0.0;
        double x[4];
        int arg;
        for (int64_t i = 0; i < chunk; i++) {
            draw_point(g, D, x);
            double xx = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
            for (int b = 0; b < nb; b++)
                acc[b] += xx - best_score(x, books + b * K * 4, cc + b * K, K, &arg);
        }
        for (int b = 0; b < nb; b++) out[c * nb + b] = acc[b];
    }
}

// chi_4 tails: P(R >= t), E[R 1{R >= t}], E[R^2 1{R >= t}].
static inline void chi4_tails(double t, double* P, double* m1, double* m2) {
    if (!(t < INFINITY)) { *P = *m1 = *m2 = 0.0; return; }
    double z = 0.5 * t * t, e = std::exp(-z);
    *P = e * (1.0 + z);
    *m1 = 0.75 * std::sqrt(2.0 * M_PI) * std::erfc(t * M_SQRT1_2) + e * t * (1.5 + z);
    *m2 = 2.0 * e * (2.0 + 2.0 * z + z * z);
}

// Per chunk, out row = [sum_dir d(V), sum_dir d(V)^2, P (K), M (K x 4), S (K x 10 if second)],
// where d(V) = 1 - E[max_k s_k(R V)] / 4 and S holds the upper triangle of E[X X^T 1{cell}].
void ray_eval(uint64_t seed, int64_t nchunks, int64_t chunk, const double* C, int K, int second,
              double* out, int nthreads) {
    const int row = 2 + K + 4 * K + (second ? 10 * K : 0);
    double cc[64];
    for (int k = 0; k < K; k++)
        cc[k] = C[4 * k] * C[4 * k] + C[4 * k + 1] * C[4 * k + 1] + C[4 * k + 2] * C[4 * k + 2] +
                C[4 * k + 3] * C[4 * k + 3];
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int64_t c = 0; c < nchunks; c++) {
        Rng g(seed, (uint64_t)c);
        double* o = out + c * row;
        std::memset(o, 0, sizeof(double) * row);
        double* Pk = o + 2;
        double* Mk = Pk + K;
        double* Sk = Mk + 4 * K;
        double a[64];
        for (int64_t i = 0; i < chunk; i++) {
            double v[4];
            for (int l = 0; l < 4; l++) v[l] = g.normal();
            double nv = 1.0 / std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
            for (int l = 0; l < 4; l++) v[l] *= nv;
            int cur = 0;
            for (int k = 0; k < K; k++) {
                const double* ck = C + 4 * k;
                a[k] = v[0] * ck[0] + v[1] * ck[1] + v[2] * ck[2] + v[3] * ck[3];
                if (cc[k] < cc[cur] || (cc[k] == cc[cur] && a[k] > a[cur])) cur = k;
            }
            double t0 = 0.0, P0, m10, m20;
            chi4_tails(0.0, &P0, &m10, &m20);
            double gain = 0.0;
            for (int it = 0; it < K; it++) {
                double tb = INFINITY;
                int nx = -1;
                for (int k = 0; k < K; k++) {
                    if (a[k] > a[cur]) {
                        double tk = (cc[k] - cc[cur]) / (2.0 * (a[k] - a[cur]));
                        if (tk < t0) tk = t0;
                        if (tk < tb || (tk == tb && nx >= 0 && a[k] > a[nx])) { tb = tk; nx = k; }
                    }
                }
                double P1, m11, m21;
                chi4_tails(tb, &P1, &m11, &m21);
                double dP = P0 - P1, dm1 = m10 - m11, dm2 = m20 - m21;
                gain += 2.0 * a[cur] * dm1 - cc[cur] * dP;
                Pk[cur] += dP;
                for (int l = 0; l < 4; l++) Mk[4 * cur + l] += v[l] * dm1;
                if (second) {
                    double* s = Sk + 10 * cur;
                    int q = 0;
                    for (int l = 0; l < 4; l++)
                        for (int m = l; m < 4; m++) s[q++] += v[l] * v[m] * dm2;
                }
                if (nx < 0) break;
                cur = nx; t0 = tb; P0 = P1; m10 = m11; m20 = m21;
            }
            double d = 1.0 - 0.25 * gain;
            o[0] += d;
            o[1] += d * d;
        }
    }
}

}  // extern "C"
