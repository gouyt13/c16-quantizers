/* Floating-point planner of the covers for the planar families T5, T3S1, T1S2 (not part of the proof).
 *
 * It writes a bisection tree of a root box of the five parameters with all its leaves. The programs planar_cover and
 * planar_inner_cover then check the tiling and the kinds of the leaves in exact arithmetic and the bound of every
 * passed leaf with certified corner values (paper, Appendixes sec:planar-bounds and sec:planar-class-cert).
 *
 * outer FAMILY: root box = the window W_F ([-6, 6] or [0, 6] per parameter). Leaves: P (passed: the smallest
 *     floating-point corner value minus sum r_i^2 / 2 exceeds U = 0.1075984 by 2e-6), O (outside the symmetry-reduced
 *     region D_F: one defining inequality fails on the whole leaf), I (T3S1 only: inside B0 = C0 +- 1/20).
 * inner: root box = B0, family T3S1. Leaves: P (as above with U' = 0.1075983028 and the margin 1e-9) and I (inside
 *     B1 = C0 +- 1/(20 DIV), DIV = 64 unless --inner-div is given, for tests).
 * A box that is not a leaf is cut in two across its longest edge.
 *
 * Distortion in double precision, without Voronoi topology: D = 1 - (1/2) E max_c (2 <X, c> - |c|^2); for an angle
 * the maximum is the upper envelope of 16 lines in the radius, integrated in closed form against r exp(-r^2/2); the
 * angle runs over [0, pi/3] with a composite Gauss-Legendre rule (48 panels of 6 nodes for outer, 16384 panels of 4
 * nodes for inner, where the corner values must be right to about 1e-11).
 *
 * File: line 1 "FAMILY MODE LMAX NLEAVES THRESHOLD"; lines 2 and 3 the lower ends and the spans of the root box, as
 * fractions; then one leaf per line: kind, 5 lower and 5 upper lattice coordinates (unit span / 2^LMAX), and the
 * floating-point bound of a passed leaf (0 otherwise).
 *
 * Usage: planar_cover_plan outer FAMILY --out F [--threads 24]
 *        planar_cover_plan inner --out F [--threads 24] [--inner-div 64] */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define LMAX 40
static const double C0[5] = {-2.003005, -0.956348, 0.891481, 1.745572, 0.660397};
static const long C0N[5] = {-2003005, -956348, 891481, 1745572, 660397};      /* C0 * 10^6 */
static const double GX4[2] = {0.3399810435848563, 0.8611363115940526}, GW4[2] = {0.6521451548625461, 0.3478548451374538};
static const double GX6[3] = {0.2386191860831969, 0.6612093864662645, 0.9324695142031521};
static const double GW6[3] = {0.4679139345726910, 0.3607615730481386, 0.1713244923791704};
static int NA, NB, PANELS, NODES;

static double dist(const double *p)
{
    const double s3 = 0.86602540378443865, sq = 1.2533141373155003;        /* sqrt3 / 2, sqrt(pi / 2) */
    double cx[16], cy[16], nn[16]; int k = 1;
    cx[0] = cy[0] = 0;
    for (int a = 0; a < NA; a++) {
        double s = p[a];
        cx[k] = s; cy[k++] = 0; cx[k] = -s / 2; cy[k++] = s * s3; cx[k] = -s / 2; cy[k++] = -s * s3;
    }
    for (int b = 0; b < NB; b++) for (int fl = 0; fl < 2; fl++) {
        double x = p[NA + 2 * b], y = fl ? -p[NA + 2 * b + 1] : p[NA + 2 * b + 1];
        cx[k] = x; cy[k++] = y;
        cx[k] = -x / 2 - y * s3; cy[k++] = -y / 2 + x * s3;
        cx[k] = -x / 2 + y * s3; cy[k++] = -y / 2 - x * s3;
    }
    for (int i = 0; i < 16; i++) nn[i] = cx[i] * cx[i] + cy[i] * cy[i];
    double total = 0, hp = M_PI / 3 / PANELS;
    for (int pn = 0; pn < PANELS; pn++) for (int nd = 0; nd < NODES; nd++) {
        int h = nd / 2; double gx = NODES == 4 ? GX4[h] : GX6[h], gw = NODES == 4 ? GW4[h] : GW6[h];
        double th = hp * (pn + 0.5 + (nd & 1 ? 0.5 : -0.5) * gx), c = cos(th), s = sin(th), a[16];
        for (int i = 0; i < 16; i++) a[i] = cx[i] * c + cy[i] * s;
        int cur = 0; double r0 = 0, e0 = 1, f0 = 0, tot = 0;          /* e = exp(-r^2/2), f = sqrt(pi/2) erf(r / sqrt 2) */
        for (int i = 1; i < 16; i++) if (nn[i] < nn[cur] || (nn[i] == nn[cur] && a[i] > a[cur])) cur = i;
        for (int it = 0; it < 60; it++) {
            int nx = -1; double best = INFINITY;
            for (int i = 0; i < 16; i++) {
                double da = a[i] - a[cur];
                if (da <= 1e-14) continue;
                double r = (nn[i] - nn[cur]) / (2 * da);
                if (r < r0) r = r0;
                if (r < best) { best = r; nx = i; }
            }
            if (nx < 0 || !(best < 40.0)) break;
            double e1 = exp(-0.5 * best * best), f1 = sq * erf(best * 0.70710678118654752);
            tot += 2 * a[cur] * ((-best * e1 + f1) - (-r0 * e0 + f0)) - nn[cur] * (e0 - e1);
            cur = nx; r0 = best; e0 = e1; f0 = f1;
        }
        tot += 2 * a[cur] * (sq - (-r0 * e0 + f0)) - nn[cur] * e0;
        total += gw * tot;
    }
    return 1.0 - 0.5 * total / (2.0 * PANELS);
}

typedef struct { int64_t k[5]; } ckey_t;
typedef struct { ckey_t key; double val; int used; } slot_t;
static slot_t *TAB; static size_t TSZ, TN;
static size_t hash5(const ckey_t *k)
{
    uint64_t h = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t x = (uint64_t)k->k[i] + 0x9e3779b97f4a7c15ULL * (uint64_t)(i + 1) + h;
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; x ^= x >> 31; h = x;
    }
    return (size_t)h;
}
static slot_t *find(const ckey_t *k, int *isnew)
{
    if (2 * (TN + 1) > TSZ) {
        slot_t *old = TAB; size_t osz = TSZ;
        TSZ = TSZ ? 2 * TSZ : (size_t)1 << 20; TAB = calloc(TSZ, sizeof(slot_t));
        for (size_t i = 0; i < osz; i++) if (old[i].used) {
            size_t j = hash5(&old[i].key) & (TSZ - 1);
            while (TAB[j].used) j = (j + 1) & (TSZ - 1);
            TAB[j] = old[i];
        }
        free(old);
    }
    size_t i = hash5(k) & (TSZ - 1);
    while (TAB[i].used && memcmp(&TAB[i].key, k, sizeof(ckey_t))) i = (i + 1) & (TSZ - 1);
    *isnew = !TAB[i].used;
    if (*isnew) { TAB[i].used = 1; TAB[i].key = *k; TAB[i].val = NAN; TN++; }
    return TAB + i;
}
static double value(const ckey_t *k) { int n; return find(k, &n)->val; }

typedef struct { char kind; int64_t lo[5], hi[5]; double lb; } leaf_t;
static long gcdl(long a, long b) { a = labs(a); b = labs(b); while (b) { long t = a % b; a = b; b = t; } return a ? a : 1; }
static void frac(FILE *f, long n, long d) { long g = gcdl(n, d); if (d / g == 1) fprintf(f, "%ld", n / g); else fprintf(f, "%ld/%ld", n / g, d / g); }

int main(int argc, char **argv)
{
    const char *out = NULL, *fam = "T3S1"; int threads = 24, div = 64, inner;
    if (argc < 2 || (strcmp(argv[1], "outer") && strcmp(argv[1], "inner"))) { fprintf(stderr, "usage: planar_cover_plan outer FAMILY | inner, --out F\n"); return 2; }
    inner = !strcmp(argv[1], "inner");
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inner-div") && i + 1 < argc) div = atoi(argv[++i]);
        else if (!inner) fam = argv[i];
    }
    if (!out) { fprintf(stderr, "--out is required\n"); return 2; }
    if (!strcmp(fam, "T5")) { NA = 5; NB = 0; } else if (!strcmp(fam, "T3S1")) { NA = 3; NB = 1; } else if (!strcmp(fam, "T1S2")) { NA = 1; NB = 2; } else return 2;
    double flo[5], fspan[5], unit[5], U, margin, rmin; const double s3 = sqrt(3.0);
    int64_t ilo = 0, ihi = 0, one = (int64_t)1 << LMAX;
    if (!inner) {
        PANELS = 48; NODES = 6; U = 0.1075984; margin = 2e-6; rmin = 1e-3;
        for (int j = 0; j < 5; j++) { int neg = !strcmp(fam, "T5") ? j < 2 : !strcmp(fam, "T3S1") ? j < 3 : 0; flo[j] = neg ? -6 : 0; fspan[j] = neg ? 12 : 6; }
    } else {
        PANELS = 16384; NODES = 4; U = 0.1075983028; margin = 1e-9; rmin = 1e-6;
        for (int j = 0; j < 5; j++) { flo[j] = C0[j] - 0.05; fspan[j] = 0.1; }
        ilo = one / (2 * div) * (div - 1); ihi = one / (2 * div) * (div + 1);
    }
    for (int j = 0; j < 5; j++) unit[j] = ldexp(fspan[j], -LMAX);
    double t0 = omp_get_wtime();
    long npend = 1, capp = 1 << 16, nleaf = 0, capl = 1 << 16, evals = 0;
    leaf_t *pend = malloc(capp * sizeof(leaf_t)), *next = malloc(capp * sizeof(leaf_t)), *leaves = malloc(capl * sizeof(leaf_t));
    for (int j = 0; j < 5; j++) { pend[0].lo[j] = 0; pend[0].hi[j] = one; }
    slot_t **todo = NULL; long captodo = 0;
    while (npend) {
        long ntodo = 0;
        for (long i = 0; i < npend; i++) for (int m = 0; m < 32; m++) {
            ckey_t k; int isnew; for (int j = 0; j < 5; j++) k.k[j] = (m >> j & 1) ? pend[i].hi[j] : pend[i].lo[j];
            find(&k, &isnew);
            if (isnew) ntodo++;
        }
        if (ntodo > captodo) { captodo = 2 * ntodo; todo = realloc(todo, captodo * sizeof(slot_t *)); }
        ntodo = 0;                                         /* the table does not move any more in this round */
        for (size_t i = 0; i < TSZ; i++) if (TAB[i].used && isnan(TAB[i].val)) todo[ntodo++] = TAB + i;
        #pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
        for (long i = 0; i < ntodo; i++) {
            double p[5]; for (int j = 0; j < 5; j++) p[j] = flo[j] + (double)todo[i]->key.k[j] * unit[j];
            todo[i]->val = dist(p);
        }
        evals += ntodo;
        long nnext = 0;
        for (long i = 0; i < npend; i++) {
            double mn = INFINITY, loss = 0, r[5]; int jmax = 0;
            for (int m = 0; m < 32; m++) { ckey_t k; for (int j = 0; j < 5; j++) k.k[j] = (m >> j & 1) ? pend[i].hi[j] : pend[i].lo[j]; double v = value(&k); if (v < mn) mn = v; }
            for (int j = 0; j < 5; j++) { r[j] = (double)(pend[i].hi[j] - pend[i].lo[j]) * unit[j] / 2; loss += r[j] * r[j] / 2; if (r[j] > r[jmax]) jmax = j; }
            if (nleaf + 2 >= capl) { capl *= 2; leaves = realloc(leaves, capl * sizeof(leaf_t)); }
            if (mn - loss > U + margin) { leaves[nleaf] = pend[i]; leaves[nleaf].kind = 'P'; leaves[nleaf++].lb = mn - loss; continue; }
            if (r[jmax] < 2 * rmin) { fprintf(stderr, "a box at the smallest half-width does not pass (bound %.17g)\n", mn - loss); return 1; }
            int64_t mid = pend[i].lo[jmax] + (pend[i].hi[jmax] - pend[i].lo[jmax]) / 2;
            for (int side = 0; side < 2; side++) {
                leaf_t c = pend[i]; if (side) c.lo[jmax] = mid; else c.hi[jmax] = mid;
                double lo[5], hi[5]; char kind = 0;
                for (int j = 0; j < 5; j++) { lo[j] = flo[j] + (double)c.lo[j] * unit[j]; hi[j] = flo[j] + (double)c.hi[j] * unit[j]; }
                if (!inner) {
                    if (NA == 5) { for (int j = 0; j < 4; j++) if (lo[j] > hi[j + 1]) kind = 'O'; }
                    else if (NA == 3) { if (lo[0] > hi[1] || lo[1] > hi[2] || lo[4] > hi[3] / s3) kind = 'O'; }
                    else if (lo[2] > s3 * hi[1] || lo[4] > s3 * hi[3] || lo[1] > hi[3]) kind = 'O';
                    if (!kind && NA == 3) { int in = 1; for (int j = 0; j < 5; j++) if (lo[j] < C0[j] - 0.05 + 1e-12 || hi[j] > C0[j] + 0.05 - 1e-12) in = 0; if (in) kind = 'I'; }
                } else { int in = 1; for (int j = 0; j < 5; j++) if (c.lo[j] < ilo || c.hi[j] > ihi) in = 0; if (in) kind = 'I'; }
                if (kind) { c.kind = kind; c.lb = 0; leaves[nleaf++] = c; }
                else { if (nnext + 1 >= capp) { capp *= 2; pend = realloc(pend, capp * sizeof(leaf_t)); next = realloc(next, capp * sizeof(leaf_t)); } next[nnext++] = c; }
            }
        }
        leaf_t *s = pend; pend = next; next = s; npend = nnext;
        fprintf(stderr, "t=%6.0fs evaluations=%9ld pending=%8ld leaves=%8ld\n", omp_get_wtime() - t0, evals, npend, nleaf);
    }
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "%s %s %d %ld ", fam, inner ? "inner" : "outer", LMAX, nleaf);
    if (inner) frac(f, 1075983028L, 10000000000L); else frac(f, 1075984L, 10000000L);
    fprintf(f, "\n");
    for (int j = 0; j < 5; j++) { if (inner) frac(f, C0N[j] - 50000, 1000000); else fprintf(f, "%d", (int)flo[j]); fprintf(f, j < 4 ? " " : "\n"); }
    for (int j = 0; j < 5; j++) { if (inner) frac(f, 1, 10); else fprintf(f, "%d", (int)fspan[j]); fprintf(f, j < 4 ? " " : "\n"); }
    long cnt[3] = {0, 0, 0};
    for (long i = 0; i < nleaf; i++) {
        fprintf(f, "%c", leaves[i].kind);
        for (int j = 0; j < 5; j++) fprintf(f, " %ld", (long)leaves[i].lo[j]);
        for (int j = 0; j < 5; j++) fprintf(f, " %ld", (long)leaves[i].hi[j]);
        fprintf(f, " %.17g\n", leaves[i].lb);
        cnt[leaves[i].kind == 'P' ? 0 : leaves[i].kind == 'O' ? 1 : 2]++;
    }
    fclose(f);
    fprintf(stderr, "%s %s: leaves %ld (passed %ld, outside %ld, inner %ld), evaluations %ld, %.0f s\n", fam, inner ? "inner" : "outer",
            nleaf, cnt[0], cnt[1], cnt[2], evals, omp_get_wtime() - t0);
    return 0;
}
