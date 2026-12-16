/* Covers of the parameter windows of the planar families T5, T3S1, T1S2 (paper, Appendixes sec:planar-bounds and
 * sec:planar-class-cert; Lemmas lem:semiconcave, lem:planar-radius, lem:planar-angle, lem:planar-cover): every member of the symmetry-reduced region D_F inside the window W_F has
 * distortion above U = 0.1075984, for T3S1 outside the box B0 = C0 +- 1/20. In Arb, with exact rational arithmetic
 * for the geometry of the leaves.
 *
 * Input: a bisection tree of W_F with all its leaves, written by planar_cover_plan (floating point, not part of
 * the proof). A leaf is P (passed), O (outside D_F) or I (inside B0, T3S1 only). The program checks, from the file alone:
 *  1. the root box is W_F and the threshold is U;
 *  2. the leaves tile the root box (exact, on the integer lattice of the tree);
 *  3. every O leaf fails one defining inequality of D_F at all its points, and every I leaf lies in B0 (exact rationals);
 *  4. for every P leaf, the smallest point bound over its 32 corners minus sum r_i^2 / 2 exceeds U (the corner values are
 *     doubles below certified lower bounds; the comparison is in exact rationals).
 * D_F: T5: s1 <= ... <= s5 (s3 >= 0 is built into the window); T3S1: s1 <= s2 <= s3, 0 <= y <= x / sqrt 3;
 * T1S2: 0 <= y_i <= sqrt 3 x_i, x1 <= x2 (s >= 0 and the lower bounds 0 are built into the windows).
 *
 * Point bound (Lemmas lem:planar-radius and lem:planar-angle): D = 1 - (1/2) E max_c (2 <X, c> - |c|^2). For an angle t, g(r) =
 * max_c (2 a_c r - n_c) is convex and piecewise linear; between knots it lies below its chord and beyond the last knot
 * below the line of the largest slope, and chords are integrated against r exp(-r^2/2) in closed form. The knots are
 * the floating-point breakpoints below 12 and the knot 12 (any knots are valid). In the angle, h(t) + (M/2) t^2 is
 * convex for M = max|c| sqrt(2 pi), so the trapezoidal rule with step d = pi / (3 N) on [0, pi/3], plus M d^2 / 12,
 * bounds the mean of h from above. The number of steps N of a corner is chosen from the planner's floating-point
 * slack and raised if a leaf does not pass; this choice is not part of the proof.
 *
 * Usage: planar_cover PLAN [--threads 24] --out F */
#include "arbcert.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <flint/arb_hypgeom.h>
#include "planar_tree.h"

#define KC 16
static slong PREC = 64;

typedef struct { int na, nb; } fam_t;
static fam_t fam_get(const char *s)
{
    if (!strcmp(s, "T5")) return (fam_t){5, 0};
    if (!strcmp(s, "T3S1")) return (fam_t){3, 1};
    if (!strcmp(s, "T1S2")) return (fam_t){1, 2};
    fprintf(stderr, "unknown family\n"); exit(1);
}

typedef struct { arb_struct cx[KC], cy[KC], nn[KC]; double dx[KC], dy[KC], dn[KC]; arb_t rmax; } cb_t;
static void cb_init(cb_t *B) { for (int i = 0; i < KC; i++) { arb_init(B->cx + i); arb_init(B->cy + i); arb_init(B->nn + i); } arb_init(B->rmax); }
static void cb_clear(cb_t *B) { for (int i = 0; i < KC; i++) { arb_clear(B->cx + i); arb_clear(B->cy + i); arb_clear(B->nn + i); } arb_clear(B->rmax); }
static void cb_set(cb_t *B, fam_t f, const double *p)
{
    arb_t s3, x, y, t; arb_init(s3); arb_init(x); arb_init(y); arb_init(t);
    arb_sqrt_ui(s3, 3, PREC); arb_mul_2exp_si(s3, s3, -1);
    int k = 0;
    arb_zero(B->cx); arb_zero(B->cy); k = 1;
    for (int a = 0; a < f.na; a++) {
        arb_set_d(x, p[a]);
        arb_set(B->cx + k, x); arb_zero(B->cy + k); k++;
        arb_mul_2exp_si(t, x, -1); arb_neg(t, t); arb_mul(y, x, s3, PREC);
        arb_set(B->cx + k, t); arb_set(B->cy + k, y); k++;
        arb_set(B->cx + k, t); arb_neg(B->cy + k, y); k++;
    }
    for (int b = 0; b < f.nb; b++) for (int fl = 0; fl < 2; fl++) {
        arb_set_d(x, p[f.na + 2 * b]); arb_set_d(y, fl ? -p[f.na + 2 * b + 1] : p[f.na + 2 * b + 1]);
        arb_set(B->cx + k, x); arb_set(B->cy + k, y); k++;
        for (int sg = -1; sg <= 1; sg += 2) {              /* rotation by +-2 pi / 3: cos = -1/2, sin = +-sqrt3/2 */
            arb_mul_2exp_si(B->cx + k, x, -1); arb_neg(B->cx + k, B->cx + k);
            arb_mul(t, y, s3, PREC); if (sg > 0) arb_sub(B->cx + k, B->cx + k, t, PREC); else arb_add(B->cx + k, B->cx + k, t, PREC);
            arb_mul_2exp_si(B->cy + k, y, -1); arb_neg(B->cy + k, B->cy + k);
            arb_mul(t, x, s3, PREC); if (sg > 0) arb_add(B->cy + k, B->cy + k, t, PREC); else arb_sub(B->cy + k, B->cy + k, t, PREC);
            k++;
        }
    }
    if (k != KC) { fprintf(stderr, "codebook size\n"); exit(1); }
    arb_zero(B->rmax);
    for (int i = 0; i < KC; i++) {
        arb_sqr(B->nn + i, B->cx + i, PREC); arb_addmul(B->nn + i, B->cy + i, B->cy + i, PREC);
        arb_max(B->rmax, B->rmax, B->nn + i, PREC);
        B->dx[i] = arf_get_d(arb_midref(B->cx + i), ARF_RND_NEAR); B->dy[i] = arf_get_d(arb_midref(B->cy + i), ARF_RND_NEAR);
        B->dn[i] = B->dx[i] * B->dx[i] + B->dy[i] * B->dy[i];
    }
    arb_sqrt(B->rmax, B->rmax, PREC);
    arb_clear(s3); arb_clear(x); arb_clear(y); arb_clear(t);
}

/* lower bound of D for the codebook B with N steps of the angle */
static void lower_bound(arb_t lb, const cb_t *B, int N)
{
    arb_t sum, h, c, s, g0, g1, e0, e1, f0, f1, al, be, t, w, smax, sqpi2, rk, rk1; arb_struct A[KC];
    arb_init(sum); arb_init(h); arb_init(c); arb_init(s); arb_init(g0); arb_init(g1); arb_init(e0); arb_init(e1);
    arb_init(f0); arb_init(f1); arb_init(al); arb_init(be); arb_init(t); arb_init(w); arb_init(smax); arb_init(sqpi2); arb_init(rk); arb_init(rk1);
    for (int i = 0; i < KC; i++) arb_init(A + i);
    arb_const_pi(sqpi2, PREC); arb_mul_2exp_si(sqpi2, sqpi2, -1); arb_sqrt(sqpi2, sqpi2, PREC);
    fmpq_t q; fmpq_init(q);
    arb_zero(sum);
    for (int j = 0; j <= N; j++) {
        fmpq_set_si(q, j, 3 * (slong)N); arb_sin_cos_pi_fmpq(s, c, q, PREC);
        double th = M_PI * j / (3.0 * N), cd = cos(th), sd = sin(th), a[KC], knots[64]; int nk = 0;
        for (int i = 0; i < KC; i++) {
            arb_mul(A + i, B->cx + i, c, PREC); arb_addmul(A + i, B->cy + i, s, PREC);
            a[i] = B->dx[i] * cd + B->dy[i] * sd;
        }
        /* floating-point breakpoints of the upper envelope of the lines 2 a_i r - n_i, r >= 0 */
        int cur = 0; double r0 = 0;
        for (int i = 1; i < KC; i++) if (B->dn[i] < B->dn[cur] || (B->dn[i] == B->dn[cur] && a[i] > a[cur])) cur = i;
        for (int it = 0; it < 60; it++) {
            int nx = -1; double best = INFINITY;
            for (int i = 0; i < KC; i++) {
                double da = a[i] - a[cur];
                if (da <= 1e-14) continue;
                double r = (B->dn[i] - B->dn[cur]) / (2 * da);
                if (r < r0) r = r0;
                if (r < best) { best = r; nx = i; }
            }
            if (nx < 0 || !(best < 12.0)) break;
            if (best > r0 && nk < 63) knots[nk++] = best;
            cur = nx; r0 = best;
        }
        knots[nk++] = 12.0;                             /* last knot: beyond it the tail with the largest slope is negligible */
        /* h+ = sum over [r_k, r_k+1] of the chord integrals, plus the tail with the largest slope */
        arb_zero(h);
        arb_zero(rk); arb_set_si(e0, 1); arb_zero(f0);          /* e = exp(-r^2/2), f = erf(r / sqrt 2) at r = 0 */
        arb_neg(g0, B->nn);
        for (int i = 1; i < KC; i++) { arb_neg(t, B->nn + i); arb_max(g0, g0, t, PREC); }
        arb_mul_2exp_si(smax, A, 1);
        for (int i = 1; i < KC; i++) { arb_mul_2exp_si(t, A + i, 1); arb_max(smax, smax, t, PREC); }
        for (int k = 0; k < nk; k++) {
            arb_set_d(rk1, knots[k]);
            arb_mul_2exp_si(g1, A, 1); arb_mul(g1, g1, rk1, PREC); arb_sub(g1, g1, B->nn, PREC);
            for (int i = 1; i < KC; i++) { arb_mul_2exp_si(t, A + i, 1); arb_mul(t, t, rk1, PREC); arb_sub(t, t, B->nn + i, PREC); arb_max(g1, g1, t, PREC); }
            arb_sqr(e1, rk1, PREC); arb_mul_2exp_si(e1, e1, -1); arb_neg(e1, e1); arb_exp(e1, e1, PREC);
            arb_sqrt_ui(t, 2, PREC); arb_div(t, rk1, t, PREC); arb_hypgeom_erf(f1, t, PREC);
            /* chord: al + be r, be = (g1 - g0) / (r1 - r0), al = g0 - be r0 */
            arb_sub(be, g1, g0, PREC); arb_sub(t, rk1, rk, PREC); arb_div(be, be, t, PREC);
            arb_mul(al, be, rk, PREC); arb_sub(al, g0, al, PREC);
            arb_sub(t, e0, e1, PREC); arb_addmul(h, al, t, PREC);
            arb_mul(t, rk, e0, PREC); arb_submul(t, rk1, e1, PREC);
            arb_sub(w, f1, f0, PREC); arb_addmul(t, w, sqpi2, PREC); arb_addmul(h, be, t, PREC);
            arb_set(rk, rk1); arb_set(g0, g1); arb_set(e0, e1); arb_set(f0, f1);
        }
        /* tail: g0 + smax (r - rk) on [rk, oo) */
        arb_mul(al, smax, rk, PREC); arb_sub(al, g0, al, PREC);
        arb_addmul(h, al, e0, PREC);
        arb_sub_ui(w, f0, 1, PREC); arb_neg(w, w); arb_mul(w, w, sqpi2, PREC); arb_addmul(w, rk, e0, PREC); arb_addmul(h, smax, w, PREC);
        if (j == 0 || j == N) arb_mul_2exp_si(h, h, -1);
        arb_add(sum, sum, h, PREC);
    }
    arb_div_si(sum, sum, N, PREC);
    /* + M d^2 / 12, M = 2 max|c| sqrt(pi/2), d = pi / (3 N) */
    arb_const_pi(t, PREC); arb_div_si(t, t, 3 * (slong)N, PREC); arb_sqr(t, t, PREC);
    arb_mul(t, t, B->rmax, PREC); arb_mul(t, t, sqpi2, PREC); arb_div_ui(t, t, 6, PREC);
    arb_add(sum, sum, t, PREC);
    arb_mul_2exp_si(sum, sum, -1); arb_sub_ui(lb, sum, 1, PREC); arb_neg(lb, lb);
    fmpq_clear(q);
    arb_clear(sum); arb_clear(h); arb_clear(c); arb_clear(s); arb_clear(g0); arb_clear(g1); arb_clear(e0); arb_clear(e1);
    arb_clear(f0); arb_clear(f1); arb_clear(al); arb_clear(be); arb_clear(t); arb_clear(w); arb_clear(smax); arb_clear(sqpi2); arb_clear(rk); arb_clear(rk1);
    for (int i = 0; i < KC; i++) arb_clear(A + i);
}
static double lb_double(fam_t f, const double *p, int N)
{
    cb_t B; arb_t lb; cb_init(&B); arb_init(lb);
    cb_set(&B, f, p); lower_bound(lb, &B, N);
    /* a double at or below the lower end of the ball; a ball that is not finite gives no value */
    double x = arb_is_finite(lb) ? arb_lo_d(lb) : -INFINITY;
    cb_clear(&B); arb_clear(lb);
    return isfinite(x) ? x : -INFINITY;
}

/* u > sqrt3 v for rationals u, v with v >= 0: u > 0 and u^2 > 3 v^2 */
static int gt_sqrt3(const fmpq_t u, const fmpq_t v)
{
    if (fmpq_sgn(v) < 0 || fmpq_sgn(u) <= 0) return 0;
    fmpq_t a, b; fmpq_init(a); fmpq_init(b);
    fmpq_mul(a, u, u); fmpq_mul(b, v, v); fmpq_mul_si(b, b, 3);
    int r = fmpq_cmp(a, b) > 0;
    fmpq_clear(a); fmpq_clear(b);
    return r;
}
/* one defining inequality of D_F fails at every point of the leaf */
static int leaf_outside(const char *fam, const leaf_t *l)
{
    fmpq lo[5], hi[5]; int r = 0;
    for (int j = 0; j < 5; j++) { fmpq_init(lo + j); fmpq_init(hi + j); coordq(lo + j, j, l->lo[j]); coordq(hi + j, j, l->hi[j]); }
    if (!strcmp(fam, "T5")) { for (int i = 0; i < 4; i++) r |= fmpq_cmp(lo + i, hi + i + 1) > 0; }
    else if (!strcmp(fam, "T3S1")) {
        /* s1 > s2 or s2 > s3 everywhere, or y > x / sqrt3 everywhere: y_lo > 0, x_hi >= 0 and 3 y_lo^2 > x_hi^2 */
        fmpq_t a, b; fmpq_init(a); fmpq_init(b);
        fmpq_mul(a, lo + 4, lo + 4); fmpq_mul_si(a, a, 3); fmpq_mul(b, hi + 3, hi + 3);
        r = fmpq_cmp(lo, hi + 1) > 0 || fmpq_cmp(lo + 1, hi + 2) > 0
            || (fmpq_sgn(lo + 4) > 0 && fmpq_sgn(hi + 3) >= 0 && fmpq_cmp(a, b) > 0);
        fmpq_clear(a); fmpq_clear(b);
    } else r = gt_sqrt3(lo + 2, hi + 1) || gt_sqrt3(lo + 4, hi + 3) || fmpq_cmp(lo + 1, hi + 3) > 0;
    for (int j = 0; j < 5; j++) { fmpq_clear(lo + j); fmpq_clear(hi + j); }
    return r;
}
/* the leaf lies in B0 = C0 +- 1/20 */
static int leaf_in_b0(const leaf_t *l)
{
    static const char *C0[5] = {"-2.003005", "-0.956348", "0.891481", "1.745572", "0.660397"};
    fmpq_t c, h, v; int r = 1; fmpq_init(c); fmpq_init(h); fmpq_init(v);
    fmpq_set_si(h, 1, 20);
    for (int j = 0; j < 5; j++) {
        fmpq_set_dec(c, C0[j]);
        coordq(v, j, l->lo[j]); fmpq_sub(v, v, c); fmpq_add(v, v, h); if (fmpq_sgn(v) < 0) r = 0;       /* lo >= c - h */
        coordq(v, j, l->hi[j]); fmpq_sub(v, v, c); fmpq_sub(v, v, h); if (fmpq_sgn(v) > 0) r = 0;       /* hi <= c + h */
    }
    fmpq_clear(c); fmpq_clear(h); fmpq_clear(v);
    return r;
}

int main(int argc, char **argv)
{
    const char *plan = NULL, *out = NULL; int threads = 24;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!plan) plan = argv[i];
        else { fprintf(stderr, "usage: planar_cover PLAN [--threads 24] --out F\n"); return 2; }
    }
    if (!plan || !out) { fprintf(stderr, "usage: planar_cover PLAN [--threads 24] --out F\n"); return 2; }
    double w0 = wall_seconds();
    char fam[16], mode[16], us[64]; long cnt[3];
    if (read_plan(plan, fam, mode, us, cnt)) { fprintf(stderr, "cannot read the plan\n"); return 1; }
    fam_t f = fam_get(fam);
    /* 1. root box and threshold */
    int ok_root = !strcmp(mode, "outer") && LMAXV >= 1 && LMAXV <= 40;
    { fmpq_t q; fmpq_init(q); fmpq_set_dec(q, "0.1075984"); ok_root &= fmpq_equal(q, UQ);
      static const int LO[3][5] = {{-6, -6, 0, 0, 0}, {-6, -6, -6, 0, 0}, {0, 0, 0, 0, 0}};
      int fi = !strcmp(fam, "T5") ? 0 : !strcmp(fam, "T3S1") ? 1 : 2;
      for (int j = 0; j < 5; j++) {
          fmpq_set_si(q, LO[fi][j], 1); ok_root &= fmpq_equal(q, RLO + j);
          fmpq_set_si(q, 6 - LO[fi][j], 1); ok_root &= fmpq_equal(q, SPAN + j);
      }
      fmpq_clear(q); }
    /* 2. tiling */
    if (!ok_root) { fprintf(stderr, "the root box or the threshold is not the one of the proof\n"); return 1; }
    int ok_tile = leaves_tile_root();
    if (!ok_tile) { fprintf(stderr, "the leaves do not tile the root box\n"); return 1; }
    /* 3. kinds */
    long bad_o = 0, bad_i = 0;
    #pragma omp parallel for schedule(dynamic, 256) num_threads(threads) reduction(+:bad_o,bad_i)
    for (long i = 0; i < NL; i++) {
        if (LF[i].kind == 'O') bad_o += !leaf_outside(fam, LF + i);
        else if (LF[i].kind == 'I') bad_i += !(f.na == 3 && leaf_in_b0(LF + i));
        else if (LF[i].kind != 'P') bad_o++;
    }
    /* 4. passed leaves */
    TSZ = 64; while (TSZ < (size_t)cnt[0] * 64) TSZ <<= 1;         /* at most 32 corners per leaf: load at most 1/2 */
    TAB = calloc(TSZ, sizeof(slot_t));
    slot_t **cs = malloc((size_t)(cnt[0] + 1) * 32 * sizeof(slot_t *)); long *pl = malloc((cnt[0] + 1) * sizeof(long)); long np = 0;
    if (!TAB || !cs || !pl) { fprintf(stderr, "out of memory\n"); return 1; }
    double uf = fmpq_get_d(UQ);
    for (long i = 0; i < NL; i++) if (LF[i].kind == 'P') {
        for (int m = 0; m < 32; m++) {
            ckey_t k; for (int j = 0; j < 5; j++) k.k[j] = (m >> j & 1) ? LF[i].hi[j] : LF[i].lo[j];
            slot_t *s = slot(&k); cs[np * 32 + m] = s;
            double need = (LF[i].flb - uf) / 4; if (need < s->need) s->need = need;
        }
        pl[np++] = i;
    }
    size_t ncorner = 0; slot_t **list = malloc(TSZ * sizeof(slot_t *));
    if (!list) { fprintf(stderr, "out of memory\n"); return 1; }
    for (size_t i = 0; i < TSZ; i++) if (TAB[i].used) list[ncorner++] = TAB + i;
    double dlo[5], dunit[5]; long inexact = 0;
    for (int j = 0; j < 5; j++) { dlo[j] = fmpq_get_d(RLO + j); dunit[j] = ldexp(fmpq_get_d(SPAN + j), -LMAXV); }
    long nfail = np, rounds = 0; long long steps = 0; double worst = INFINITY;
    fmpq_t v, loss; fmpq_init(v); fmpq_init(loss);
    for (int round = 0; round < 5 && nfail; round++, rounds++) {
        #pragma omp parallel for schedule(dynamic, 64) num_threads(threads) reduction(+:steps,inexact)
        for (size_t i = 0; i < ncorner; i++) {
            slot_t *s = list[i]; double p[5], rm = 0;
            for (int j = 0; j < 5; j++) { p[j] = dlo[j] + (double)s->key.k[j] * dunit[j]; if (fabs(p[j]) > rm) rm = fabs(p[j]); }
            double M = 2 * 1.4143 * rm * 1.2534 + 1e-9, d = sqrt(6 * (s->need > 1e-12 ? s->need : 1e-12) / M);
            int N = (int)ceil(M_PI / 3 / d); if (N < 8) N = 8; if (N > 400000) N = 400000;
            if (N <= s->N) continue;
            if (s->N == 0) {                           /* the double p is the lattice point exactly */
                fmpq_t a, b; fmpq_init(a); fmpq_init(b);
                for (int j = 0; j < 5; j++) { coordq(a, j, s->key.k[j]); fmpq_set_double(b, p[j]); if (!fmpq_equal(a, b)) inexact++; }
                fmpq_clear(a); fmpq_clear(b);
            }
            s->N = N; s->val = lb_double(f, p, N); steps += N + 1;
        }
        nfail = 0; worst = INFINITY;
        for (long q = 0; q < np; q++) {
            const leaf_t *l = LF + pl[q]; double mn = INFINITY;
            for (int m = 0; m < 32; m++) { double cv = cs[q * 32 + m]->val; if (!isfinite(cv)) { mn = -INFINITY; break; } if (cv < mn) mn = cv; }
            leaf_loss(loss, l);
            int pass = 0;
            if (isfinite(mn)) { fmpq_set_double(v, mn); fmpq_sub(v, v, loss); fmpq_sub(v, v, UQ); pass = fmpq_sgn(v) > 0; double sl = fmpq_get_d(v); if (sl < worst) worst = sl; }
            if (!pass) {
                nfail++;
                for (int m = 0; m < 32; m++) { slot_t *s = cs[q * 32 + m]; double nd = (l->flb - uf) / 16 / (double)(1 << (2 * round)); if (nd < s->need) s->need = nd; }
            }
        }
        fprintf(stderr, "round %d: %.0f s, %lld angle steps, passed leaves that fail %ld, smallest slack %.3e\n", round, wall_seconds() - w0, steps, nfail, worst);
    }
    char sha[80] = "", cmd[1024]; snprintf(cmd, sizeof cmd, "sha256sum '%s'", plan);
    { FILE *ph = popen(cmd, "r"); if (ph) { if (fscanf(ph, "%64s", sha) != 1) sha[0] = '\0'; pclose(ph); } }
    int ok = ok_root && ok_tile && !bad_o && !bad_i && !nfail && !inexact && np > 0 && strlen(sha) == 64;
    double wall = wall_seconds() - w0;
    FILE *fo = fopen(out, "w");
    if (!fo) { perror(out); return 1; }
    fprintf(fo, "{\n\"statement\": \"If all_checks_pass: every member of %s in the symmetry-reduced region and in the window has distortion "
                "above U%s.\",\n", fam, f.na == 3 ? ", outside the box B0 = (-2.003005, -0.956348, 0.891481, 1.745572, 0.660397) +- 1/20" : "");
    fprintf(fo, "\"family\": \"%s\", \"U\": \"%s\", \"lattice_bits\": %d,\n", fam, us, LMAXV);
    fprintf(fo, "\"root_box_is_window\": %s, \"leaves_tile_root\": %s,\n", ok_root ? "true" : "false", ok_tile ? "true" : "false");
    fprintf(fo, "\"leaves\": {\"total\": %ld, \"passed\": %ld, \"outside\": %ld, \"inner\": %ld},\n", NL, cnt[0], cnt[1], cnt[2]);
    fprintf(fo, "\"outside_leaves_not_shown_outside\": %ld, \"inner_leaves_not_in_B0\": %ld,\n", bad_o, bad_i);
    fprintf(fo, "\"corners\": %zu, \"corners_not_exact_doubles\": %ld, \"angle_steps\": %lld, \"rounds\": %ld,\n", ncorner, inexact, steps, rounds);
    fprintf(fo, "\"passed_leaves_that_fail\": %ld, \"smallest_slack\": %.17g,\n", nfail, worst);
    fprintf(fo, "\"plan_file\": "); json_string(fo, plan); fprintf(fo, ", \"plan_sha256\": \"%s\",\n", sha);
    fprintf(fo, "\"all_checks_pass\": %s,\n\"arb_precision_bits\": %ld,\n\"seconds\": %.3f,\n", ok ? "true" : "false", (long) PREC, wall);
    json_environment(fo, argc, argv, PREC, threads, wall, cpu_seconds());
    fprintf(fo, "\n}\n");
    fclose(fo);
    fprintf(stderr, "%s: root %d, tiling %d, leaves %ld (P %ld, O %ld, I %ld), bad O %ld, bad I %ld, corners %zu, failing %ld, slack %.3e, %.0f s: %s\n",
            fam, ok_root, ok_tile, NL, cnt[0], cnt[1], cnt[2], bad_o, bad_i, ncorner, nfail, worst, wall, ok ? "all checks pass" : "NOT SHOWN");
    return ok ? 0 : 1;
}
