/* Global minimum of the C16 family, outer quadtree (paper Theorem thm:cert-global, steps (i)-(iv)),
 * and the re-check from stored data, in Arb.
 *
 * Semiconcavity (analytic): g(a, b) = D(a, b) - (a^2 + b^2)/4 is concave, so on a rectangle with
 * centre o, half-widths (ra, rb) and corners v_c, the point p = o + (s ra, t rb) satisfies
 *     D(p) >= sum_c w_c(s, t) D(v_c) - (ra^2 (1 - s^2) + rb^2 (1 - t^2)) / 4
 * with the bilinear weights w_c >= 0; box_lower bounds the right-hand side from below on an 8 x 8 grid
 * of sub-squares (bilinear part at the sub-square corners, s^2 and t^2 at their minima).
 * The boxes, the inner boxes and a tolerance per corner come from the floating-point planner
 * (family_global_plan.py). This program certifies D at every corner (worker processes), accepts a
 * box only if box_lower of the certified corner lower bounds exceeds U, and checks that every inner
 * box lies in Phi(Pi_L), Phi(a, beta) = (a, a beta). A corner is evaluated at b' near b if its piece
 * structure is not decided or b/a lies within 1e-7 of a structure value, with the Lipschitz
 * correction |dD/db| <= max(b, E|X|)/2.
 *
 * Re-check (exact rationals, FLINT fmpq, from the stored JSON data only): every accepted box has
 * box_lower > U, every inner box lies in Phi(Pi_L), the accepted and inner boxes are the leaves of a
 * quadtree of the root grid (same midpoints), and the inner certificate (Hessian box, determinant and
 * lambda_min bounds, Pi_s inside the box, 1 < beta < sqrt2) re-derived from its stored enclosures.
 *
 * Usage: family_global_outer --plan plan.json [--workers 16] [--init 16] [--prec 128] --out F
 *        family_global_outer --recheck --inner certified_global_inner.json --outer certified_global_outer.json */
#include "certread.h"
#include "c16fam.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <flint/fmpq.h>

static slong PREC = 128;
static int INIT = 16;
#define KSUB 8
#define SEP 1e-7

/* ------------------------------------------------------------------ JSON input */
static char *read_file(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1);
    if (fread(b, 1, n, f) != (size_t) n) { fprintf(stderr, "read error %s\n", path); exit(1); }
    b[n] = '\0';
    fclose(f);
    return b;
}

static const char *after_key(const char *buf, const char *key)
{
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(buf, pat);
    if (!p) { fprintf(stderr, "key %s not found\n", key); exit(1); }
    return p + strlen(pat);
}

static double num_key(const char *buf, const char *key) { return strtod(after_key(buf, key), NULL); }

/* all numbers of the (nested) array that follows the key, in order; *n = -1 if the array is not
 * closed or holds anything but finite numbers, commas, brackets and white space */
static double *array_key(const char *buf, const char *key, long *n)
{
    const char *p = after_key(buf, key);
    while (*p && *p != '[') p++;
    int depth = 0;
    long cap = 1024, k = 0;
    double *v = malloc(cap * sizeof(double));
    for (; *p; p++) {
        if (*p == '[') depth++;
        else if (*p == ']') { if (--depth == 0) break; }
        else if (*p == '-' || *p == '.' || (*p >= '0' && *p <= '9')) {
            char *e;
            double x = strtod(p, &e);
            if (e == p || !isfinite(x)) { *n = -1; return v; }
            if (k == cap) { cap *= 2; v = realloc(v, cap * sizeof(double)); if (!v) abort(); }
            v[k++] = x;
            p = e - 1;
        }
        else if (*p != ',' && *p != ' ' && *p != '\n' && *p != '\t' && *p != '\r') { *n = -1; return v; }
    }
    *n = (*p == ']') ? k : -1;
    return v;
}

/* ------------------------------------------------------------------ vertices */
typedef struct {
    double a, b, b_used, tol, Dlo, Dhi, D_lower, seconds;
    long boxes;
    int pieces, failed;
} vert_t;

static double structure_beta[8];

static void init_structure(void)
{
    arb_t r2, v, w;
    arb_init(r2); arb_init(v); arb_init(w);
    arb_sqrt_ui(r2, 2, PREC);
    arb_t vals[4];
    for (int i = 0; i < 4; i++) arb_init(vals[i]);
    arb_set(vals[0], r2);
    arb_set_ui(v, 41); arb_div_ui(v, v, 8, PREC); arb_sqrt(v, v, PREC);       /* sqrt(41/8) */
    arb_mul_ui(w, r2, 3, PREC); arb_mul_2exp_si(w, w, -2); arb_add(vals[1], w, v, PREC);
    arb_mul_2exp_si(vals[1], vals[1], -1);                                    /* (3 sqrt2/4 + sqrt(41/8))/2 */
    arb_mul_ui(vals[2], r2, 5, PREC); arb_mul_2exp_si(vals[2], vals[2], -2); /* 5 sqrt2/4 */
    arb_mul_2exp_si(vals[3], r2, 1);                                          /* 2 sqrt2 */
    for (int i = 0; i < 4; i++) {
        structure_beta[i] = arf_get_d(arb_midref(vals[i]), ARF_RND_NEAR);
        arb_inv(v, vals[i], PREC);
        structure_beta[4 + i] = arf_get_d(arb_midref(v), ARF_RND_NEAR);
    }
    for (int i = 0; i < 4; i++) arb_clear(vals[i]);
    arb_clear(r2); arb_clear(v); arb_clear(w);
}

static double off_structure(double a, double b)
{
    double bt = b / a;
    for (int i = 0; i < 8; i++) {
        double s = structure_beta[i];
        if (fabs(bt / s - 1) < SEP)
            return a * s * (bt >= s ? 1 + 2 * SEP : 1 - 2 * SEP);
    }
    return b;
}

static void certify_vertex(vert_t *v)
{
    double t0 = wall_seconds();
    double b0 = off_structure(v->a, v->b);
    arb_t A, B, beta, D, cd, t, u, er;
    arb_init(A); arb_init(B); arb_init(beta); arb_init(D); arb_init(cd); arb_init(t); arb_init(u); arb_init(er);
    int done = 0;
    for (int k = 0; k < 9 && !done; k++) {
        double bb = k == 0 ? b0 : b0 * (1 + k * ldexp(1.0, -40));
        arb_set_d(A, v->a);
        arb_set_d(B, bb);
        if (v->a == bb) arb_one(beta); else arb_div(beta, B, A, PREC);
        params_t P;
        if (params_init(P, A, beta, PREC)) { params_clear(P); continue; }
        certify_opts o = {1, {OUT_D}, v->tol, 6, INIT, 60, 0, 0};
        certify_result r;
        certify_result_init(&r);
        v->b_used = bb;
        if (certify(&r, P, &o)) {                   /* no convergence: no bound (the box then fails) */
            v->failed = 1;
            v->D_lower = -1e300;
            v->Dlo = NAN; v->Dhi = NAN;
        } else {
            C_D(cd, PREC);
            arb_mul(D, cd, r.F[0], PREC);
            arb_sub_ui(D, D, 1, PREC);
            arb_neg(D, D);
            v->Dlo = arb_lo_d(D); v->Dhi = arb_hi_d(D);
            arb_set(t, D);
            if (bb != v->b) {                       /* Lipschitz correction in b */
                arb_const_pi(er, PREC); arb_mul_2exp_si(er, er, 1); arb_sqrt(er, er, PREC);
                arb_mul_ui(er, er, 3, PREC); arb_mul_2exp_si(er, er, -2);     /* E|X| */
                arb_set_d(u, fmax(fmax(v->b, bb), arb_hi_d(er)));
                arb_mul_2exp_si(u, u, -1);
                arb_set_d(er, bb); arb_set_d(cd, v->b); arb_sub(er, er, cd, PREC);
                arb_set_d(cd, arb_abs_ub_d(er));
                arb_mul(u, u, cd, PREC);
                arb_sub(t, t, u, PREC);
            }
            v->D_lower = arb_lo_d(t);
            v->boxes = r.boxes;
            v->pieces = P->npieces;
        }
        certify_result_clear(&r);
        params_clear(P);
        done = 1;
    }
    if (!done) { fprintf(stderr, "no unambiguous point near (%.17g, %.17g)\n", v->a, v->b); exit(1); }
    v->seconds = wall_seconds() - t0;
    arb_clear(A); arb_clear(B); arb_clear(beta); arb_clear(D); arb_clear(cd); arb_clear(t); arb_clear(u); arb_clear(er);
}

static int cmp_tol(const void *x, const void *y)
{
    double a = ((const vert_t *) x)->tol, b = ((const vert_t *) y)->tol;
    return (a > b) - (a < b);
}

static void certify_vertices(vert_t *V, long n, int W)
{
    vert_t *sh = mmap(NULL, n * sizeof(vert_t), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    long *counter = mmap(NULL, 2 * sizeof(long), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    memcpy(sh, V, n * sizeof(vert_t));
    counter[0] = counter[1] = 0;
    double t0 = wall_seconds();
    fflush(NULL);
    for (int w = 0; w < W; w++) {
        pid_t pid = fork();
        if (pid < 0) { perror("fork"); exit(1); }
        if (pid == 0) {
            for (;;) {
                long i = __atomic_fetch_add(counter, 1, __ATOMIC_SEQ_CST);
                if (i >= n) break;
                certify_vertex(sh + i);
                long m = __atomic_add_fetch(counter + 1, 1, __ATOMIC_SEQ_CST);
                if (m % 25 == 0 || m == n) {
                    double el = wall_seconds() - t0;
                    fprintf(stderr, "vertices %ld/%ld  elapsed %.0fs  eta %.0fs\n", m, n, el, el / m * (n - m));
                }
            }
            flint_cleanup_master();
            _exit(0);
        }
    }
    int bad = 0;
    for (int w = 0; w < W; w++) if (wait_worker()) bad = 1;
    if (bad) { fprintf(stderr, "a worker failed\n"); exit(1); }
    memcpy(V, sh, n * sizeof(vert_t));
    munmap(sh, n * sizeof(vert_t));
    munmap(counter, 2 * sizeof(long));
}

/* ------------------------------------------------------------------ corner bound (Arb) */
static double G[KSUB + 1];
static void init_grid(void) { for (int i = 0; i <= KSUB; i++) G[i] = -1.0 + 2.0 * i / KSUB; }   /* exact */
static const int EPS[4][2] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}};

/* rigorous lower bound of D on the box from lower bounds dlo of D at its corners */
static double box_lower(const double *box, const double *dlo)
{
    arb_t ra2, rb2, t, u, q[KSUB + 1][KSUB + 1], m;
    arb_init(ra2); arb_init(rb2); arb_init(t); arb_init(u); arb_init(m);
    arb_set_d(ra2, box[1]); arb_set_d(t, box[0]); arb_sub(ra2, ra2, t, PREC); arb_mul_2exp_si(ra2, ra2, -1); arb_sqr(ra2, ra2, PREC);
    arb_set_d(rb2, box[3]); arb_set_d(t, box[2]); arb_sub(rb2, rb2, t, PREC); arb_mul_2exp_si(rb2, rb2, -1); arb_sqr(rb2, rb2, PREC);
    for (int i = 0; i <= KSUB; i++)
        for (int j = 0; j <= KSUB; j++) {
            arb_init(q[i][j]);
            arb_zero(q[i][j]);
            for (int c = 0; c < 4; c++) {           /* w_c = (1 + ea s)(1 + eb t)/4, exact */
                arb_set_d(t, (1 + EPS[c][0] * G[i]) * (1 + EPS[c][1] * G[j]) / 4);
                arb_set_d(u, dlo[c]);
                arb_addmul(q[i][j], t, u, PREC);
            }
        }
    double best = INFINITY;
    for (int i = 0; i < KSUB; i++)
        for (int j = 0; j < KSUB; j++) {
            double qmin = fmin(fmin(arb_lo_d(q[i][j]), arb_lo_d(q[i + 1][j])), fmin(arb_lo_d(q[i][j + 1]), arb_lo_d(q[i + 1][j + 1])));
            double si = (G[i] <= 0 && G[i + 1] >= 0) ? 0 : fmin(G[i] * G[i], G[i + 1] * G[i + 1]);
            double sj = (G[j] <= 0 && G[j + 1] >= 0) ? 0 : fmin(G[j] * G[j], G[j + 1] * G[j + 1]);
            arb_set_d(t, 1 - si); arb_mul(t, t, ra2, PREC);
            arb_set_d(u, 1 - sj); arb_mul(u, u, rb2, PREC);
            arb_add(t, t, u, PREC); arb_mul_2exp_si(t, t, -2);           /* penalty */
            arb_set_d(m, qmin);
            arb_set_d(u, arb_hi_d(t));
            arb_sub(m, m, u, PREC);
            best = fmin(best, arb_lo_d(m));
        }
    for (int i = 0; i <= KSUB; i++) for (int j = 0; j <= KSUB; j++) arb_clear(q[i][j]);
    arb_clear(ra2); arb_clear(rb2); arb_clear(t); arb_clear(u); arb_clear(m);
    return best;
}

/* box (a, b) inside Phi(inner), inner = (a_lo, a_hi, beta_lo, beta_hi), in ball arithmetic */
static int inside_inner(const double *box, const double *inner)
{
    arb_t x, y;
    arb_init(x); arb_init(y);
    int ok = inner[0] <= box[0] && box[1] <= inner[1];
    arb_set_d(x, box[2]); arb_set_d(y, box[1]); arb_div(x, x, y, PREC);
    ok = ok && arb_lo_d(x) >= inner[2];
    arb_set_d(x, box[3]); arb_set_d(y, box[0]); arb_div(x, x, y, PREC);
    ok = ok && arb_hi_d(x) <= inner[3];
    arb_clear(x); arb_clear(y);
    return ok;
}

/* ------------------------------------------------------------------ re-check (exact rationals) */
static void fq(fmpq_t r, double x) { fmpq_set_double(r, x); }

static int box_lower_exact_gt(const double *box, const double *dlo, double U)
{
    fmpq_t ra2, rb2, t, u, q[KSUB + 1][KSUB + 1], m, Uq;
    fmpq_init(ra2); fmpq_init(rb2); fmpq_init(t); fmpq_init(u); fmpq_init(m); fmpq_init(Uq);
    fq(ra2, box[1]); fq(t, box[0]); fmpq_sub(ra2, ra2, t); fmpq_div_2exp(ra2, ra2, 1); fmpq_mul(ra2, ra2, ra2);
    fq(rb2, box[3]); fq(t, box[2]); fmpq_sub(rb2, rb2, t); fmpq_div_2exp(rb2, rb2, 1); fmpq_mul(rb2, rb2, rb2);
    fq(Uq, U);
    for (int i = 0; i <= KSUB; i++)
        for (int j = 0; j <= KSUB; j++) {
            fmpq_init(q[i][j]);
            for (int c = 0; c < 4; c++) {
                fq(t, (1 + EPS[c][0] * G[i]) * (1 + EPS[c][1] * G[j]) / 4);
                fq(u, dlo[c]);
                fmpq_addmul(q[i][j], t, u);
            }
        }
    int ok = 1;
    for (int i = 0; i < KSUB && ok; i++)
        for (int j = 0; j < KSUB && ok; j++) {
            fmpq_set(m, q[i][j]);
            if (fmpq_cmp(q[i + 1][j], m) < 0) fmpq_set(m, q[i + 1][j]);
            if (fmpq_cmp(q[i][j + 1], m) < 0) fmpq_set(m, q[i][j + 1]);
            if (fmpq_cmp(q[i + 1][j + 1], m) < 0) fmpq_set(m, q[i + 1][j + 1]);
            double si = (G[i] <= 0 && G[i + 1] >= 0) ? 0 : fmin(G[i] * G[i], G[i + 1] * G[i + 1]);
            double sj = (G[j] <= 0 && G[j + 1] >= 0) ? 0 : fmin(G[j] * G[j], G[j + 1] * G[j + 1]);
            fq(t, 1 - si); fmpq_mul(t, t, ra2);
            fq(u, 1 - sj); fmpq_mul(u, u, rb2);
            fmpq_add(t, t, u); fmpq_div_2exp(t, t, 2);
            fmpq_sub(m, m, t);
            if (!(fmpq_cmp(m, Uq) > 0)) ok = 0;
        }
    for (int i = 0; i <= KSUB; i++) for (int j = 0; j <= KSUB; j++) fmpq_clear(q[i][j]);
    fmpq_clear(ra2); fmpq_clear(rb2); fmpq_clear(t); fmpq_clear(u); fmpq_clear(m); fmpq_clear(Uq);
    return ok;
}

static int inside_inner_exact(const double *box, const double *inner)
{
    fmpq_t x, y, z;
    fmpq_init(x); fmpq_init(y); fmpq_init(z);
    int ok = inner[0] <= box[0] && box[1] <= inner[1];
    fq(x, box[2]); fq(y, box[1]); fmpq_div(x, x, y); fq(z, inner[2]); ok = ok && fmpq_cmp(x, z) >= 0;
    fq(x, box[3]); fq(y, box[0]); fmpq_div(x, x, y); fq(z, inner[3]); ok = ok && fmpq_cmp(x, z) <= 0;
    fmpq_clear(x); fmpq_clear(y); fmpq_clear(z);
    return ok;
}

typedef struct { const double *L; long n; } leafset;

static int is_leaf(const leafset *S, const double *b)
{
    for (long k = 0; k < S->n; k++)
        if (S->L[4 * k] == b[0] && S->L[4 * k + 1] == b[1] && S->L[4 * k + 2] == b[2] && S->L[4 * k + 3] == b[3]) return 1;
    return 0;
}

static int covered(const leafset *S, const double *bx, int depth)
{
    if (is_leaf(S, bx)) return 1;
    int any = 0;
    for (long k = 0; k < S->n && !any; k++) {
        const double *l = S->L + 4 * k;
        if (bx[0] <= l[0] && l[1] <= bx[1] && bx[2] <= l[2] && l[3] <= bx[3]) any = 1;
    }
    if (depth >= 60 || !any) return 0;
    double am = 0.5 * (bx[0] + bx[1]), bm = 0.5 * (bx[2] + bx[3]);
    double c[4][4] = {{bx[0], am, bx[2], bm}, {am, bx[1], bx[2], bm}, {bx[0], am, bm, bx[3]}, {am, bx[1], bm, bx[3]}};
    for (int i = 0; i < 4; i++) if (!covered(S, c[i], depth + 1)) return 0;
    return 1;
}

/* re-check of the outer certificate from its stored data */
static int recheck_outer(const char *buf)
{
    init_grid();
    long nb, nv, ni, nw, nin;
    double U = num_key(buf, "U");
    double *win = array_key(buf, "window_a_b", &nw), *inner = array_key(buf, "inner_box_a_beta", &nin);
    double n0d = num_key(buf, "root_grid");
    if (!(n0d >= 1 && n0d <= 63) || n0d != floor(n0d) || nw != 4 || nin != 4) return 0;   /* root grid (arrays of 64 edges), window, inner box */
    int n0 = (int) n0d;
    double *B = array_key(buf, "boxes_flat", &nb), *V = array_key(buf, "vertex_flat", &nv), *I = array_key(buf, "inner_box_list", &ni);
    if (nb % 5 || nv % 3 || ni % 4) return 0;       /* whole records only */
    nb /= 5; nv /= 3; ni /= 4;                      /* boxes_flat: a0 a1 b0 b1 lower; vertex_flat: a b D_lower */
    int ok = 1;
    for (long k = 0; k < nb && ok; k++) {
        const double *bx = B + 5 * k;
        double c[4][2] = {{bx[0], bx[2]}, {bx[1], bx[2]}, {bx[0], bx[3]}, {bx[1], bx[3]}}, dlo[4];
        for (int j = 0; j < 4; j++) {
            long f = -1;
            for (long m = 0; m < nv; m++) if (V[3 * m] == c[j][0] && V[3 * m + 1] == c[j][1]) { f = m; break; }
            if (f < 0) { ok = 0; break; }
            dlo[j] = V[3 * f + 2];
        }
        if (ok && !box_lower_exact_gt(bx, dlo, U)) ok = 0;
    }
    for (long k = 0; k < ni && ok; k++) if (!inside_inner_exact(I + 4 * k, inner)) ok = 0;
    double *L = malloc((nb + ni) * 4 * sizeof(double));
    for (long k = 0; k < nb; k++) memcpy(L + 4 * k, B + 5 * k, 4 * sizeof(double));
    memcpy(L + 4 * nb, I, ni * 4 * sizeof(double));
    leafset S = {L, nb + ni};
    double ae[64], be[64];
    for (int i = 0; i <= n0; i++) {               /* numpy.linspace */
        ae[i] = i == n0 ? win[1] : win[0] + i * ((win[1] - win[0]) / n0);
        be[i] = i == n0 ? win[3] : win[2] + i * ((win[3] - win[2]) / n0);
    }
    for (int i = 0; i < n0 && ok; i++)
        for (int j = 0; j < n0 && ok; j++) {
            double r[4] = {ae[i], ae[i + 1], be[j], be[j + 1]};
            if (!covered(&S, r, 0)) ok = 0;
        }
    free(L); free(B); free(V); free(I); free(win); free(inner);
    return ok;
}

/* exact rational re-derivation of the inner certificate from its stored enclosures */
/* the enclosure "value" of the task of the given kind and direction; 1 if the task is missing or
 * occurs twice, or if its object (which has no nested object) does not hold exactly one value that is
 * two finite numbers. The search for the value does not leave the object of the task. */
static int task_value(fmpq_t lo, fmpq_t hi, const char *buf, const char *kind, int d0, int d1)
{
    char pat[96];
    snprintf(pat, sizeof pat, "\"kind\": \"%s\", \"dir\": [%d, %d]", kind, d0, d1);
    const char *p = strstr(buf, pat);
    if (!p || strstr(p + 1, pat)) { fprintf(stderr, "task %s missing or repeated\n", pat); return 1; }
    const char *end = strchr(p, '}'), *key = "\"value\": [";
    if (!end) return 1;
    const char *v = strstr(p, key);
    if (!v || v >= end) { fprintf(stderr, "task %s has no value\n", pat); return 1; }
    const char *v2 = strstr(v + 1, key);
    if (v2 && v2 < end) { fprintf(stderr, "task %s has two values\n", pat); return 1; }
    v += strlen(key);
    char *e, *e2;
    double a = strtod(v, &e);
    if (e == v || !isfinite(a) || *e != ',') return 1;
    double b = strtod(e + 1, &e2);
    if (e2 == e + 1 || !isfinite(b) || *e2 != ']' || e2 >= end) return 1;
    if (!(a <= b)) { fprintf(stderr, "task %s: the ends of its value are not in order\n", pat); return 1; }
    fq(lo, a);
    fq(hi, b);
    return 0;
}

typedef struct { fmpq_t lo, hi; } qiv;
static void qiv_init(qiv *x) { fmpq_init(x->lo); fmpq_init(x->hi); }
static void qadd(qiv *r, const qiv *x, const qiv *y) { fmpq_add(r->lo, x->lo, y->lo); fmpq_add(r->hi, x->hi, y->hi); }
static void qsub(qiv *r, const qiv *x, const qiv *y) { fmpq_t t; fmpq_init(t); fmpq_sub(t, x->lo, y->hi); fmpq_sub(r->hi, x->hi, y->lo); fmpq_swap(r->lo, t); fmpq_clear(t); }
static void qscal(qiv *r, const qiv *x, long num, long den) { fmpq_t c; fmpq_init(c); fmpq_set_si(c, num, den); fmpq_mul(r->lo, x->lo, c); fmpq_mul(r->hi, x->hi, c); fmpq_clear(c); }
static void qmul(qiv *r, const qiv *x, const qiv *y)
{
    fmpq_t p[4];
    for (int i = 0; i < 4; i++) fmpq_init(p[i]);
    fmpq_mul(p[0], x->lo, y->lo); fmpq_mul(p[1], x->lo, y->hi); fmpq_mul(p[2], x->hi, y->lo); fmpq_mul(p[3], x->hi, y->hi);
    int mi = 0, ma = 0;
    for (int i = 1; i < 4; i++) { if (fmpq_cmp(p[i], p[mi]) < 0) mi = i; if (fmpq_cmp(p[i], p[ma]) > 0) ma = i; }
    fmpq_set(r->lo, p[mi]); fmpq_set(r->hi, p[ma]);
    for (int i = 0; i < 4; i++) fmpq_clear(p[i]);
}

static int recheck_inner(const char *buf)
{
    qiv Haa, Hbb, Hss, Hab, faaa, fbbb, S, Dm, fabb, faab, dA, dB, t, u;
    qiv *all[] = {&Haa, &Hbb, &Hss, &Hab, &faaa, &fbbb, &S, &Dm, &fabb, &faab, &dA, &dB, &t, &u};
    for (unsigned i = 0; i < sizeof all / sizeof *all; i++) qiv_init(all[i]);
    int tbad = 0;
    tbad |= task_value(Haa.lo, Haa.hi, buf, "H", 1, 0);
    tbad |= task_value(Hbb.lo, Hbb.hi, buf, "H", 0, 1);
    tbad |= task_value(Hss.lo, Hss.hi, buf, "H", 1, 1);
    qsub(&Hab, &Hss, &Haa); qsub(&Hab, &Hab, &Hbb); qscal(&Hab, &Hab, 1, 2);
    tbad |= task_value(faaa.lo, faaa.hi, buf, "T3", 1, 0);
    tbad |= task_value(fbbb.lo, fbbb.hi, buf, "T3", 0, 1);
    tbad |= task_value(S.lo, S.hi, buf, "T3", 1, 1);
    tbad |= task_value(Dm.lo, Dm.hi, buf, "T3", 1, -1);
    if (tbad) return 0;
    qadd(&fabb, &S, &Dm); qscal(&t, &faaa, 2, 1); qsub(&fabb, &fabb, &t); qscal(&fabb, &fabb, 1, 6);
    qsub(&faab, &S, &Dm); qscal(&t, &fbbb, 2, 1); qsub(&faab, &faab, &t); qscal(&faab, &faab, 1, 6);
    long n, nc, np;
    double *box = array_key(buf, "box_a_beta", &n), *c = array_key(buf, "centre_a_beta", &nc), *ps = array_key(buf, "Pi_s", &np);
    if (n != 4 || nc != 2 || np != 4) return 0;
    fmpq_t cq;
    fmpq_init(cq);
    fq(dA.lo, box[0]); fq(dA.hi, box[1]); fq(cq, c[0]); fmpq_sub(dA.lo, dA.lo, cq); fmpq_sub(dA.hi, dA.hi, cq);
    fq(dB.lo, box[2]); fq(dB.hi, box[3]); fq(cq, c[1]); fmpq_sub(dB.lo, dB.lo, cq); fmpq_sub(dB.hi, dB.hi, cq);
    qmul(&t, &faaa, &dA); qmul(&u, &faab, &dB); qadd(&t, &t, &u); qadd(&Haa, &Haa, &t);
    qmul(&t, &faab, &dA); qmul(&u, &fabb, &dB); qadd(&t, &t, &u); qadd(&Hab, &Hab, &t);
    qmul(&t, &fabb, &dA); qmul(&u, &fbbb, &dB); qadd(&t, &t, &u); qadd(&Hbb, &Hbb, &t);
    fmpq_t det, h2, x, y;
    fmpq_init(det); fmpq_init(h2); fmpq_init(x); fmpq_init(y);
    fmpq_mul(det, Haa.lo, Hbb.lo);
    fmpq_mul(x, Hab.lo, Hab.lo); fmpq_mul(y, Hab.hi, Hab.hi);
    fmpq_sub(det, det, fmpq_cmp(x, y) > 0 ? x : y);
    double det_lower = num_key(buf, "det_lower"), lam = num_key(buf, "lambda_min_lower");
    int ok = fmpq_sgn(Haa.lo) > 0 && fmpq_sgn(Hbb.lo) > 0;
    fq(x, det_lower);
    ok = ok && fmpq_cmp(det, x) >= 0 && fmpq_sgn(x) > 0;
    fmpq_add(y, Haa.hi, Hbb.hi);
    fmpq_div(y, det, y);
    fq(x, lam);
    ok = ok && fmpq_cmp(y, x) >= 0;
    ok = ok && box[0] <= ps[0] && ps[1] <= box[1] && box[2] <= ps[2] && ps[3] <= box[3];
    fq(x, box[2]); fmpq_set_si(y, 1, 1); ok = ok && fmpq_cmp(x, y) > 0;
    fq(x, box[3]); fmpq_mul(x, x, x); fmpq_set_si(y, 2, 1); ok = ok && fmpq_cmp(x, y) < 0;
    free(box); free(c); free(ps);
    return ok;
}

/* ------------------------------------------------------------------ main */
int main(int argc, char **argv)
{
    const char *planf = NULL, *out = NULL, *innf = NULL, *outf = NULL, *farf = NULL;
    int W = 16, recheck = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--plan") && i + 1 < argc) planf = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--workers") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--init") && i + 1 < argc) INIT = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else if (!strcmp(argv[i], "--recheck")) recheck = 1;
        else if (!strcmp(argv[i], "--inner") && i + 1 < argc) innf = argv[++i];
        else if (!strcmp(argv[i], "--outer") && i + 1 < argc) outf = argv[++i];
        else if (!strcmp(argv[i], "--farfield") && i + 1 < argc) farf = argv[++i];
        else { fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
    }
    if (recheck) {
        if (!innf || !outf || !farf) { fprintf(stderr, "--recheck needs --inner, --outer and --farfield\n"); return 2; }
        char *bi = read_file(innf), *bo = read_file(outf);
        long n1, n2, n3;
        double *x1 = array_key(bi, "box_a_beta", &n1), *x2 = array_key(bo, "inner_box_a_beta", &n2);
        int same = n1 == 4 && n2 == 4 && !memcmp(x1, x2, 4 * sizeof(double));
        /* the threshold and the window of the cover are those of the far-field certificate */
        const char *fr = cr_root(cr_file(farf)), *fw = cr_object(fr, "window");
        double fu, fwin[4], *ow = array_key(bo, "window_a_b", &n3);
        int far = fw && cr_all_true(fw, "check_a", 2) && cr_all_true(fw, "check_b", 2) && !cr_scalar(fr, "U", &fu) && !cr_scalar(fw, "a_min", fwin) && !cr_scalar(fw, "a_max", fwin + 1)
                  && !cr_scalar(fw, "b_min", fwin + 2) && !cr_scalar(fw, "b_max", fwin + 3)
                  && n3 == 4 && !memcmp(ow, fwin, 4 * sizeof(double)) && num_key(bo, "U") == fu;
        int ri = recheck_inner(bi), ro = recheck_outer(bo);
        fprintf(stderr, "recheck: inner (exact rationals) %s ; outer (bounds, inner boxes, cover) %s ; same inner box %s ; "
                        "threshold and window of the far-field certificate %s\n",
                ri ? "True" : "False", ro ? "True" : "False", same ? "True" : "False", far ? "True" : "False");
        return (ri && ro && same && far) ? 0 : 1;
    }
    if (!planf || !out || W < 1) { fprintf(stderr, "usage: family_global_outer --plan F [--workers W >= 1] [--init I] [--prec P] --out F\n"); return 2; }
    init_structure();
    init_grid();
    double w0 = wall_seconds();
    char *pb = read_file(planf);
    long nwin, ninner, nl, ni, nvv, nun;
    double U = num_key(pb, "U");
    double *win = array_key(pb, "window_a_b", &nwin), *inner = array_key(pb, "inner_box_a_beta", &ninner);
    double n0d = num_key(pb, "root_grid");
    if (!(n0d >= 1 && n0d <= 63) || n0d != floor(n0d) || nwin != 4 || ninner != 4) { fprintf(stderr, "the plan has no root grid between 1 and 63, window or inner box\n"); return 1; }
    int n0 = (int) n0d;
    double *L = array_key(pb, "leaves", &nl), *I = array_key(pb, "inner_boxes", &ni), *VV = array_key(pb, "vertices", &nvv);
    if (nl % 4 || ni % 4 || nvv % 3) { fprintf(stderr, "the plan has incomplete records\n"); return 1; }
    nl /= 4; ni /= 4; nvv /= 3;
    free(array_key(pb, "unresolved", &nun));
    if (nun) { fprintf(stderr, "the plan has unresolved boxes\n"); return 1; }
    for (long k = 0; k < ni; k++)
        if (!inside_inner(I + 4 * k, inner)) { fprintf(stderr, "inner box %ld not inside Phi(inner)\n", k); return 1; }
    vert_t *V = calloc(nvv, sizeof(vert_t));
    for (long k = 0; k < nvv; k++) { V[k].a = VV[3 * k]; V[k].b = VV[3 * k + 1]; V[k].tol = VV[3 * k + 2]; }
    qsort(V, nvv, sizeof(vert_t), cmp_tol);         /* tight tolerances (slow) first */
    fprintf(stderr, "plan: %ld boxes, %ld inner, %ld vertices to certify\n", nl, ni, nvv);
    certify_vertices(V, nvv, W);
    double *lower = malloc(nl * sizeof(double));
    long accepted = 0;
    double minlb = INFINITY, vsec = 0;
    for (long k = 0; k < nl; k++) {
        const double *bx = L + 4 * k;
        double c[4][2] = {{bx[0], bx[2]}, {bx[1], bx[2]}, {bx[0], bx[3]}, {bx[1], bx[3]}}, dlo[4];
        for (int j = 0; j < 4; j++) {
            long f = -1;
            for (long m = 0; m < nvv; m++) if (V[m].a == c[j][0] && V[m].b == c[j][1]) { f = m; break; }
            if (f < 0) { fprintf(stderr, "corner missing\n"); return 1; }
            dlo[j] = V[f].D_lower;
        }
        lower[k] = box_lower(bx, dlo);
        if (lower[k] > U) accepted++;
        minlb = fmin(minlb, lower[k]);
    }
    long nfailv = 0;
    for (long m = 0; m < nvv; m++) { vsec += V[m].seconds; nfailv += V[m].failed; }
    int complete = accepted == nl;
    double wall = wall_seconds() - w0;
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "{\n\"window_a_b\": [%.17g, %.17g, %.17g, %.17g],\n\"U\": %.17g,\n\"inner_box_a_beta\": [%.17g, %.17g, %.17g, %.17g],\n",
            win[0], win[1], win[2], win[3], U, inner[0], inner[1], inner[2], inner[3]);
    fprintf(f, "\"root_grid\": %d,\n\"ksub\": %d,\n\"accepted\": %ld,\n\"inner_boxes\": %ld,\n\"unresolved\": [],\n"
               "\"failed_boxes\": %ld,\n\"failed_vertices\": %ld,\n\"complete\": %s,\n\"min_margin_over_U\": %.17g,\n"
               "\"vertices\": %ld,\n\"vertex_seconds\": %.3f,\n\"init_grid\": %d,\n\"arb_precision_bits\": %ld,\n\"seconds\": %.3f,\n",
            n0, KSUB, accepted, ni, nl - accepted, nfailv, complete ? "true" : "false", minlb - U, nvv, vsec, INIT, (long) PREC, wall);
    fprintf(f, "\"boxes\": [");
    for (long k = 0; k < nl; k++)
        fprintf(f, "%s\n {\"box\": [%.17g, %.17g, %.17g, %.17g], \"lower\": %.17g}", k ? "," : "", L[4 * k], L[4 * k + 1], L[4 * k + 2], L[4 * k + 3], lower[k]);
    fprintf(f, "\n],\n\"boxes_flat\": [");
    for (long k = 0; k < nl; k++)
        fprintf(f, "%s%.17g, %.17g, %.17g, %.17g, %.17g", k ? ", " : "", L[4 * k], L[4 * k + 1], L[4 * k + 2], L[4 * k + 3], lower[k]);
    fprintf(f, "],\n\"inner_box_list\": [");
    for (long k = 0; k < ni; k++) fprintf(f, "%s[%.17g, %.17g, %.17g, %.17g]", k ? ", " : "", I[4 * k], I[4 * k + 1], I[4 * k + 2], I[4 * k + 3]);
    fprintf(f, "],\n\"vertex_list\": [");
    for (long m = 0; m < nvv; m++)
        fprintf(f, "%s\n {\"a\": %.17g, \"b\": %.17g, \"b_used\": %.17g, \"tol\": %.17g, \"D\": [%.17g, %.17g], \"D_lower\": %.17g, "
                   "\"boxes\": %ld, \"pieces\": %d, \"failed\": %s, \"seconds\": %.3f}",
                m ? "," : "", V[m].a, V[m].b, V[m].b_used, V[m].tol, V[m].Dlo, V[m].Dhi, V[m].D_lower, V[m].boxes, V[m].pieces,
                V[m].failed ? "true" : "false", V[m].seconds);
    fprintf(f, "\n],\n\"vertex_flat\": [");
    for (long m = 0; m < nvv; m++) fprintf(f, "%s%.17g, %.17g, %.17g", m ? ", " : "", V[m].a, V[m].b, V[m].D_lower);
    fprintf(f, "],\n\"statement\": \"If complete: every box of boxes has D > U (certified corner values and the semi-concavity "
               "vertex bound), every box of inner_box_list lies in Phi(inner_box_a_beta), Phi(a, beta) = (a, a beta), and the "
               "boxes cover window_a_b; hence D(a, b) > U on the window outside Phi(inner_box_a_beta).\",\n");
    json_environment(f, argc, argv, PREC, W, wall, cpu_seconds());
    fprintf(f, "\n}\n");
    fclose(f);
    /* re-check from the stored file */
    char *ob = read_file(out);
    int rc = recheck_outer(ob);
    f = fopen(out, "r+");
    fseek(f, -2, SEEK_END);                          /* append "recheck" before the final brace */
    fprintf(f, ",\n\"recheck\": %s\n}\n", rc ? "true" : "false");
    fclose(f);
    fprintf(stderr, "outer: complete %s recheck %s boxes %ld inner %ld vertices %ld min margin %.17g\n",
            complete ? "True" : "False", rc ? "True" : "False", accepted, ni, nvv, minlb - U);
    return (complete && rc) ? 0 : 1;
}
