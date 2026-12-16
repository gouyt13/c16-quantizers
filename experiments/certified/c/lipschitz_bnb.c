/* Certified lower bound D > U over all radii for a G-invariant family by a quadtree in (a, b) using
 * certified point values and an analytic Lipschitz bound, in Arb.
 *
 * Lipschitz bound (valid for every codebook {0} u A_s(a) u P_t(b)): by the envelope formula
 * dD/da = (a P(A) - E[<X,e> 1_A]) / 2, where A is the union of the planar cells and e the unit
 * vector of the cell's codeword; on A, <X,e> >= a/2 >= 0 (the codeword beats the origin) and
 * <X,e> <= |X|, so |dD/da| <= max(a, E|X|)/2 with E|X| = (3/4) sqrt(2 pi); likewise
 * |dD/db| <= max(b, E|X|)/2. Hence on a box with centre c and half-widths (r_a, r_b),
 * D >= D(c) - max(a_hi, E|X|) r_a / 2 - max(b_hi, E|X|) r_b / 2.
 * The window and U are read from the far-field certificate.
 *
 * Usage: lipschitz_bnb FAMILY --farfield certified_farfield.json [--workers 16] [--tol 1e-3]
 *        [--min-width 1e-3] [--init 16] [--prec 128] --out F
 *        lipschitz_bnb --recheck F    (re-check of a stored output from its data alone, exact rationals:
 *        every box's Lipschitz lower bound recomputed from its stored centre value exceeds U, and the
 *        boxes are the leaves of a quadtree of the 16 x 16 root grid of the window)
 * Worker processes take boxes one at a time from a shared counter (fork; no threads). */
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
static double TOL = 1e-3;
static int INIT = 16, FAMILY = FAM_ALIGNED;

typedef struct {
    double box[4];               /* a0, a1, b0, b1 */
    double ca, cb;               /* point used for the centre value */
    double Dlo, Dhi, D_lower;
    int status;                  /* 1 value (accepted), 0 split, -1 failed */
    double seconds;
    long boxes;
} rec_t;

static void D_at(arb_t D, double a, double b, int *ok)
{
    arb_t A, B, beta, cd;
    arb_init(A); arb_init(B); arb_init(beta); arb_init(cd);
    arb_set_d(A, a);
    arb_set_d(B, b);
    if (a == b) arb_one(beta);                      /* a = b exactly */
    else arb_div(beta, B, A, PREC);
    params_t P;
    if (params_init_family(P, A, beta, FAMILY, PREC)) { *ok = 0; params_clear(P); goto done; }
    certify_opts o = {1, {OUT_D}, TOL, 6, INIT, 60, 0, 0};
    certify_result r;
    certify_result_init(&r);
    if (certify(&r, P, &o)) { fprintf(stderr, "cubature failed at (%.17g, %.17g)\n", a, b); exit(1); }
    C_D(cd, PREC);
    arb_mul(D, cd, r.F[0], PREC);
    arb_sub_ui(D, D, 1, PREC);
    arb_neg(D, D);
    *ok = 1;
    certify_result_clear(&r);
    params_clear(P);
done:
    arb_clear(A); arb_clear(B); arb_clear(beta); arb_clear(cd);
}

static void box_task(rec_t *r, double U)
{
    double t0 = wall_seconds();
    double a0 = r->box[0], a1 = r->box[1], b0 = r->box[2], b1 = r->box[3];
    double ca = 0.5 * (a0 + a1), cb = 0.5 * (b0 + b1), bb = cb;
    arb_t D, t, u, ra, rb, La, Lb, er;
    arb_init(D); arb_init(t); arb_init(u); arb_init(ra); arb_init(rb); arb_init(La); arb_init(Lb); arb_init(er);
    int ok = 0;
    for (int k = 0; k < 8 && !ok; k++) {            /* a point near the centre with decided pieces */
        bb = cb * (1 + k * 1e-9);
        D_at(D, ca, bb, &ok);
    }
    if (!ok) { fprintf(stderr, "no unambiguous point found\n"); exit(1); }
    /* half-widths (exact differences, rounded up) */
    arb_set_d(t, a1); arb_set_d(u, ca); arb_sub(t, t, u, PREC); double x1 = arb_hi_d(t);
    arb_set_d(t, ca); arb_set_d(u, a0); arb_sub(t, t, u, PREC); double x2 = arb_hi_d(t);
    arb_set_d(ra, fmax(x1, x2));
    arb_set_d(t, b1); arb_set_d(u, bb); arb_sub(t, t, u, PREC); x1 = arb_hi_d(t);
    arb_set_d(t, bb); arb_set_d(u, b0); arb_sub(t, t, u, PREC); x2 = arb_hi_d(t);
    arb_set_d(rb, fmax(x1, x2));
    arb_const_pi(er, PREC); arb_mul_2exp_si(er, er, 1); arb_sqrt(er, er, PREC);
    arb_mul_ui(er, er, 3, PREC); arb_mul_2exp_si(er, er, -2);      /* E|X| = (3/4) sqrt(2 pi) */
    arb_set_d(La, fmax(arb_hi_d(er), a1)); arb_mul_2exp_si(La, La, -1);
    arb_set_d(Lb, fmax(arb_hi_d(er), b1)); arb_mul_2exp_si(Lb, Lb, -1);
    arb_mul(t, La, ra, PREC);
    arb_mul(u, Lb, rb, PREC);
    arb_add(t, t, u, PREC);
    arb_sub(t, D, t, PREC);
    r->ca = ca; r->cb = bb;
    r->Dlo = arb_lo_d(D); r->Dhi = arb_hi_d(D);
    r->D_lower = arb_lo_d(t);
    r->status = r->D_lower > U ? 1 : 0;
    r->seconds = wall_seconds() - t0;
    arb_clear(D); arb_clear(t); arb_clear(u); arb_clear(ra); arb_clear(rb); arb_clear(La); arb_clear(Lb); arb_clear(er);
}

/* evaluate the n boxes in recs with W worker processes */
static void run_parallel(rec_t *recs, long n, int W, double U)
{
    rec_t *sh = mmap(NULL, n * sizeof(rec_t), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    long *counter = mmap(NULL, sizeof(long), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (sh == MAP_FAILED || counter == MAP_FAILED) { perror("mmap"); exit(1); }
    memcpy(sh, recs, n * sizeof(rec_t));
    *counter = 0;
    fflush(NULL);
    for (int w = 0; w < W; w++) {
        pid_t pid = fork();
        if (pid < 0) { perror("fork"); exit(1); }
        if (pid == 0) {
            for (;;) {
                long i = __atomic_fetch_add(counter, 1, __ATOMIC_SEQ_CST);
                if (i >= n) break;
                box_task(sh + i, U);
            }
            flint_cleanup_master();
            _exit(0);
        }
    }
    int bad = 0;
    for (int w = 0; w < W; w++) {
        if (wait_worker()) bad = 1;
    }
    if (bad) { fprintf(stderr, "a worker failed\n"); exit(1); }
    memcpy(recs, sh, n * sizeof(rec_t));
    munmap(sh, n * sizeof(rec_t));
    munmap(counter, sizeof(long));
}

static double json_number(const char *buf, const char *key)
{
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(buf, pat);
    if (!p) { fprintf(stderr, "key %s not found\n", key); exit(1); }
    return strtod(p + strlen(pat), NULL);
}

/* ------------------------------------------------------------------ re-check (exact rationals) */
static char *read_all(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1);
    if (fread(b, 1, n, f) != (size_t) n) exit(1);
    b[n] = '\0';
    fclose(f);
    return b;
}

typedef struct { double b[4]; } bx4;

static int is_leaf4(const bx4 *L, long n, const double *b)
{
    for (long k = 0; k < n; k++)
        if (L[k].b[0] == b[0] && L[k].b[1] == b[1] && L[k].b[2] == b[2] && L[k].b[3] == b[3]) return 1;
    return 0;
}

static int covered4(const bx4 *L, long n, const double *bx, int depth)
{
    if (is_leaf4(L, n, bx)) return 1;
    int any = 0;
    for (long k = 0; k < n && !any; k++)
        if (bx[0] <= L[k].b[0] && L[k].b[1] <= bx[1] && bx[2] <= L[k].b[2] && L[k].b[3] <= bx[3]) any = 1;
    if (depth >= 60 || !any) return 0;
    double am = 0.5 * (bx[0] + bx[1]), bm = 0.5 * (bx[2] + bx[3]);
    double c[4][4] = {{bx[0], am, bx[2], bm}, {am, bx[1], bx[2], bm}, {bx[0], am, bm, bx[3]}, {am, bx[1], bm, bx[3]}};
    for (int i = 0; i < 4; i++) if (!covered4(L, n, c[i], depth + 1)) return 0;
    return 1;
}

static int recheck(const char *path)
{
    char *buf = read_all(path);
    double U = json_number(buf, "U");
    const char *w = strstr(buf, "\"window_a_b\":");
    double win[4];
    w = strchr(w, '[');
    for (int k = 0; k < 4; k++) { win[k] = strtod(w + 1, (char **) &w); w = strchr(w, k < 3 ? ',' : ']'); }
    /* E|X| = (3/4) sqrt(2 pi) < er (a double from Arb), so max(er, a1)/2 >= the Lipschitz constant */
    arb_t e;
    arb_init(e);
    arb_const_pi(e, PREC); arb_mul_2exp_si(e, e, 1); arb_sqrt(e, e, PREC); arb_mul_ui(e, e, 3, PREC); arb_mul_2exp_si(e, e, -2);
    double er = arb_hi_d(e);
    arb_clear(e);
    long cap = 4096, n = 0;
    bx4 *L = malloc(cap * sizeof(bx4));
    fmpq_t x, y, z, Uq, lo;
    fmpq_init(x); fmpq_init(y); fmpq_init(z); fmpq_init(Uq); fmpq_init(lo);
    fmpq_set_double(Uq, U);
    int ok = 1;
    const char *p = buf;
    while ((p = strstr(p, "{\"box\": ["))) {
        double v[4], c[2], dc[2], dl;
        p += 8;                                   /* at '[' */
        for (int k = 0; k < 4; k++) { v[k] = strtod(p + 1, (char **) &p); }
        p = strstr(p, "\"centre\": [") + 11; c[0] = strtod(p, (char **) &p); c[1] = strtod(p + 1, (char **) &p);
        p = strstr(p, "\"D_centre\": [") + 13; dc[0] = strtod(p, (char **) &p); dc[1] = strtod(p + 1, (char **) &p);
        p = strstr(p, "\"D_lower\": ") + 11; dl = strtod(p, (char **) &p);
        int value = strncmp(strstr(p, "\"status\": \"") + 11, "value", 5) == 0;
        if (n == cap) { cap *= 2; L = realloc(L, cap * sizeof(bx4)); }
        memcpy(L[n++].b, v, sizeof v);
        /* lower bound D(c) - max(a1, er)/2 r_a - max(b1, er)/2 r_b with r = max distance from the centre */
        fmpq_set_double(lo, dc[0]);
        for (int d = 0; d < 2; d++) {
            fmpq_set_double(x, v[2 * d + 1]); fmpq_set_double(y, c[d]); fmpq_sub(x, x, y);
            fmpq_set_double(y, c[d]); fmpq_set_double(z, v[2 * d]); fmpq_sub(y, y, z);
            if (fmpq_cmp(y, x) > 0) fmpq_set(x, y);                     /* r */
            fmpq_set_double(y, fmax(v[2 * d + 1], er)); fmpq_div_2exp(y, y, 1);
            fmpq_mul(x, x, y);
            fmpq_sub(lo, lo, x);
        }
        (void) dl;   /* the stored D_lower comes from the full ball and may exceed lo by an ulp */
        if (!value || fmpq_cmp(lo, Uq) <= 0) ok = 0;
    }
    double ae[17], be[17];
    for (int i = 0; i <= 16; i++) {
        ae[i] = i == 16 ? win[1] : win[0] + i * ((win[1] - win[0]) / 16);
        be[i] = i == 16 ? win[3] : win[2] + i * ((win[3] - win[2]) / 16);
    }
    for (int i = 0; i < 16 && ok; i++)
        for (int j = 0; j < 16 && ok; j++) {
            double r[4] = {ae[i], ae[i + 1], be[j], be[j + 1]};
            if (!covered4(L, n, r, 0)) ok = 0;
        }
    fprintf(stderr, "recheck: %ld boxes; Lipschitz bounds from the stored centre values, all > U, cover of the window: %s\n",
            n, ok ? "True" : "False");
    fmpq_clear(x); fmpq_clear(y); fmpq_clear(z); fmpq_clear(Uq); fmpq_clear(lo);
    free(L); free(buf);
    return ok;
}

int main(int argc, char **argv)
{
    const char *fam = NULL, *ffpath = NULL, *out = NULL;
    int W = 16, max_rounds = 30, n0 = 16;
    double min_width = 1e-3;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--recheck") && i + 1 < argc) return recheck(argv[i + 1]) ? 0 : 1;
        if (!strcmp(argv[i], "--farfield") && i + 1 < argc) ffpath = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--workers") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tol") && i + 1 < argc) TOL = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--min-width") && i + 1 < argc) min_width = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--init") && i + 1 < argc) INIT = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else if (!fam) fam = argv[i];
        else { fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!fam || !ffpath || !out || W < 1 || n0 < 1 || n0 > 63) {
        fprintf(stderr, "usage: lipschitz_bnb FAMILY --farfield F [--workers W] [--tol T] [--min-width M] [--init I] [--prec P] --out F\n");
        return 2;
    }
    if (!strcmp(fam, "aligned")) FAMILY = FAM_ALIGNED;
    else if (!strcmp(fam, "c16")) FAMILY = FAM_C16;
    else { fprintf(stderr, "family must be aligned or c16\n"); return 2; }
    const char *fr = cr_root(cr_file(ffpath)), *fw = cr_object(fr, "window");
    double U, a_min, a_max, b_min, b_max;
    if (!fw || !cr_all_true(fw, "check_a", 2) || !cr_all_true(fw, "check_b", 2) || cr_scalar(fr, "U", &U) || cr_scalar(fw, "a_min", &a_min) || cr_scalar(fw, "a_max", &a_max)
        || cr_scalar(fw, "b_min", &b_min) || cr_scalar(fw, "b_max", &b_max) || !(0 < a_min && a_min < a_max && 0 < b_min && b_min < b_max)) {
        fprintf(stderr, "cannot read the threshold and the window from %s\n", ffpath); return 1;
    }
    double w0 = wall_seconds();
    /* root grid: numpy.linspace(min, max, n0 + 1) */
    double ae[64], be[64];
    for (int i = 0; i <= n0; i++) {
        ae[i] = i == n0 ? a_max : a_min + i * ((a_max - a_min) / n0);
        be[i] = i == n0 ? b_max : b_min + i * ((b_max - b_min) / n0);
    }
    long nwork = 0, cap = 1024, nrec = 0, rcap = 4096;
    rec_t *work = malloc(cap * sizeof(rec_t)), *recs = malloc(rcap * sizeof(rec_t));
    for (int i = 0; i < n0; i++)
        for (int j = 0; j < n0; j++) {
            rec_t r = {{ae[i], ae[i + 1], be[j], be[j + 1]}, 0, 0, 0, 0, 0, 0, 0, 0};
            work[nwork++] = r;
        }
    int rnd;
    for (rnd = 1; rnd <= max_rounds && nwork; rnd++) {
        double t0 = wall_seconds();
        run_parallel(work, nwork, W, U);
        long nn = 0, nvalue = 0, nfailed = 0;
        rec_t *next = malloc(4 * nwork * sizeof(rec_t));
        for (long k = 0; k < nwork; k++) {
            rec_t *r = work + k;
            if (r->status == 0) {
                double a0 = r->box[0], a1 = r->box[1], b0 = r->box[2], b1 = r->box[3];
                if (fmax(a1 - a0, b1 - b0) < min_width) r->status = -1;
                else {
                    double am = 0.5 * (a0 + a1), bm = 0.5 * (b0 + b1);
                    rec_t c = {{0}, 0, 0, 0, 0, 0, 0, 0, 0};
                    c.box[0] = a0; c.box[1] = am; c.box[2] = b0; c.box[3] = bm; next[nn++] = c;
                    c.box[0] = am; c.box[1] = a1; c.box[2] = b0; c.box[3] = bm; next[nn++] = c;
                    c.box[0] = a0; c.box[1] = am; c.box[2] = bm; c.box[3] = b1; next[nn++] = c;
                    c.box[0] = am; c.box[1] = a1; c.box[2] = bm; c.box[3] = b1; next[nn++] = c;
                    continue;
                }
            }
            if (nrec == rcap) { rcap *= 2; recs = realloc(recs, rcap * sizeof(rec_t)); }
            recs[nrec++] = *r;
        }
        for (long k = 0; k < nrec; k++) { if (recs[k].status == 1) nvalue++; else nfailed++; }
        fprintf(stderr, "round %d: %ld boxes in %.0fs; next %ld; {'value': %ld%s}\n", rnd, nwork,
                wall_seconds() - t0, nn, nvalue, nfailed ? ", 'FAILED': ..." : "");
        free(work);
        work = next;
        nwork = nn;
        if (nwork > cap) cap = nwork;
    }
    if (nwork) { fprintf(stderr, "max rounds\n"); return 1; }
    long nfail = 0;
    double minlo = INFINITY, mincentre = INFINITY;
    for (long k = 0; k < nrec; k++) {
        if (recs[k].status < 0) nfail++;
        minlo = fmin(minlo, recs[k].D_lower);
        mincentre = fmin(mincentre, recs[k].Dlo);
    }
    double wall = wall_seconds() - w0;
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "{\n\"family\": \"%s\",\n\"window_a_b\": [%.17g, %.17g, %.17g, %.17g],\n\"U\": %.17g,\n\"tol\": %.17g,\n"
               "\"min_width\": %.17g,\n\"init_grid\": %d,\n\"boxes\": %ld,\n\"failed\": [",
            fam, a_min, a_max, b_min, b_max, U, TOL, min_width, INIT, nrec);
    for (long k = 0, first = 1; k < nrec; k++)
        if (recs[k].status < 0) {
            fprintf(f, "%s[%.17g, %.17g, %.17g, %.17g]", first ? "" : ", ", recs[k].box[0], recs[k].box[1], recs[k].box[2], recs[k].box[3]);
            first = 0;
        }
    fprintf(f, "],\n\"complete\": %s,\n\"min_D_lower\": %.17g,\n\"min_D_centre\": %.17g,\n\"arb_precision_bits\": %ld,\n"
               "\"seconds\": %.3f,\n\"records\": [", nfail ? "false" : "true", minlo, mincentre, (long) PREC, wall);
    for (long k = 0; k < nrec; k++) {
        rec_t *r = recs + k;
        fprintf(f, "%s\n {\"box\": [%.17g, %.17g, %.17g, %.17g], \"centre\": [%.17g, %.17g], \"D_centre\": [%.17g, %.17g], "
                   "\"D_lower\": %.17g, \"status\": \"%s\", \"seconds\": %.3f}",
                k ? "," : "", r->box[0], r->box[1], r->box[2], r->box[3], r->ca, r->cb, r->Dlo, r->Dhi, r->D_lower,
                r->status > 0 ? "value" : "FAILED", r->seconds);
    }
    fprintf(f, "\n],\n\"statement\": \"If complete: D > U for all (a, b) in the window; outside the window D > U by the "
               "far-field lemma (certified_farfield.json).\",\n");
    json_environment(f, argc, argv, PREC, W, wall, cpu_seconds());
    fprintf(f, "\n}\n");
    fclose(f);
    fprintf(stderr, "done %ld boxes; complete %s min lower %.17g\n", nrec, nfail ? "False" : "True", minlo);
    return nfail ? 1 : 0;
}
