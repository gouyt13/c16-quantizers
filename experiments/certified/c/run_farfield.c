/* Certified far-field window for the C16 and aligned families (Lemma lem:farfield), in Arb.
 *
 * For any codebook C = {0} u C_A u C_P with C_A the six planar codewords of radius a and C_P the
 * nine product codewords of radius b (either sign pattern),
 *     gain(C) := E max_{c in C}(2<X,c> - |c|^2) <= g_A(a) + g_P(b),        D = 1 - gain/4,
 * with g_A, g_P the gains of {0} u C_A and {0} u C_P (max(0,x,y) <= max(0,x) + max(0,y)).
 * Union bound: g(r) <= 2 k r E(Z - r/2)_+  (k codewords of norm r, Z ~ N(0,1)), which is
 * decreasing in r for r >= 2 and at most 2 k r phi(0) everywhere.
 * So D(a, b) <= U forces g_A(a) >= Gamma - sup g_P and g_P(b) >= Gamma - sup g_A,
 * Gamma = 4 (1 - U); the suprema are certified by cubature over radius intervals: on each interval
 * a mean-value bound combines the gain at the midpoint with an enclosure of its derivative over the
 * interval. The derivative is enclosed over the whole interval when its cubature converges with at most
 * MAX_ACTIVE active boxes per piece; otherwise over the two halves (recursively), and the enclosure over
 * the interval is the union (ball enclosures over wide radius intervals are too wide to converge).
 *
 * The intervals of each refinement round are evaluated by worker processes (fork; no threads).
 *
 * Usage: run_farfield U [--tol 1e-4] [--init 16] [--prec 128] [--workers 16] --out F */
#include "c16fam.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/arb_hypgeom.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

static slong PREC = 128;
static double TOL = 1e-4;
static int INIT = 16;
static long BOXES = 0, EVALS = 0, SUBINTERVALS = 0;
static int WORKERS = 16;
#define MAX_ACTIVE 16384

/* E(Z - t)_+ = phi(t) - t Q(t) */
static void gauss_pe(arb_t r, const arb_t t)
{
    arb_t phi, q, s;
    arb_init(phi); arb_init(q); arb_init(s);
    arb_sqr(phi, t, PREC);
    arb_mul_2exp_si(phi, phi, -1);
    arb_neg(phi, phi);
    arb_exp(phi, phi, PREC);
    arb_const_pi(s, PREC); arb_mul_2exp_si(s, s, 1); arb_sqrt(s, s, PREC);
    arb_div(phi, phi, s, PREC);
    arb_sqrt_ui(s, 2, PREC);
    arb_div(q, t, s, PREC);
    arb_hypgeom_erfc(q, q, PREC);
    arb_mul_2exp_si(q, q, -1);
    arb_mul(q, q, t, PREC);
    arb_sub(r, phi, q, PREC);
    arb_clear(phi); arb_clear(q); arb_clear(s);
}

/* upper bound of 2 k r E(Z - r/2)_+ over r in [lo, hi] (decreasing factor at lo, increasing at hi) */
static double union_bound(double lo, double hi, int k)
{
    arb_t t, v;
    arb_init(t); arb_init(v);
    arb_set_d(t, lo);
    arb_mul_2exp_si(t, t, -1);
    gauss_pe(v, t);
    arb_set_d(t, hi);
    arb_mul(v, v, t, PREC);
    arb_mul_ui(v, v, 2 * k, PREC);
    double r = arb_hi_d(v);
    arb_clear(t); arb_clear(v);
    return r;
}

/* upper bound 2 k r phi(0) of the gain for radii <= r */
static double union_small(double r, int k)
{
    arb_t t, s;
    arb_init(t); arb_init(s);
    arb_set_d(t, r);
    arb_mul_ui(t, t, 2 * k, PREC);
    arb_const_pi(s, PREC); arb_mul_2exp_si(s, s, 1); arb_sqrt(s, s, PREC);
    arb_div(t, t, s, PREC);
    double v = arb_hi_d(t);
    arb_clear(t); arb_clear(s);
    return v;
}

/* certified single-shell integral of output out over the radius ball R, times 4 C_D; returns the
 * status of the cubature (0 success; with cap > 0, 2 if more than cap active boxes) */
static int shell(arb_t res, const arb_t R, char which, int out, long cap)
{
    params_t P;
    params_init_single(P, R, which, PREC);
    certify_opts o = {1, {out}, TOL, 6, INIT, 60, 0, cap};
    certify_result r;
    certify_result_init(&r);
    int st = certify(&r, P, &o);
    if (st) {
        certify_result_clear(&r);
        params_clear(P);
        if (cap > 0) return st;
        fprintf(stderr, "cubature failed\n");
        exit(1);
    }
    BOXES += r.boxes;
    EVALS += r.evals;
    arb_t cd;
    arb_init(cd);
    C_D(cd, PREC);
    arb_mul(res, cd, r.F[0], PREC);
    arb_mul_ui(res, res, 4, PREC);
    arb_clear(cd);
    certify_result_clear(&r);
    params_clear(P);
    return 0;
}

/* upper bound of |g'| over [x, y]: one cubature over the interval, or the halves (recursively) */
static double deriv_bound(double x, double y, char which)
{
    arb_t R, gp;
    arb_init(R); arb_init(gp);
    arf_t a, b;
    arf_init(a); arf_init(b);
    arf_set_d(a, x); arf_set_d(b, y);
    arb_set_interval_arf(R, a, b, PREC);
    arf_clear(a); arf_clear(b);
    int st = shell(gp, R, which, which == 'A' ? OUT_DA : OUT_DB, MAX_ACTIVE);
    double v;
    if (st == 0) { v = arb_abs_ub_d(gp); SUBINTERVALS++; }
    else {
        if (y - x < 1e-6) { fprintf(stderr, "derivative cubature does not converge on [%.17g, %.17g]\n", x, y); exit(1); }
        double m = 0.5 * (x + y);
        v = fmax(deriv_bound(x, m, which), deriv_bound(m, y, which));
    }
    arb_clear(R); arb_clear(gp);
    return v;
}

/* mean-value bound on [x, y]: sup g <= g(c) + sup|g'| * half-width, c the midpoint;
 * returns the upper bound of the sup and a certified lower bound of g(c) */
static void shell_gain_sup(double *up, double *gclo, double x, double y, char which)
{
    double c = 0.5 * x + 0.5 * y;
    arb_t R, gc, gp, t, half;
    arb_init(R); arb_init(gc); arb_init(gp); arb_init(t); arb_init(half);
    arb_set_d(R, c);
    shell(gc, R, which, OUT_D, 0);
    double gpmax = deriv_bound(x, y, which);          /* sup |g'| over [x, y] */
    {
        arb_t a, b;
        arb_init(a); arb_init(b);
        arb_set_d(a, y); arb_set_d(b, c); arb_sub(a, a, b, PREC);
        arb_set_d(t, c); arb_set_d(b, x); arb_sub(t, t, b, PREC);
        arb_set_d(half, fmax(arb_hi_d(a), arb_hi_d(t)));
        arb_clear(a); arb_clear(b);
    }
    arb_set_d(t, gpmax);
    arb_mul(t, t, half, PREC);
    arb_add(t, t, gc, PREC);
    *up = arb_hi_d(t);
    *gclo = arb_lo_d(gc);
    arb_clear(R); arb_clear(gc); arb_clear(gp); arb_clear(t); arb_clear(half);
}

typedef struct { double x, y, glo, ghi; } cell_t;

/* certified upper bound of sup_{r in [lo, hi]} g(r) within eps of the best lower bound */
static double sup_gain(double *best_lo_out, cell_t **cells_out, int *ncells_out, char which,
                       double lo, double hi, double eps, double w0)
{
    int cap = 1024, dcap = 1024, nw = 0, nd = 0;
    double (*work)[2] = malloc(cap * sizeof *work);
    cell_t *done = malloc(dcap * sizeof *done);
    for (int i = 0;; i++) {                         /* edges = arange(lo, hi + 1e-12, w0), then hi */
        double e = lo + i * w0;
        if (e > hi + 1e-12) break;
        double e2 = lo + (i + 1) * w0;
        if (e2 > hi + 1e-12) { if (e < hi) { work[nw][0] = e; work[nw][1] = hi; nw++; } break; }
        work[nw][0] = e; work[nw][1] = e2; nw++;
    }
    double best_lo = -INFINITY;
    while (nw) {
        cell_t *res = malloc(nw * sizeof *res);
        typedef struct { double x, y, up, glo; long boxes, evals, sub; } job_t;
        job_t *sh = mmap(NULL, nw * sizeof(job_t), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        long *counter = mmap(NULL, sizeof(long), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        for (int i = 0; i < nw; i++) { sh[i].x = work[i][0]; sh[i].y = work[i][1]; }
        *counter = 0;
        fflush(NULL);
        for (int w = 0; w < WORKERS; w++) {
            pid_t pid = fork();
            if (pid < 0) { perror("fork"); exit(1); }
            if (pid == 0) {
                for (;;) {
                    long i = __atomic_fetch_add(counter, 1, __ATOMIC_SEQ_CST);
                    if (i >= nw) break;
                    BOXES = EVALS = SUBINTERVALS = 0;
                    shell_gain_sup(&sh[i].up, &sh[i].glo, sh[i].x, sh[i].y, which);
                    sh[i].boxes = BOXES; sh[i].evals = EVALS; sh[i].sub = SUBINTERVALS;
                }
                flint_cleanup_master();
                _exit(0);
            }
        }
        int bad = 0;
        for (int w = 0; w < WORKERS; w++) if (wait_worker()) bad = 1;
        if (bad) { fprintf(stderr, "a worker failed\n"); exit(1); }
        for (int i = 0; i < nw; i++) {
            res[i] = (cell_t) {sh[i].x, sh[i].y, sh[i].glo, sh[i].up};
            if (sh[i].glo > best_lo) best_lo = sh[i].glo;
            BOXES += sh[i].boxes; EVALS += sh[i].evals; SUBINTERVALS += sh[i].sub;
        }
        munmap(sh, nw * sizeof(job_t));
        munmap(counter, sizeof(long));
        int nres = nw;
        nw = 0;
        for (int i = 0; i < nres; i++) {
            if (res[i].ghi > best_lo + eps && res[i].y - res[i].x > 1e-4) {
                double m = 0.5 * (res[i].x + res[i].y);
                if (nw + 2 > cap) { cap *= 2; work = realloc(work, cap * sizeof *work); }
                work[nw][0] = res[i].x; work[nw][1] = m; nw++;
                work[nw][0] = m; work[nw][1] = res[i].y; nw++;
            } else {
                if (nd + 1 > dcap) { dcap *= 2; done = realloc(done, dcap * sizeof *done); }
                done[nd++] = res[i];
            }
        }
        free(res);
        fprintf(stderr, "  sup_gain %c: refine %d intervals, best lower %.6f\n", which, nw, best_lo);
    }
    double sup_hi = -INFINITY;
    for (int i = 0; i < nd; i++) sup_hi = fmax(sup_hi, done[i].ghi);
    free(work);
    *best_lo_out = best_lo;
    *cells_out = done;
    *ncells_out = nd;
    return sup_hi;
}

/* interval (r_min, r_max) outside which g(r) + g_other_sup < Gamma (union bounds) */
static void radius_window(double *rmin, double *rmax, double *gs, double *gl, int k, double g_other_sup,
                          double Gamma, double lo_guess, double hi_guess)
{
    double need = Gamma - g_other_sup;
    double r_max = hi_guess, r_min = lo_guess;
    while (union_bound(r_max, r_max, k) >= need) r_max += 0.05;
    while (union_small(r_min, k) >= need) r_min *= 0.9;
    if (!(r_max >= 2)) { fprintf(stderr, "r_max < 2\n"); exit(1); }
    *rmin = r_min; *rmax = r_max;
    *gs = union_small(r_min, k);
    *gl = union_bound(r_max, r_max, k);
}

int main(int argc, char **argv)
{
    const char *Us = NULL, *out = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--tol") && i + 1 < argc) TOL = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--init") && i + 1 < argc) INIT = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else if (!strcmp(argv[i], "--workers") && i + 1 < argc) WORKERS = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!Us) Us = argv[i];
        else { fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!Us || !out || WORKERS < 1) { fprintf(stderr, "usage: run_farfield U [--tol T] [--init I] [--prec P] [--workers W >= 1] --out F\n"); return 2; }
    double w0 = wall_seconds();
    double U = strtod(Us, NULL);
    arb_t t;
    arb_init(t);
    arb_set_d(t, U);
    arb_sub_ui(t, t, 1, PREC);
    arb_neg(t, t);
    arb_mul_ui(t, t, 4, PREC);
    double Gamma = arb_lo_d(t);                      /* gain needed for D <= U */
    double lo = 0.05, hi = 5.0, sups[2], sup_hi[2], best[2], tails[2][2];
    cell_t *cells[2];
    int ncells[2];
    const char W[2] = {'A', 'P'};
    const int KK[2] = {6, 9};
    for (int w = 0; w < 2; w++) {
        sup_hi[w] = sup_gain(&best[w], &cells[w], &ncells[w], W[w], lo, hi, 2e-3, 0.25);
        tails[w][0] = union_small(lo, KK[w]);
        tails[w][1] = union_bound(hi, hi, KK[w]);
        sups[w] = fmax(sup_hi[w], fmax(tails[w][0], tails[w][1]));
        fprintf(stderr, "%c %.17g %.17g small %.6g large %.6g\n", W[w], sups[w], best[w], tails[w][0], tails[w][1]);
    }
    double amin, amax, gs, gl, bmin, bmax, hs, hl;
    radius_window(&amin, &amax, &gs, &gl, 6, sups[1], Gamma, 0.2, 2.0);
    radius_window(&bmin, &bmax, &hs, &hl, 9, sups[0], Gamma, 0.2, 2.0);
    int ca[2] = {gs + sups[1] < Gamma, gl + sups[1] < Gamma}, cb[2] = {hs + sups[0] < Gamma, hl + sups[0] < Gamma};
    double wall = wall_seconds() - w0;
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "{\n\"U\": %.17g,\n\"Gamma_lower\": %.17g", U, Gamma);
    for (int w = 0; w < 2; w++) {
        fprintf(f, ",\n\"g%c\": {\"sup_upper\": %.17g, \"sup_on_grid_upper\": %.17g, \"best_lower\": %.17g, "
                   "\"tails\": {\"small\": %.17g, \"large\": %.17g}, \"intervals\": %d, \"cells\": [",
                W[w], sups[w], sup_hi[w], best[w], tails[w][0], tails[w][1], ncells[w]);
        for (int i = 0; i < ncells[w]; i++)
            fprintf(f, "%s[%.17g, %.17g, %.17g, %.17g]", i ? ", " : "", cells[w][i].x, cells[w][i].y, cells[w][i].glo, cells[w][i].ghi);
        fprintf(f, "]}");
    }
    fprintf(f, ",\n\"window\": {\"a_min\": %.17g, \"a_max\": %.17g, \"b_min\": %.17g, \"b_max\": %.17g, "
               "\"gA_bounds_outside\": [%.17g, %.17g], \"gP_bounds_outside\": [%.17g, %.17g], "
               "\"check_a\": [%s, %s], \"check_b\": [%s, %s]}",
            amin, amax, bmin, bmax, gs, gl, hs, hl, ca[0] ? "true" : "false", ca[1] ? "true" : "false",
            cb[0] ? "true" : "false", cb[1] ? "true" : "false");
    fprintf(f, ",\n\"tol\": %.17g, \"init_grid\": %d, \"max_active_per_piece\": %d, \"derivative_subintervals\": %ld, \"boxes\": %ld, "
               "\"evals\": %ld, \"arb_precision_bits\": %ld,\n\"seconds\": %.3f",
            TOL, INIT, MAX_ACTIVE, SUBINTERVALS, BOXES, EVALS, (long) PREC, wall);
    fprintf(f, ",\n\"statement\": \"For both G-invariant families, D(a, b) <= U implies a_min < a < a_max and "
               "b_min < b < b_max (a = planar radius, b = product radius).\",\n");
    json_environment(f, argc, argv, PREC, WORKERS, wall, cpu_seconds());
    fprintf(f, "\n}\n");
    fclose(f);
    fprintf(stderr, "window a (%.6f, %.6f) b (%.6f, %.6f); checks %d %d %d %d; %.1f s\n", amin, amax, bmin, bmax,
            ca[0], ca[1], cb[0], cb[1], wall);
    return (ca[0] && ca[1] && cb[0] && cb[1]) ? 0 : 1;
}
