/* Global minimum of the C16 family, inner box (paper Theorem thm:cert-global, step (v)), in Arb.
 *
 * The Hessian of D~(a, beta) = D(a, a beta) is positive definite on the box Pi_L = centre +- R
 * (centred form: certified Hessian at the centre c plus certified enclosures of all third
 * derivatives over Pi_L times p - c), so D~ is strictly convex on Pi_L. Second directional
 * derivatives along (1,0), (0,1), (1,1) at c and third directional derivatives along (1,0), (0,1),
 * (1,1), (1,-1) over Pi_L give all entries by polarization:
 *   D3[u,u,u] = faaa u1^3 + 3 faab u1^2 u2 + 3 fabb u1 u2^2 + fbbb u2^3.
 * The centre is the midpoint of the refined Krawczyk enclosure (family_optimum output), and Pi_s,
 * the box of Theorem cert-local, must lie in Pi_L. The seven cubatures run in worker processes.
 *
 * Usage: family_global_inner --optimum certified_family_optimum.json [--R 4e-4] [--h-tol 1e-5]
 *        [--t-tol 1e-2] [--workers 7] [--init 16] [--prec 128] --out F */
#include "certread.h"
#include "c16fam.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

static slong PREC = 128;
static int INIT = 16;

typedef struct {
    int kind;                    /* 2: second derivative at the centre, 3: third over the box */
    int dir[2];
    double A[2], B[2];           /* parameter ranges (a point when lo = hi) */
    double tol;
    double lo, hi;               /* certified enclosure of the derivative */
    char ball[96];
    long boxes;
    double seconds;
} task_t;

static void ball_interval(arb_t r, double lo, double hi)
{
    arf_t a, b;
    arf_init(a); arf_init(b);
    arf_set_d(a, lo); arf_set_d(b, hi);
    arb_set_interval_arf(r, a, b, PREC);
    arf_clear(a); arf_clear(b);
}

static void run_task(task_t *t)
{
    double t0 = wall_seconds();
    arb_t A, B, cd, v;
    arb_init(A); arb_init(B); arb_init(cd); arb_init(v);
    ball_interval(A, t->A[0], t->A[1]);
    ball_interval(B, t->B[0], t->B[1]);
    arb_poly_t a, b;
    arb_poly_init(a); arb_poly_init(b);
    arb_poly_set_arb(a, A); arb_poly_set_coeff_si(a, 1, t->dir[0]);
    arb_poly_set_arb(b, B); arb_poly_set_coeff_si(b, 1, t->dir[1]);
    params_t P;
    slong ni = t->kind == 2 ? 3 : 4;
    if (params_init_series(P, a, b, ni, FAM_C16, PREC)) { fprintf(stderr, "pieces not decided\n"); exit(1); }
    certify_opts o2 = {1, {OUT_H}, t->tol, 6, INIT, 60, 0, 0};
    certify_opts o3 = {4, {OUT_T0, OUT_T1, OUT_T2, OUT_T3}, t->tol, 6, INIT, 60, 0, 0};
    certify_result r;
    certify_result_init(&r);
    if (certify(&r, P, t->kind == 2 ? &o2 : &o3)) exit(1);
    C_D(cd, PREC);
    if (t->kind == 2) {                             /* -(C_D F_H) 2 */
        arb_mul(v, cd, r.F[0], PREC);
        arb_mul_2exp_si(v, v, 1);
    } else {                                        /* -(C_D F_T3) 6 */
        arb_mul(v, cd, r.F[3], PREC);
        arb_mul_ui(v, v, 6, PREC);
    }
    arb_neg(v, v);
    t->lo = arb_lo_d(v);
    t->hi = arb_hi_d(v);
    char *s = arb_get_str(v, 20, 0);
    snprintf(t->ball, sizeof t->ball, "%s", s);
    flint_free(s);
    t->boxes = r.boxes;
    t->seconds = wall_seconds() - t0;
    certify_result_clear(&r);
    params_clear(P);
    arb_poly_clear(a); arb_poly_clear(b);
    arb_clear(A); arb_clear(B); arb_clear(cd); arb_clear(v);
}

static void run_parallel(task_t *tasks, int n, int W)
{
    task_t *sh = mmap(NULL, n * sizeof(task_t), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    long *counter = mmap(NULL, sizeof(long), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    memcpy(sh, tasks, n * sizeof(task_t));
    *counter = 0;
    fflush(NULL);
    for (int w = 0; w < W; w++) {
        pid_t pid = fork();
        if (pid < 0) { perror("fork"); exit(1); }
        if (pid == 0) {
            for (;;) {
                long i = __atomic_fetch_add(counter, 1, __ATOMIC_SEQ_CST);
                if (i >= n) break;
                run_task(sh + i);
                fprintf(stderr, "inner task %s (%d, %d) [%.17g, %.17g] %.0fs\n", sh[i].kind == 2 ? "H" : "T3",
                        sh[i].dir[0], sh[i].dir[1], sh[i].lo, sh[i].hi, sh[i].seconds);
            }
            flint_cleanup_master();
            _exit(0);
        }
    }
    int bad = 0;
    for (int w = 0; w < W; w++) if (wait_worker()) bad = 1;
    if (bad) { fprintf(stderr, "a worker failed\n"); exit(1); }
    memcpy(tasks, sh, n * sizeof(task_t));
    munmap(sh, n * sizeof(task_t));
    munmap(counter, sizeof(long));
}

static void get(arb_t r, const task_t *T, int n, int kind, int d0, int d1)
{
    for (int i = 0; i < n; i++)
        if (T[i].kind == kind && T[i].dir[0] == d0 && T[i].dir[1] == d1) { ball_interval(r, T[i].lo, T[i].hi); return; }
    abort();
}

int main(int argc, char **argv)
{
    const char *opt = NULL, *out = NULL;
    double R = 4e-4, h_tol = 1e-5, t_tol = 1e-2;
    int W = 7;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--optimum") && i + 1 < argc) opt = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--R") && i + 1 < argc) R = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--h-tol") && i + 1 < argc) h_tol = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--t-tol") && i + 1 < argc) t_tol = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--workers") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--init") && i + 1 < argc) INIT = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else { fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!opt || !out || W < 1) { fprintf(stderr, "usage: family_global_inner --optimum F [--workers W >= 1] [...] --out F\n"); return 2; }
    /* the certificate of the critical point: both Krawczyk tests must have given a unique critical point; the box of
     * the first test, and the refined minimizer: "local_refined" / "minimizer": {"a": [..], "beta": [..]} */
    double alo, ahi, blo, bhi, ps[4], pa[2], pb2[2];
    {
        const char *root = cr_root(cr_file(opt)), *lr = cr_object(root, "local_refined"), *mn = cr_object(lr, "minimizer");
        const char *ks = cr_object(cr_object(root, "local"), "krawczyk_small");
        if (!mn || !ks || !cr_string_is(lr, "status", "unique") || !cr_string_is(ks, "status", "unique")
            || cr_vector(mn, "a", pa, 2) || cr_vector(mn, "beta", pb2, 2) || cr_vector(ks, "box", ps, 4)
            || !(pa[0] <= pa[1]) || !(pb2[0] <= pb2[1]) || !(ps[0] < ps[1]) || !(ps[2] < ps[3])) {
            fprintf(stderr, "%s is not a passed certificate of the critical point\n", opt); return 1;
        }
        alo = pa[0]; ahi = pa[1]; blo = pb2[0]; bhi = pb2[1];
    }
    double ca = 0.5 * (alo + ahi), cb = 0.5 * (blo + bhi);
    double box[4] = {ca - R, ca + R, cb - R, cb + R};
    arb_t s2, t, u;
    arb_init(s2); arb_init(t); arb_init(u);
    arb_sqrt_ui(s2, 2, PREC);
    arb_set_d(t, box[3]);
    if (!(1.0 < box[2] && arb_lt(t, s2))) { fprintf(stderr, "inner box must lie in 1 < beta < sqrt2\n"); return 1; }
    double w0 = wall_seconds();
    task_t T[7];
    int n = 0, D2[3][2] = {{1, 0}, {0, 1}, {1, 1}}, D3[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
    for (int k = 0; k < 3; k++) {
        task_t x = {2, {D2[k][0], D2[k][1]}, {ca, ca}, {cb, cb}, h_tol, 0, 0, "", 0, 0};
        T[n++] = x;
    }
    for (int k = 0; k < 4; k++) {
        task_t x = {3, {D3[k][0], D3[k][1]}, {box[0], box[1]}, {box[2], box[3]}, t_tol, 0, 0, "", 0, 0};
        T[n++] = x;
    }
    run_parallel(T, n, W);
    arb_t Haa, Hbb, Hss, Hab, faaa, fbbb, S, Dm, fabb, faab, dA, dB, HaaB, HabB, HbbB;
    arb_init(Haa); arb_init(Hbb); arb_init(Hss); arb_init(Hab); arb_init(faaa); arb_init(fbbb); arb_init(S);
    arb_init(Dm); arb_init(fabb); arb_init(faab); arb_init(dA); arb_init(dB); arb_init(HaaB); arb_init(HabB); arb_init(HbbB);
    get(Haa, T, n, 2, 1, 0); get(Hbb, T, n, 2, 0, 1); get(Hss, T, n, 2, 1, 1);
    arb_sub(Hab, Hss, Haa, PREC); arb_sub(Hab, Hab, Hbb, PREC); arb_mul_2exp_si(Hab, Hab, -1);
    get(faaa, T, n, 3, 1, 0); get(fbbb, T, n, 3, 0, 1); get(S, T, n, 3, 1, 1); get(Dm, T, n, 3, 1, -1);
    arb_add(fabb, S, Dm, PREC); arb_mul_2exp_si(t, faaa, 1); arb_sub(fabb, fabb, t, PREC); arb_div_ui(fabb, fabb, 6, PREC);
    arb_sub(faab, S, Dm, PREC); arb_mul_2exp_si(t, fbbb, 1); arb_sub(faab, faab, t, PREC); arb_div_ui(faab, faab, 6, PREC);
    ball_interval(dA, box[0], box[1]); arb_set_d(t, ca); arb_sub(dA, dA, t, PREC);
    ball_interval(dB, box[2], box[3]); arb_set_d(t, cb); arb_sub(dB, dB, t, PREC);
    arb_set(HaaB, Haa); arb_addmul(HaaB, faaa, dA, PREC); arb_addmul(HaaB, faab, dB, PREC);
    arb_set(HabB, Hab); arb_addmul(HabB, faab, dA, PREC); arb_addmul(HabB, fabb, dB, PREC);
    arb_set(HbbB, Hbb); arb_addmul(HbbB, fabb, dA, PREC); arb_addmul(HbbB, fbbb, dB, PREC);
    /* min over the interval matrix of Haa Hbb - Hab^2 (valid when Haa, Hbb > 0) */
    arb_set_d(t, arb_lo_d(HaaB)); arb_set_d(u, arb_lo_d(HbbB)); arb_mul(t, t, u, PREC);
    arb_sqr(u, HabB, PREC); arb_set_d(u, arb_hi_d(u)); arb_sub(t, t, u, PREC);
    double det_lo = arb_lo_d(t);
    arb_add(t, HaaB, HbbB, PREC);
    double trace_hi = arb_hi_d(t);
    int pd = arb_is_positive(HaaB) && arb_is_positive(HbbB) && det_lo > 0;
    double lam_lo = NAN;
    if (pd) { arb_set_d(t, det_lo); arb_set_d(u, trace_hi); arb_div(t, t, u, PREC); lam_lo = arb_lo_d(t); }
    int contains = box[0] <= ps[0] && ps[1] <= box[1] && box[2] <= ps[2] && ps[3] <= box[3];
    double wall = wall_seconds() - w0;

    FILE *o = fopen(out, "w");
    if (!o) { perror(out); return 1; }
    fprintf(o, "{\n\"centre_a_beta\": [%.17g, %.17g],\n\"R\": %.17g,\n\"box_a_beta\": [%.17g, %.17g, %.17g, %.17g],\n"
               "\"h_tol\": %.17g,\n\"t_tol\": %.17g,\n", ca, cb, R, box[0], box[1], box[2], box[3], h_tol, t_tol);
    fprintf(o, "\"hessian_centre\": {\"aa\": "); json_interval(o, Haa); fprintf(o, ", \"ab\": "); json_interval(o, Hab);
    fprintf(o, ", \"bb\": "); json_interval(o, Hbb); fprintf(o, ", \"dir11\": "); json_interval(o, Hss);
    fprintf(o, "},\n\"third\": {\"aaa\": "); json_interval(o, faaa); fprintf(o, ", \"aab\": "); json_interval(o, faab);
    fprintf(o, ", \"abb\": "); json_interval(o, fabb); fprintf(o, ", \"bbb\": "); json_interval(o, fbbb);
    fprintf(o, ", \"dir11\": "); json_interval(o, S); fprintf(o, ", \"dir1m1\": "); json_interval(o, Dm);
    fprintf(o, "},\n\"hessian_box\": {\"aa\": "); json_interval(o, HaaB); fprintf(o, ", \"ab\": "); json_interval(o, HabB);
    fprintf(o, ", \"bb\": "); json_interval(o, HbbB);
    fprintf(o, "},\n\"det_lower\": %.17g,\n\"trace_upper\": %.17g,\n\"lambda_min_lower\": %.17g,\n\"positive_definite\": %s,\n\"tasks\": [",
            det_lo, trace_hi, lam_lo, pd ? "true" : "false");
    for (int i = 0; i < n; i++)
        fprintf(o, "%s\n {\"kind\": \"%s\", \"dir\": [%d, %d], \"A\": [%.17g, %.17g], \"B\": [%.17g, %.17g], \"tol\": %.17g, "
                   "\"value\": [%.17g, %.17g], \"ball\": \"%s\", \"boxes\": %ld, \"seconds\": %.3f}",
                i ? "," : "", T[i].kind == 2 ? "H" : "T3", T[i].dir[0], T[i].dir[1], T[i].A[0], T[i].A[1], T[i].B[0], T[i].B[1],
                T[i].tol, T[i].lo, T[i].hi, T[i].ball, T[i].boxes, T[i].seconds);
    fprintf(o, "\n],\n\"contains_Pi_s\": %s,\n\"Pi_s\": [%.17g, %.17g, %.17g, %.17g],\n\"init_grid\": %d,\n\"arb_precision_bits\": %ld,\n"
               "\"seconds\": %.3f,\n", contains ? "true" : "false", ps[0], ps[1], ps[2], ps[3], INIT, (long) PREC, wall);
    fprintf(o, "\"statement\": \"If positive_definite: every symmetric matrix with entries in hessian_box is positive "
               "definite, so the Hessian of D~(a, beta) = D(a, a beta) is positive definite on box_a_beta and D~ is "
               "strictly convex there.\",\n");
    json_environment(o, argc, argv, PREC, W, wall, cpu_seconds());
    fprintf(o, "\n}\n");
    fclose(o);
    fprintf(stderr, "inner: positive definite %s det >= %.6g lambda_min >= %.6g contains Pi_s %s\n",
            pd ? "True" : "False", det_lo, lam_lo, contains ? "True" : "False");
    return (pd && contains) ? 0 : 1;
}
