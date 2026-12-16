/* Certified critical point of the C16-4D family (paper Theorem thm:cert-local), in Arb
 * (coordinates (a, beta), beta = b/a, a = rho, b = sqrt2 gamma).
 *
 * Stages (see the paper, appendix on validated computation):
 *   local   D and grad D at the numerical minimizer p0 (tolerance 1e-10), the Hessian over the box
 *           p0 + [-r, r]^2 (r = 1e-6) from second Taylor coefficients along (1,0), (0,1), (1,1)
 *           (polarization), and the Krawczyk test on that box: exactly one critical point in it;
 *           the Hessian enclosure is positive definite; enclosure of D at the critical point.
 *   refine  Krawczyk on a box of half-width r (5e-8) at the midpoint of the first image box.
 * p0 is the order-256 stationary point of experiments/numerics/radii/population.py (floating point).
 *
 * Usage: family_optimum [--r 1e-6] [--r-refine 5e-8] [--init 16] [--prec 128] --out F */
#include "c16fam.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static slong PREC = 128;
static int INIT = 16;
static FILE *OUT;

static const double A0 = 1.6978502236580286;   /* population.py order-256 stationary point */

static void ball_interval(arb_t r, double lo, double hi)
{
    arf_t a, b;
    arf_init(a); arf_init(b);
    arf_set_d(a, lo); arf_set_d(b, hi);
    arb_set_interval_arf(r, a, b, PREC);
    arf_clear(a); arf_clear(b);
}

/* D and (dD/da, dD/dbeta) at the parameter point (a, beta) = (A, B) */
static void point_eval(arb_t D, arb_t ga, arb_t gd, double *secs, const arb_t A, const arb_t B, double tol)
{
    params_t P;
    if (params_init(P, A, B, PREC)) { fprintf(stderr, "pieces not decided at the point\n"); exit(1); }
    certify_opts o = {3, {OUT_D, OUT_DA, OUT_DB}, tol, 6, INIT, 60, 0, 0};
    certify_result r;
    certify_result_init(&r);
    if (certify(&r, P, &o)) exit(1);
    arb_t cd, da, db;
    arb_init(cd); arb_init(da); arb_init(db);
    C_D(cd, PREC);
    arb_mul(D, cd, r.F[0], PREC); arb_sub_ui(D, D, 1, PREC); arb_neg(D, D);
    arb_mul(da, cd, r.F[1], PREC); arb_neg(da, da);
    arb_mul(db, cd, r.F[2], PREC); arb_neg(db, db);
    arb_mul(ga, db, B, PREC); arb_add(ga, ga, da, PREC);     /* dD/da + dD/db beta */
    arb_mul(gd, db, A, PREC);                                 /* dD/db a */
    *secs = r.seconds;
    arb_clear(cd); arb_clear(da); arb_clear(db);
    certify_result_clear(&r);
    params_clear(P);
}

/* -(C_D F_H 2): second Taylor coefficient along (da, db) times 2 over the box A x B */
static void second(arb_t r2, double *secs, const arb_t A, const arb_t B, int da, int db, double tol)
{
    arb_poly_t a, b;
    arb_poly_init(a); arb_poly_init(b);
    arb_poly_set_arb(a, A); arb_poly_set_coeff_si(a, 1, da);
    arb_poly_set_arb(b, B); arb_poly_set_coeff_si(b, 1, db);
    params_t P;
    if (params_init_series(P, a, b, 3, FAM_C16, PREC)) { fprintf(stderr, "pieces not decided on the box\n"); exit(1); }
    certify_opts o = {1, {OUT_H}, tol, 6, INIT, 60, 0, 0};
    certify_result r;
    certify_result_init(&r);
    if (certify(&r, P, &o)) exit(1);
    arb_t cd;
    arb_init(cd);
    C_D(cd, PREC);
    arb_mul(r2, cd, r.F[0], PREC);
    arb_mul_2exp_si(r2, r2, 1);
    arb_neg(r2, r2);
    *secs += r.seconds;
    fprintf(stderr, "    second (%d, %d): %ld boxes, %.1f s\n", da, db, r.boxes, r.seconds);
    arb_clear(cd);
    certify_result_clear(&r);
    params_clear(P);
    arb_poly_clear(a); arb_poly_clear(b);
}

/* Hessian of D in (a, beta) over A x B (the box does not straddle beta = 1 here) */
static void hess_box(arb_struct *H, double *secs, const arb_t A, const arb_t B, double tol)
{
    arb_t Hss;
    arb_init(Hss);
    *secs = 0;
    second(H + 0, secs, A, B, 1, 0, tol);           /* Haa */
    second(H + 3, secs, A, B, 0, 1, tol);           /* Hbb */
    second(Hss, secs, A, B, 1, 1, tol);
    arb_sub(H + 1, Hss, H + 0, PREC);
    arb_sub(H + 1, H + 1, H + 3, PREC);
    arb_mul_2exp_si(H + 1, H + 1, -1);              /* Hab by polarization */
    arb_set(H + 2, H + 1);
    arb_clear(Hss);
}

typedef struct {
    int unique;
    double box[4], centre[2];
    arb_struct K[2], H[4], g[2];
    double hess_seconds;
} kraw_t;

static void kraw_init(kraw_t *k) { for (int i = 0; i < 2; i++) { arb_init(k->K + i); arb_init(k->g + i); } for (int i = 0; i < 4; i++) arb_init(k->H + i); }

/* Krawczyk test on box = (a0, a1, d0, d1) with the certified gradient g at the centre */
static void krawczyk(kraw_t *k, const double *box, const double *c, const arb_t ga, const arb_t gd, double h_tol)
{
    arb_t A, B, t, R0, R1;
    arb_init(A); arb_init(B); arb_init(t); arb_init(R0); arb_init(R1);
    memcpy(k->box, box, sizeof k->box);
    k->centre[0] = c[0]; k->centre[1] = c[1];
    arb_set(k->g + 0, ga); arb_set(k->g + 1, gd);
    ball_interval(A, box[0], box[1]);
    ball_interval(B, box[2], box[3]);
    hess_box(k->H, &k->hess_seconds, A, B, h_tol);
    /* Y = inverse of the midpoint Hessian, rounded to doubles (a fixed matrix) */
    double m[4], Y[4];
    for (int i = 0; i < 4; i++) m[i] = arf_get_d(arb_midref(k->H + i), ARF_RND_NEAR);
    double det = m[0] * m[3] - m[1] * m[2];
    Y[0] = m[3] / det; Y[1] = -m[1] / det; Y[2] = -m[2] / det; Y[3] = m[0] / det;
    arb_set_d(t, c[0]); arb_sub(R0, A, t, PREC);   /* box - centre */
    arb_set_d(t, c[1]); arb_sub(R1, B, t, PREC);
    const arb_struct *R[2] = {R0, R1};
    k->unique = 1;
    for (int i = 0; i < 2; i++) {
        arb_t acc, Mij, y;
        arb_init(acc); arb_init(Mij); arb_init(y);
        arb_set_d(acc, c[i]);
        for (int j = 0; j < 2; j++) { arb_set_d(y, Y[2 * i + j]); arb_submul(acc, k->g + j, y, PREC); }
        for (int j = 0; j < 2; j++) {
            arb_set_si(Mij, i == j);
            for (int l = 0; l < 2; l++) { arb_set_d(y, Y[2 * i + l]); arb_submul(Mij, k->H + 2 * l + j, y, PREC); }
            arb_addmul(acc, Mij, R[j], PREC);
        }
        arb_set(k->K + i, acc);
        arb_set_d(y, box[2 * i]);
        if (!arb_gt(acc, y)) k->unique = 0;
        arb_set_d(y, box[2 * i + 1]);
        if (!arb_lt(acc, y)) k->unique = 0;
        arb_clear(acc); arb_clear(Mij); arb_clear(y);
    }
    arb_clear(A); arb_clear(B); arb_clear(t); arb_clear(R0); arb_clear(R1);
}

static void json_kraw(const kraw_t *k, const char *Dc_key, const arb_t Dc)
{
    fprintf(OUT, "{\"status\": \"%s\", \"box\": [%.17g, %.17g, %.17g, %.17g], \"centre\": [%.17g, %.17g], \"K\": [",
            k->unique ? "unique" : "undecided", k->box[0], k->box[1], k->box[2], k->box[3], k->centre[0], k->centre[1]);
    json_interval(OUT, k->K + 0); fprintf(OUT, ", "); json_interval(OUT, k->K + 1);
    fprintf(OUT, "], \"%s\": ", Dc_key);
    if (Dc) json_interval(OUT, Dc); else fprintf(OUT, "null");
    fprintf(OUT, ", \"grad_centre\": ["); json_interval(OUT, k->g + 0); fprintf(OUT, ", "); json_interval(OUT, k->g + 1);
    fprintf(OUT, "], \"hessian\": [["); json_interval(OUT, k->H + 0); fprintf(OUT, ", "); json_interval(OUT, k->H + 1);
    fprintf(OUT, "], ["); json_interval(OUT, k->H + 2); fprintf(OUT, ", "); json_interval(OUT, k->H + 3);
    fprintf(OUT, "]], \"hess_seconds\": %.3f", k->hess_seconds);
}

/* clip the Krawczyk image to the box */
static void clip(arb_t r, const arb_t K, double lo, double hi)
{
    ball_interval(r, fmax(arb_lo_d(K), lo), fmin(arb_hi_d(K), hi));
}

int main(int argc, char **argv)
{
    double r_small = 1e-6, r_ref = 5e-8;
    const char *out = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--r") && i + 1 < argc) r_small = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--r-refine") && i + 1 < argc) r_ref = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--init") && i + 1 < argc) INIT = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else { fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!out) { fprintf(stderr, "usage: family_optimum [--r R] [--r-refine R] [--init I] [--prec P] --out F\n"); return 2; }
    double w0 = wall_seconds();
    const double B0 = sqrt(2.0) * 1.2080096595307206, D0 = B0 / A0;
    arb_t A, Bt, D, ga, gd, t, u, Ka, Kd, dA, dD, quad, lin, rho, gam, s2;
    arb_init(A); arb_init(Bt); arb_init(D); arb_init(ga); arb_init(gd); arb_init(t); arb_init(u);
    arb_init(Ka); arb_init(Kd); arb_init(dA); arb_init(dD); arb_init(quad); arb_init(lin);
    arb_init(rho); arb_init(gam); arb_init(s2);
    arb_sqrt_ui(s2, 2, PREC);

    /* local stage */
    double tp0;
    arb_set_d(A, A0); arb_set_d(Bt, D0);
    point_eval(D, ga, gd, &tp0, A, Bt, 1e-10);
    fprintf(stderr, "p0 D "); arb_fprintd(stderr, D, 17); fprintf(stderr, " (%.1f s)\n", tp0);
    double U = arb_hi_d(D);
    double small[4] = {A0 - r_small, A0 + r_small, D0 - r_small, D0 + r_small}, c0[2] = {A0, D0};
    kraw_t ks;
    kraw_init(&ks);
    krawczyk(&ks, small, c0, ga, gd, 1e-5);
    fprintf(stderr, "small %s\n", ks.unique ? "unique" : "undecided");
    clip(Ka, ks.K + 0, small[0], small[1]);
    clip(Kd, ks.K + 1, small[2], small[3]);
    arb_set_d(t, A0); arb_sub(dA, Ka, t, PREC);
    arb_set_d(t, D0); arb_sub(dD, Kd, t, PREC);
    arb_sqr(quad, dA, PREC); arb_mul(quad, quad, ks.H + 0, PREC);
    arb_mul(t, dA, dD, PREC); arb_mul(t, t, ks.H + 1, PREC); arb_mul_2exp_si(t, t, 1); arb_add(quad, quad, t, PREC);
    arb_sqr(t, dD, PREC); arb_mul(t, t, ks.H + 3, PREC); arb_add(quad, quad, t, PREC);
    arb_mul_2exp_si(quad, quad, -1);
    arb_mul(lin, ga, dA, PREC); arb_addmul(lin, gd, dD, PREC);
    arb_add(t, D, lin, PREC); arb_add(t, t, quad, PREC);
    double Dstar_lo = arb_lo_d(t);
    arb_set(rho, Ka);
    arb_mul(gam, Ka, Kd, PREC); arb_div(gam, gam, s2, PREC);
    /* every symmetric matrix in the enclosure is positive definite: h11 > 0, h11 h22 - h12^2 > 0 */
    arb_set_d(t, arb_lo_d(ks.H + 0));
    arb_set_d(u, arb_lo_d(ks.H + 3));
    arb_mul(t, t, u, PREC);
    arb_set_d(u, arb_abs_ub_d(ks.H + 1));
    arb_sqr(u, u, PREC);
    arb_set_d(u, arb_hi_d(u));
    arb_sub(t, t, u, PREC);
    double det_lo = arb_lo_d(t);
    int pd = arb_is_positive(ks.H + 0) && arb_is_positive(ks.H + 3) && det_lo > 0;
    double m00 = 0.5 * (arb_lo_d(ks.H + 0) + arb_hi_d(ks.H + 0)), m01 = 0.5 * (arb_lo_d(ks.H + 1) + arb_hi_d(ks.H + 1)),
           m11 = 0.5 * (arb_lo_d(ks.H + 3) + arb_hi_d(ks.H + 3));
    double tr = m00 + m11, dd = sqrt((m00 - m11) * (m00 - m11) + 4 * m01 * m01);
    double t_local = wall_seconds() - w0;

    /* refine stage: second Krawczyk step centred at the midpoint of the first image */
    double ca = 0.5 * (arb_lo_d(ks.K + 0) + arb_hi_d(ks.K + 0)), cb = 0.5 * (arb_lo_d(ks.K + 1) + arb_hi_d(ks.K + 1));
    arb_t Dc, ga2, gd2, Ka2, Kb2;
    arb_init(Dc); arb_init(ga2); arb_init(gd2); arb_init(Ka2); arb_init(Kb2);
    double tpc;
    arb_set_d(A, ca); arb_set_d(Bt, cb);
    point_eval(Dc, ga2, gd2, &tpc, A, Bt, 1e-10);
    double box2[4] = {ca - r_ref, ca + r_ref, cb - r_ref, cb + r_ref}, c2[2] = {ca, cb};
    kraw_t kr;
    kraw_init(&kr);
    krawczyk(&kr, box2, c2, ga2, gd2, 1e-5);
    fprintf(stderr, "refined %s\n", kr.unique ? "unique" : "undecided");
    clip(Ka2, kr.K + 0, box2[0], box2[1]);
    clip(Kb2, kr.K + 1, box2[2], box2[3]);
    double wall = wall_seconds() - w0;

    OUT = fopen(out, "w");
    if (!OUT) { perror(out); return 1; }
    fprintf(OUT, "{\n\"local\": {\"p0\": {\"a\": %.17g, \"beta\": %.17g, \"b\": %.17g, \"D\": ", A0, D0, A0 * D0);
    json_interval(OUT, D);
    fprintf(OUT, ", \"grad_a_beta\": ["); json_interval(OUT, ga); fprintf(OUT, ", "); json_interval(OUT, gd);
    fprintf(OUT, "], \"cubature_seconds\": %.3f},\n \"krawczyk_small\": ", tp0);
    json_kraw(&ks, "D_centre", NULL);
    fprintf(OUT, "},\n \"minimizer\": {\"a\": "); json_interval(OUT, Ka);
    fprintf(OUT, ", \"beta\": "); json_interval(OUT, Kd);
    fprintf(OUT, ", \"rho\": "); json_interval(OUT, rho);
    fprintf(OUT, ", \"gamma\": "); json_interval(OUT, gam);
    arb_mul(t, Ka, Kd, PREC);
    fprintf(OUT, ", \"b\": "); json_interval(OUT, t);
    fprintf(OUT, "},\n \"Dstar\": [%.17g, %.17g], \"U\": %.17g,\n \"hessian_positive_definite\": %s, \"hessian_det_lower\": %.17g,\n"
                 " \"hessian_mid_eigs_a_beta\": [%.17g, %.17g], \"stage_seconds\": %.3f},\n",
            Dstar_lo, U, U, pd ? "true" : "false", det_lo, 0.5 * (tr - dd), 0.5 * (tr + dd), t_local);
    fprintf(OUT, "\"local_refined\": ");
    json_kraw(&kr, "D_centre", Dc);
    arb_mul(t, Ka2, Kb2, PREC); arb_div(t, t, s2, PREC);
    fprintf(OUT, ", \"minimizer\": {\"a\": "); json_interval(OUT, Ka2);
    fprintf(OUT, ", \"beta\": "); json_interval(OUT, Kb2);
    fprintf(OUT, ", \"rho\": "); json_interval(OUT, Ka2);
    fprintf(OUT, ", \"gamma\": "); json_interval(OUT, t);
    fprintf(OUT, "}, \"cubature_seconds\": %.3f},\n", tpc);
    fprintf(OUT, "\"init_grid\": %d,\n\"arb_precision_bits\": %ld,\n\"seconds\": %.3f,\n", INIT, (long) PREC, wall);
    json_environment(OUT, argc, argv, PREC, 1, wall, cpu_seconds());
    fprintf(OUT, "\n}\n");
    fclose(OUT);
    fprintf(stderr, "PD %d det_lo %.6g; small %d refined %d; %.1f s\n", pd, det_lo, ks.unique, kr.unique, wall);
    return (ks.unique && kr.unique && pd) ? 0 : 1;
}
