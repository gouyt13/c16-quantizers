/* Certified optimum of the planar D3 family T3S1 (sixteen points, N(0, I_2)) in Arb.
 *
 * 1. Krawczyk test for the family gradient on the box m +- r around the floating-point optimum m:
 *    existence and uniqueness of a critical point p* in the box, and an enclosure (one refinement
 *    step on the image box).
 * 2. Cholesky in Arb of the family Hessian enclosure on the box: positive definite for every
 *    parameter in the box, so p* is a strict local minimizer of the family.
 * 3. Certified distortion at the six-decimal parameters v and the bound
 *    0 <= D(v) - D(p*) <= max over the box of (v - p*)^T H (v - p*) / 2.
 * The start m is a floating-point Newton iterate (not part of the proof): eight steps of Newton's method on the
 * midpoints of the gradient and of the Hessian of the family, from the optimum rounded to five decimals. It can
 * also be given as exact doubles on the command line.
 *
 * Usage: planar_optimum [--start M1 M2 M3 M4 M5] [--r 1e-6] [--n 8] [--tol 1e-14] [--prec 128] --out F */
#include "planar.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define N 5
static slong PREC = 128;
static pl_family FAM;

static void ball_interval(arb_t r, double lo, double hi)
{
    arf_t a, b;
    arf_init(a); arf_init(b);
    arf_set_d(a, lo); arf_set_d(b, hi);
    arb_set_interval_arf(r, a, b, PREC);
    arf_clear(a); arf_clear(b);
}

/* gradient of the family distortion at the point m (degenerate box) */
static void evaluate_point(arb_struct *g, const pl_rule *R, const double *m, const arb_mat_t J)
{
    arb_struct P[N], G[2 * PL_KMAX];
    arb_t D;
    arb_init(D);
    for (int k = 0; k < N; k++) { arb_init(P + k); arb_set_d(P + k, m[k]); }
    for (int k = 0; k < 2 * PL_KMAX; k++) arb_init(G + k);
    pl_box B;
    if (pl_box_init(&B, FAM, P, PREC) || pl_distortion_gradient(D, G, &B, R)) {
        fprintf(stderr, "topology not certified at the point\n");
        exit(1);
    }
    pl_param_gradient(g, J, G, PREC);
    pl_box_clear(&B);
    for (int k = 0; k < N; k++) arb_clear(P + k);
    for (int k = 0; k < 2 * PL_KMAX; k++) arb_clear(G + k);
    arb_clear(D);
}

/* family Hessian enclosure over the box [lo, hi] */
static void box_hessian(arb_mat_t Hp, const pl_rule *R, const double *lo, const double *hi, const arb_mat_t J)
{
    arb_struct P[N], p[PL_KMAX], mx[PL_KMAX], my[PL_KMAX];
    for (int k = 0; k < N; k++) { arb_init(P + k); ball_interval(P + k, lo[k], hi[k]); }
    for (int k = 0; k < PL_KMAX; k++) { arb_init(p + k); arb_init(mx + k); arb_init(my + k); }
    pl_box B;
    if (pl_box_init(&B, FAM, P, PREC)) { fprintf(stderr, "degenerate float topology\n"); exit(1); }
    arb_mat_t H;
    arb_mat_init(H, 2 * B.K, 2 * B.K);
    if (pl_cell_stats(p, mx, my, H, 1, &B, R)) { fprintf(stderr, "topology not certified on the box\n"); exit(1); }
    pl_param_hessian(Hp, J, H, PREC);
    arb_mat_clear(H);
    pl_box_clear(&B);
    for (int k = 0; k < N; k++) arb_clear(P + k);
    for (int k = 0; k < PL_KMAX; k++) { arb_clear(p + k); arb_clear(mx + k); arb_clear(my + k); }
}

/* Krawczyk operator K = m - Y g(m) + (I - Y H)(box - m) on the box m +- r */
static int krawczyk(arb_struct *K, arb_mat_t H, double *lo, double *hi, const pl_rule *R,
                    const double *m, double r, const arb_mat_t J)
{
    arb_struct g[N];
    for (int k = 0; k < N; k++) { arb_init(g + k); lo[k] = m[k] - r; hi[k] = m[k] + r; }
    evaluate_point(g, R, m, J);
    box_hessian(H, R, lo, hi, J);
    arb_mat_t Hm, Y, IYH;
    arb_mat_init(Hm, N, N); arb_mat_init(Y, N, N); arb_mat_init(IYH, N, N);
    arb_mat_get_mid(Hm, H);
    if (!arb_mat_approx_inv(Y, Hm, PREC)) { fprintf(stderr, "midpoint Hessian singular\n"); exit(1); }
    for (int i = 0; i < N; i++)                      /* Y: a fixed matrix of doubles */
        for (int j = 0; j < N; j++)
            arb_set_d(arb_mat_entry(Y, i, j), arf_get_d(arb_midref(arb_mat_entry(Y, i, j)), ARF_RND_NEAR));
    arb_mat_mul(IYH, Y, H, PREC);
    arb_mat_neg(IYH, IYH);
    for (int i = 0; i < N; i++) arb_add_ui(arb_mat_entry(IYH, i, i), arb_mat_entry(IYH, i, i), 1, PREC);
    arb_t t, dev, mm;
    arb_init(t); arb_init(dev); arb_init(mm);
    int inside = 1;
    for (int i = 0; i < N; i++) {
        arb_set_d(K + i, m[i]);
        for (int j = 0; j < N; j++) arb_submul(K + i, arb_mat_entry(Y, i, j), g + j, PREC);
        for (int j = 0; j < N; j++) {
            ball_interval(dev, lo[j], hi[j]);
            arb_set_d(mm, m[j]);
            arb_sub(dev, dev, mm, PREC);
            arb_addmul(K + i, arb_mat_entry(IYH, i, j), dev, PREC);
        }
        arb_set_d(t, lo[i]);
        if (!arb_gt(K + i, t)) inside = 0;
        arb_set_d(t, hi[i]);
        if (!arb_lt(K + i, t)) inside = 0;
    }
    arb_clear(t); arb_clear(dev); arb_clear(mm);
    arb_mat_clear(Hm); arb_mat_clear(Y); arb_mat_clear(IYH);
    for (int k = 0; k < N; k++) arb_clear(g + k);
    return inside;
}

static void fmt6(char *buf, double x) { sprintf(buf, "%.6f", x); }

/* floating-point start: Newton's method on the midpoints, from the optimum rounded to five decimals */
static void newton_start(double *m, const pl_rule *R, const arb_mat_t J)
{
    static const double S0[N] = {-0.89148, 0.95635, 2.00301, 1.44471, 1.18151};
    arb_struct g[N]; arb_mat_t Hp;
    for (int k = 0; k < N; k++) { arb_init(g + k); m[k] = S0[k]; }
    arb_mat_init(Hp, N, N);
    for (int it = 0; it < 8; it++) {
        double A[N][N + 1];
        evaluate_point(g, R, m, J);
        box_hessian(Hp, R, m, m, J);
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) A[i][j] = arf_get_d(arb_midref(arb_mat_entry(Hp, i, j)), ARF_RND_NEAR);
            A[i][N] = arf_get_d(arb_midref(g + i), ARF_RND_NEAR);
        }
        for (int i = 0; i < N; i++) {                    /* Gaussian elimination with partial pivoting */
            int piv = i;
            for (int k = i + 1; k < N; k++) if (fabs(A[k][i]) > fabs(A[piv][i])) piv = k;
            for (int j = 0; j <= N; j++) { double s = A[i][j]; A[i][j] = A[piv][j]; A[piv][j] = s; }
            for (int k = i + 1; k < N; k++) { double f = A[k][i] / A[i][i]; for (int j = i; j <= N; j++) A[k][j] -= f * A[i][j]; }
        }
        for (int i = N - 1; i >= 0; i--) {
            double s = A[i][N];
            for (int j = i + 1; j < N; j++) s -= A[i][j] * A[j][N];
            A[i][N] = s / A[i][i];
        }
        for (int i = 0; i < N; i++) m[i] -= A[i][N];
    }
    for (int k = 0; k < N; k++) arb_clear(g + k);
    arb_mat_clear(Hp);
}

int main(int argc, char **argv)
{
    double m[N], r = 1e-6, tol = 1e-14;
    int have_start = 0, n = 8;
    const char *out = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--start") && i + N < argc) { for (int k = 0; k < N; k++) m[k] = strtod(argv[++i], NULL); have_start = 1; }
        else if (!strcmp(argv[i], "--r") && i + 1 < argc) r = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tol") && i + 1 < argc) tol = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else { fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!out) {
        fprintf(stderr, "usage: planar_optimum [--start M1..M5] [--r R] [--n N] [--tol T] [--prec P] --out F\n");
        return 2;
    }
    double w0 = wall_seconds();
    FAM = pl_family_get("T3S1");
    pl_rule R;
    pl_rule_init(&R, n, tol, PREC);
    arb_mat_t J, H, H2;
    arb_mat_init(J, 2 * 16, N); arb_mat_init(H, N, N); arb_mat_init(H2, N, N);
    pl_jacobian(J, FAM, PREC);
    if (!have_start) newton_start(m, &R, J);
    arb_struct K[N], K2[N], piv[N];
    for (int k = 0; k < N; k++) { arb_init(K + k); arb_init(K2 + k); arb_init(piv + k); }
    double lo[N], hi[N], lo2[N], hi2[N];
    int ok = krawczyk(K, H, lo, hi, &R, m, r, J);
    fprintf(stderr, "Krawczyk %s\n", ok ? "True" : "False");
    if (!ok) { fprintf(stderr, "Krawczyk test failed\n"); return 1; }
    /* refinement on the hull of the image box */
    double mid[N], r2 = 0;
    for (int k = 0; k < N; k++) {
        mid[k] = arf_get_d(arb_midref(K + k), ARF_RND_NEAR);
        r2 = fmax(r2, fmax(arb_hi_d(K + k) - mid[k], mid[k] - arb_lo_d(K + k)));
    }
    r2 *= 2;
    int ok2 = krawczyk(K2, H2, lo2, hi2, &R, mid, r2, J);
    int narrower = ok2;
    for (int k = 0; k < N; k++)
        if (!((arb_hi_d(K2 + k) - arb_lo_d(K2 + k)) < (arb_hi_d(K + k) - arb_lo_d(K + k)))) narrower = 0;
    arb_struct *enc = narrower ? K2 : K;
    fprintf(stderr, "refined %s\n", ok2 ? "True" : "False");
    int pd = pl_cholesky(piv, H, PREC);
    fprintf(stderr, "Hessian PD on the box %s\n", pd ? "True" : "False");

    /* six-decimal parameters, theorem box (exact rationals) */
    char vs[N][32], c10[N][32], s1[32], s2[32];
    int rounds = 1, vin = 1, thm_ok = 1;
    fmpq_t q, a, b, rt, dist, u;
    fmpq_init(q); fmpq_init(a); fmpq_init(b); fmpq_init(rt); fmpq_init(dist); fmpq_init(u);
    fmpq_set_double(rt, r);
    fmpq_set_si(u, 99, 100);
    fmpq_mul(rt, rt, u);                             /* r_thm = (99/100) r */
    fmpq_zero(dist);
    for (int k = 0; k < N; k++) {
        fmt6(vs[k], m[k]);
        sprintf(c10[k], "%.10f", m[k]);
        fmt6(s1, arb_lo_d(enc + k)); fmt6(s2, arb_hi_d(enc + k));
        if (strcmp(s1, vs[k]) || strcmp(s2, vs[k])) rounds = 0;
        fmpq_set_dec(q, vs[k]);
        fmpq_set_double(a, lo[k]); fmpq_set_double(b, hi[k]);
        if (!(fmpq_cmp(a, q) < 0 && fmpq_cmp(q, b) < 0)) vin = 0;
        fmpq_set_dec(q, c10[k]);
        fmpq_sub(u, q, rt);                          /* c10 - r_thm */
        if (!(fmpq_cmp(a, u) <= 0)) thm_ok = 0;
        fmpq_set_double(a, arb_lo_d(enc + k));
        if (!(fmpq_cmp(u, a) <= 0)) thm_ok = 0;
        fmpq_add(u, q, rt);                          /* c10 + r_thm */
        if (!(fmpq_cmp(u, b) <= 0)) thm_ok = 0;
        fmpq_set_double(b, arb_hi_d(enc + k));
        if (!(fmpq_cmp(b, u) <= 0)) thm_ok = 0;
        fmpq_sub(u, a, q); fmpq_abs(u, u); if (fmpq_cmp(u, dist) > 0) fmpq_set(dist, u);
        fmpq_sub(u, b, q); fmpq_abs(u, u); if (fmpq_cmp(u, dist) > 0) fmpq_set(dist, u);
    }
    /* distortion at the six-decimal parameters (exact decimals) */
    arb_struct V[N], G[2 * PL_KMAX], P[N];
    arb_t Dv, gap, t, dlt;
    arb_init(Dv); arb_init(gap); arb_init(t); arb_init(dlt);
    for (int k = 0; k < N; k++) { arb_init(V + k); arb_init(P + k); fmpq_set_dec(q, vs[k]); arb_set_fmpq(V + k, q, PREC); }
    for (int k = 0; k < 2 * PL_KMAX; k++) arb_init(G + k);
    pl_box Bv;
    if (pl_box_init(&Bv, FAM, V, PREC) || pl_distortion_gradient(Dv, G, &Bv, &R)) {
        fprintf(stderr, "topology not certified at the six-decimal parameters\n");
        return 1;
    }
    arb_struct delta[N];
    for (int k = 0; k < N; k++) { arb_init(delta + k); arb_sub(delta + k, V + k, enc + k, PREC); }
    arb_zero(gap);
    if (vin) {
        for (int i = 0; i < N; i++) {
            arb_zero(t);
            for (int j = 0; j < N; j++) arb_addmul(t, arb_mat_entry(H, i, j), delta + j, PREC);
            arb_addmul(gap, delta + i, t, PREC);
        }
        arb_mul_2exp_si(gap, gap, -1);
    }
    double gap_hi = arb_hi_d(gap);
    arb_t Dc;                                        /* [D(v) - gap_hi, D(v)] */
    arb_init(Dc);
    ball_interval(t, 0.0, gap_hi);
    arb_sub(Dc, Dv, t, PREC);
    int fin = arb_is_finite(Dv) && arb_is_finite(Dc) && isfinite(gap_hi) && gap_hi >= 0;   /* the values that are written */
    int pass = ok && pd && thm_ok && vin && fin;
    double wall = wall_seconds() - w0;

    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "{\n\"experiment\": \"certified_planar_optimum\", \"family\": \"T3S1\",\n");
    fprintf(f, "\"parametrization\": \"(s1, s2, s3, x, y): triangles s_k u_j and the six-point orbit of (x, y)\",\n");
    fprintf(f, "\"start\": [");
    for (int k = 0; k < N; k++) fprintf(f, "%s%.17g", k ? ", " : "", m[k]);
    fprintf(f, "],\n\"krawczyk_box_radius\": %.17g, \"krawczyk\": %s, \"refined\": %s,\n", r, ok ? "true" : "false", ok2 ? "true" : "false");
    fprintf(f, "\"critical_point\": [");
    for (int k = 0; k < N; k++) { fprintf(f, "%s", k ? ", " : ""); json_interval(f, enc + k); }
    fprintf(f, "],\n\"hessian_box\": [");
    for (int i = 0; i < N; i++) {
        fprintf(f, "%s[", i ? ", " : "");
        for (int j = 0; j < N; j++) { fprintf(f, "%s", j ? ", " : ""); json_interval(f, arb_mat_entry(H, i, j)); }
        fprintf(f, "]");
    }
    fprintf(f, "],\n\"hessian_positive_definite\": %s,\n\"cholesky_pivots\": [", pd ? "true" : "false");
    for (int k = 0; k < N; k++) { fprintf(f, "%s", k ? ", " : ""); json_interval(f, piv + k); }
    fprintf(f, "],\n\"theorem_box\": {\"centre\": [");
    for (int k = 0; k < N; k++) fprintf(f, "%s\"%s\"", k ? ", " : "", c10[k]);
    fprintf(f, "], \"radius\": %.17g, \"inside_krawczyk_box_and_contains_enclosure\": %s, "
               "\"max_distance_centre_to_enclosure_end\": %.17g},\n",
            fmpq_get_d(rt), thm_ok ? "true" : "false", fmpq_get_d(dist));
    fprintf(f, "\"six_decimal_parameters\": [");
    for (int k = 0; k < N; k++) fprintf(f, "%s\"%s\"", k ? ", " : "", vs[k]);
    fprintf(f, "], \"enclosure_rounds_to_them\": %s,\n", rounds ? "true" : "false");
    fprintf(f, "\"six_decimal_point_in_krawczyk_box\": %s, \"values_finite\": %s, \"all_checks_pass\": %s,\n",
            vin ? "true" : "false", fin ? "true" : "false", pass ? "true" : "false");
    fprintf(f, "\"D_at_six_decimal_parameters\": "); json_interval(f, Dv);
    fprintf(f, ",\n\"gap_upper_bound\": %.17g,\n\"D_critical_point\": ", gap_hi);
    json_interval(f, Dc);
    fprintf(f, ",\n\"balls\": {\"D_at_six_decimal_parameters\": "); json_ball(f, Dv);
    fprintf(f, ", \"gap\": "); json_ball(f, gap);
    fprintf(f, "},\n\"edge_rule\": {\"n\": %d, \"tol\": %.17g},\n\"arb_precision_bits\": %ld,\n\"seconds\": %.3f,\n",
            n, tol, (long) PREC, wall);
    json_environment(f, argc, argv, PREC, 1, wall, cpu_seconds());
    fprintf(f, "\n}\n");
    fclose(f);
    fprintf(stderr, "D(v) = "); arb_fprintd(stderr, Dv, 18);
    fprintf(stderr, "\ngap <= %.3e; rounds %d vin %d thm_ok %d pd %d finite %d; %.1f s\n", gap_hi, rounds, vin, thm_ok, pd, fin, wall);
    return pass ? 0 : 1;
}
