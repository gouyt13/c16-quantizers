/* The family T3S1 on the small box B1 = C0 +- 1/1280, C0 = (-2.003005, -0.956348, 0.891481, 1.745572, 0.660397) (paper,
 * Appendix sec:planar-class-cert, computation (b) and the proof of Theorem thm:global-planar), in Arb:
 *  1. B1 is cut into SUB^5 equal boxes (SUB = 8), which tile it by construction: box (i_1, ..., i_5) is
 *     prod_j [c_j - rho + 2 i_j rho / SUB, c_j - rho + 2 (i_j + 1) rho / SUB], rho = 1/1280. On each of them the
 *     enclosure of the Hessian of the distortion in the five parameters (planar.c, with the Voronoi topology certified
 *     on the box) is positive definite (Cholesky in Arb).
 *  2. The image of the critical point theta* of the planar family (certified_planar_optimum.json) under
 *     (s1, s2, s3, x, y) -> (-s3, -s2, -s1, (x + sqrt3 y) / 2, (sqrt3 x - y) / 2), which is a symmetry of the family
 *     (Lemma lem:planar-symred), lies in the interior of B1.
 *
 * Usage: planar_inner_hessian --optimum certified_planar_optimum.json [--threads 24] [--inner-div 64] --out F
 *        (--inner-div other than 64 is for tests, B1 = C0 +- 1/(20 DIV): all_checks_pass is then false) */
#include "planar.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <flint/fmpq.h>
#include "certread.h"

#define SUB 8
static slong PREC = 128;

int main(int argc, char **argv)
{
    const char *out = NULL, *opt = NULL; int threads = 24, div = 64;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--optimum") && i + 1 < argc) opt = argv[++i];
        else if (!strcmp(argv[i], "--inner-div") && i + 1 < argc) div = atoi(argv[++i]);
        else { fprintf(stderr, "usage: planar_inner_hessian --optimum F [--threads 24] --out F\n"); return 2; }
    }
    if (!out || !opt) { fprintf(stderr, "usage: planar_inner_hessian --optimum F [--threads 24] --out F\n"); return 2; }
    if (div < 2 || div > 4096) { fprintf(stderr, "bad --inner-div\n"); return 2; }
    double w0 = wall_seconds();
    static const char *C0[5] = {"-2.003005", "-0.956348", "0.891481", "1.745572", "0.660397"};
    fmpq c0[5]; fmpq_t rho, hw; fmpq_init(rho); fmpq_init(hw);
    for (int j = 0; j < 5; j++) { fmpq_init(c0 + j); fmpq_set_dec(c0 + j, C0[j]); }
    fmpq_set_si(rho, 1, 20 * (ulong) div); fmpq_div_fmpz(hw, rho, (fmpz[]){SUB});

    /* 2. the critical point */
    double lo[5], hi[5], cp[10]; int ok_crit = 1; const char *ob = cr_root(cr_file(opt));
    if (!ob || !cr_string_is(ob, "family", "T3S1") || !cr_true(ob, "all_checks_pass") || !cr_true(ob, "krawczyk") || !cr_true(ob, "refined") || !cr_true(ob, "hessian_positive_definite")
        || cr_matrix(ob, "critical_point", cp, 5, 2)) { fprintf(stderr, "%s is not a passed certificate of the critical point\n", opt); return 1; }
    for (int k = 0; k < 5; k++) { lo[k] = cp[2 * k]; hi[k] = cp[2 * k + 1]; if (!(lo[k] <= hi[k])) { fprintf(stderr, "bad enclosure\n"); return 1; } }
    arb_struct th[5], im[5]; arb_t s3, t, e;
    arb_init(s3); arb_init(t); arb_init(e); arb_sqrt_ui(s3, 3, PREC);
    for (int j = 0; j < 5; j++) { arb_init(th + j); arb_init(im + j); arb_set_d(th + j, lo[j]); arb_set_d(t, hi[j]); arb_union(th + j, th + j, t, PREC); }
    arb_neg(im, th + 2); arb_neg(im + 1, th + 1); arb_neg(im + 2, th);
    arb_mul(im + 3, s3, th + 4, PREC); arb_add(im + 3, im + 3, th + 3, PREC); arb_mul_2exp_si(im + 3, im + 3, -1);
    arb_mul(im + 4, s3, th + 3, PREC); arb_sub(im + 4, im + 4, th + 4, PREC); arb_mul_2exp_si(im + 4, im + 4, -1);
    double dist = 0;
    for (int j = 0; j < 5; j++) {                        /* |image_j - c_j| < rho */
        arb_set_fmpq(t, c0 + j, PREC); arb_sub(t, im + j, t, PREC); arb_abs(t, t); arb_set_fmpq(e, rho, PREC);
        ok_crit &= arb_lt(t, e); dist = fmax(dist, arb_hi_d(t));
    }

    /* 1. the Hessian on the sub-boxes */
    pl_family fam = pl_family_get("T3S1"); pl_rule R; pl_rule_init(&R, 8, 1e-10, PREC);
    arb_mat_t J; arb_mat_init(J, 32, 5); pl_jacobian(J, fam, PREC);
    long nsub = 1; for (int j = 0; j < 5; j++) nsub *= SUB;
    long bad = 0; double pmin = INFINITY;
    #pragma omp parallel num_threads(threads) reduction(+:bad) reduction(min:pmin)
    {
        arb_struct P[PL_NMAX], p[PL_KMAX], mx[PL_KMAX], my[PL_KMAX], piv[PL_NMAX]; arb_mat_t H, Hp; arb_t r; fmpq_t c;
        for (int i = 0; i < PL_NMAX; i++) { arb_init(P + i); arb_init(piv + i); }
        for (int i = 0; i < PL_KMAX; i++) { arb_init(p + i); arb_init(mx + i); arb_init(my + i); }
        arb_mat_init(H, 32, 32); arb_mat_init(Hp, 5, 5); arb_init(r); fmpq_init(c);
        arb_set_fmpq(r, hw, PREC);
        #pragma omp for schedule(dynamic, 16)
        for (long id = 0; id < nsub; id++) {
            long q = id;
            for (int j = 0; j < 5; j++, q /= SUB) {      /* centre c_j + (2 i_j + 1 - SUB) rho / SUB, half-width rho / SUB */
                fmpq_mul_si(c, hw, 2 * (q % SUB) + 1 - SUB); fmpq_add(c, c, c0 + j);
                arb_set_fmpq(P + j, c, PREC); arb_add_error(P + j, r);
            }
            pl_box B; int ok = 0;
            if (!pl_box_init(&B, fam, P, PREC)) {
                if (!pl_cell_stats(p, mx, my, H, 1, &B, &R)) { pl_param_hessian(Hp, J, H, PREC); ok = pl_cholesky(piv, Hp, PREC); }
                pl_box_clear(&B);
            }
            if (!ok) { bad++; continue; }
            for (int j = 0; j < 5; j++) { double x = arb_lo_d(piv + j); if (x < pmin) pmin = x; }
        }
        flint_cleanup();
    }
    int ok = ok_crit && !bad && div == 64;              /* the box of the proof is DIV = 64 */
    double wall = wall_seconds() - w0;
    FILE *fo = fopen(out, "w");
    if (!fo) { perror(out); return 1; }
    fprintf(fo, "{\n\"statement\": \"If all_checks_pass: on the box B1 = C0 +- 1/%d, C0 = (-2.003005, -0.956348, 0.891481, 1.745572, 0.660397), the sixteen "
                "points of T3S1 are distinct and the Hessian of the distortion in the five parameters is positive definite, and the image of the "
                "critical point of the planar family lies in the interior of B1.\",\n", 20 * div);
    fprintf(fo, "\"inner_div\": %d, \"sub_boxes\": %ld, \"sub_boxes_not_shown_positive_definite\": %ld, \"cholesky_pivots_lower_min\": %.17g,\n", div, nsub, bad, pmin);
    fprintf(fo, "\"critical_point_image_in_B1\": %s, \"critical_point_image_distance_upper\": %.17g,\n", ok_crit ? "true" : "false", dist);
    fprintf(fo, "\"edge_rule\": {\"n\": 8, \"tol\": 1e-10},\n\"optimum_file\": "); json_string(fo, opt);
    fprintf(fo, ",\n\"all_checks_pass\": %s,\n\"arb_precision_bits\": %ld,\n\"seconds\": %.3f,\n", ok ? "true" : "false", (long) PREC, wall);
    json_environment(fo, argc, argv, PREC, threads, wall, cpu_seconds());
    fprintf(fo, "\n}\n");
    fclose(fo);
    fprintf(stderr, "inner Hessian: %ld sub-boxes, not positive definite %ld, smallest pivot %.5f; critical point in B1 %d (distance <= %.3e), %.0f s: %s\n",
            nsub, bad, pmin, ok_crit, dist, wall, ok ? "all checks pass" : "NOT SHOWN");
    return ok ? 0 : 1;
}
