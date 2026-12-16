/* C16-2D: strict local minimality in the unrestricted problem (all 32 coordinates), modulo
 * rotations, in Arb.
 *
 * Let p* be the certified critical point of the family T3S1 (the output of planar_optimum) and H
 * the Hessian of the distortion with respect to the 16 codewords. By Theorem centroid2, p* is a
 * Lloyd fixed point, so grad Delta(p*) = 0, and rotation invariance gives H t = 0 for the rotation
 * generator t = (-y_c, x_c)_c at p*. We enclose H on the enclosure box of p*. With a float matrix
 * Q whose columns are close to an orthonormal basis of the complement of t (QR factorization of
 * [t, e_1, ..., e_31], here by modified Gram-Schmidt), Cholesky factorizations in Arb check that
 *   (1) Q^T H Q is positive definite, and
 *   (2) the Gram matrix of [Q, t] is positive definite, so [Q, t] is nonsingular.
 * Then x^T H(p*) x > 0 for every x outside span(t).
 *
 * Usage: planar_full_hessian --opt certified_planar_optimum.json [--n 8] [--tol 1e-14] [--prec 128] --out F */
#include "certread.h"
#include "planar.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/acb.h>
#include <flint/acb_mat.h>

static slong PREC = 128;

/* the five pairs [lo, hi] of "critical_point" in the certificate of the critical point, which must have passed */
static int read_critical_point(double *lo, double *hi, int N, const char *path)
{
    double cp[10]; const char *ob = cr_root(cr_file(path));
    if (N != 5 || !ob || !cr_string_is(ob, "family", "T3S1") || !cr_true(ob, "all_checks_pass") || !cr_true(ob, "krawczyk") || !cr_true(ob, "refined")
        || !cr_true(ob, "hessian_positive_definite") || cr_matrix(ob, "critical_point", cp, 5, 2)) return 1;
    for (int k = 0; k < 5; k++) { lo[k] = cp[2 * k]; hi[k] = cp[2 * k + 1]; if (!(lo[k] <= hi[k])) return 1; }
    return 0;
}

/* symmetric hull of the lower and upper triangles, then Cholesky; min lower bound of the pivots */
static int cholesky_hull(double *piv_min, const arb_mat_t M)
{
    slong n = arb_mat_nrows(M);
    arb_mat_t A;
    arb_mat_init(A, n, n);
    for (slong i = 0; i < n; i++)
        for (slong j = 0; j < n; j++)
            arb_union(arb_mat_entry(A, i, j), arb_mat_entry(M, i, j), arb_mat_entry(M, j, i), PREC);
    arb_struct *piv = _arb_vec_init(n);
    int ok = pl_cholesky(piv, A, PREC);
    *piv_min = INFINITY;
    for (slong j = 0; j < n; j++) *piv_min = fmin(*piv_min, ok ? arb_lo_d(piv + j) : -INFINITY);
    _arb_vec_clear(piv, n);
    arb_mat_clear(A);
    return ok;
}

int main(int argc, char **argv)
{
    const char *opt = NULL, *out = NULL;
    int n = 8;
    double tol = 1e-14;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--opt") && i + 1 < argc) opt = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tol") && i + 1 < argc) tol = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else { fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!opt || !out) { fprintf(stderr, "usage: planar_full_hessian --opt F [--n N] [--tol T] [--prec P] --out F\n"); return 2; }
    double w0 = wall_seconds();
    pl_family fam = pl_family_get("T3S1");
    double lo[PL_NMAX], hi[PL_NMAX];
    if (read_critical_point(lo, hi, fam.n, opt)) { fprintf(stderr, "cannot read critical_point from %s\n", opt); return 1; }
    arb_struct P[PL_NMAX], p[PL_KMAX], mx[PL_KMAX], my[PL_KMAX];
    for (int k = 0; k < fam.n; k++) {
        arf_t a, b;
        arf_init(a); arf_init(b);
        arf_set_d(a, lo[k]); arf_set_d(b, hi[k]);
        arb_init(P + k);
        arb_set_interval_arf(P + k, a, b, PREC);
        arf_clear(a); arf_clear(b);
    }
    for (int k = 0; k < PL_KMAX; k++) { arb_init(p + k); arb_init(mx + k); arb_init(my + k); }
    pl_box B;
    if (pl_box_init(&B, fam, P, PREC)) { fprintf(stderr, "degenerate float topology\n"); return 1; }
    int m = 2 * B.K;
    arb_mat_t H;
    arb_mat_init(H, m, m);
    pl_rule R;
    pl_rule_init(&R, n, tol, PREC);
    if (pl_cell_stats(p, mx, my, H, 1, &B, &R)) { fprintf(stderr, "topology not certified on the box\n"); return 1; }

    /* rotation generator at the box centre, and Q by modified Gram-Schmidt (floating point) */
    double *Qf = calloc((size_t) m * m, sizeof(double)), t[2 * PL_KMAX];
    for (int i = 0; i < B.K; i++) {
        t[2 * i] = -arf_get_d(arb_midref(B.cy + i), ARF_RND_NEAR);
        t[2 * i + 1] = arf_get_d(arb_midref(B.cx + i), ARF_RND_NEAR);
    }
    for (int j = 0; j < m; j++) {                   /* columns: t, e_0, ..., e_{m-2} */
        double *q = Qf + (size_t) j * m;
        for (int r = 0; r < m; r++) q[r] = j == 0 ? t[r] : (r == j - 1);
        for (int pass = 0; pass < 2; pass++)
            for (int k = 0; k < j; k++) {
                double *qk = Qf + (size_t) k * m, d = 0;
                for (int r = 0; r < m; r++) d += qk[r] * q[r];
                for (int r = 0; r < m; r++) q[r] -= d * qk[r];
            }
        double nr = 0;
        for (int r = 0; r < m; r++) nr += q[r] * q[r];
        nr = sqrt(nr);
        for (int r = 0; r < m; r++) q[r] /= nr;
    }
    arb_mat_t Q, Qt, QtH, HQ, M, Bm, Bt, G;
    arb_mat_init(Q, m, m - 1); arb_mat_init(Qt, m - 1, m); arb_mat_init(QtH, m - 1, m);
    arb_mat_init(HQ, m, m - 1); arb_mat_init(M, m - 1, m - 1);
    arb_mat_init(Bm, m, m); arb_mat_init(Bt, m, m); arb_mat_init(G, m, m);
    for (int j = 1; j < m; j++)
        for (int r = 0; r < m; r++)
            arb_set_d(arb_mat_entry(Q, r, j - 1), Qf[(size_t) j * m + r]);
    arb_mat_transpose(Qt, Q);
    arb_mat_mul(QtH, Qt, H, PREC);                   /* encloses Q^T H */
    arb_mat_transpose(HQ, QtH);                      /* = H Q, since the true H is symmetric */
    arb_mat_mul(M, Qt, HQ, PREC);
    double piv_h, piv_g;
    int ok_h = cholesky_hull(&piv_h, M);
    /* Gram matrix of [Q, t(p*)]; t(p*) is enclosed by the rotation generators over the box */
    for (int r = 0; r < m; r++)
        for (int j = 0; j < m - 1; j++)
            arb_set(arb_mat_entry(Bm, r, j), arb_mat_entry(Q, r, j));
    for (int i = 0; i < B.K; i++) {
        arb_neg(arb_mat_entry(Bm, 2 * i, m - 1), B.cy + i);
        arb_set(arb_mat_entry(Bm, 2 * i + 1, m - 1), B.cx + i);
    }
    arb_mat_transpose(Bt, Bm);
    arb_mat_mul(G, Bt, Bm, PREC);
    int ok_g = cholesky_hull(&piv_g, G);
    /* diagnostics: entry radius and floating-point eigenvalues of the midpoint */
    double radmax = 0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++)
            radmax = fmax(radmax, mag_get_d(arb_radref(arb_mat_entry(H, i, j))));
    acb_mat_t A;
    acb_ptr E = _acb_vec_init(m);
    acb_mat_init(A, m, m);
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++) {
            double v = 0.5 * (arf_get_d(arb_midref(arb_mat_entry(H, i, j)), ARF_RND_NEAR)
                              + arf_get_d(arb_midref(arb_mat_entry(H, j, i)), ARF_RND_NEAR));
            acb_set_d(acb_mat_entry(A, i, j), v);
        }
    acb_mat_approx_eig_qr(E, NULL, NULL, A, NULL, 0, 53);
    double ev[2 * PL_KMAX];
    for (int i = 0; i < m; i++) ev[i] = arf_get_d(arb_midref(acb_realref(E + i)), ARF_RND_NEAR);
    for (int i = 1; i < m; i++)
        for (int j = i; j > 0 && ev[j - 1] > ev[j]; j--) { double s = ev[j]; ev[j] = ev[j - 1]; ev[j - 1] = s; }
    double wall = wall_seconds() - w0;

    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "{\n\"statement\": \"If positive_definite_on_complement and gram_positive_definite: the Hessian of the "
               "distortion of C16-2D in all 32 coordinates is positive semidefinite with kernel equal to the rotation "
               "direction, so C16-2D is a strict local minimizer modulo rotations.\",\n");
    fprintf(f, "\"positive_definite_on_complement\": %s, \"cholesky_pivots_lower_min\": %.17g,\n", ok_h ? "true" : "false", piv_h);
    fprintf(f, "\"gram_positive_definite\": %s, \"gram_pivots_lower_min\": %.17g,\n", ok_g ? "true" : "false", piv_g);
    fprintf(f, "\"hessian_entry_radius_max\": %.17g,\n\"float_eigenvalues_lowest\": [%.17g, %.17g, %.17g, %.17g],\n",
            radmax, ev[0], ev[1], ev[2], ev[3]);
    fprintf(f, "\"enclosure_box\": [");
    for (int k = 0; k < fam.n; k++) fprintf(f, "%s[%.17g, %.17g]", k ? ", " : "", lo[k], hi[k]);
    fprintf(f, "],\n\"edge_rule\": {\"n\": %d, \"tol\": %.17g},\n\"arb_precision_bits\": %ld,\n\"seconds\": %.3f,\n",
            n, tol, (long) PREC, wall);
    json_environment(f, argc, argv, PREC, 1, wall, cpu_seconds());
    fprintf(f, "\n}\n");
    fclose(f);
    fprintf(stderr, "PD on complement %d (min pivot %.4e), Gram PD %d (min pivot %.4e), entry radius %.2e, %.1f s\n",
            ok_h, piv_h, ok_g, piv_g, radmax, wall);
    return (ok_h && ok_g) ? 0 : 1;
}
