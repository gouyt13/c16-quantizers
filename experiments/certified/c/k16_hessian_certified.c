/* Strict local minimality modulo rotations of two sixteen-point codes (Theorem thm:local, p = 8 and
 * p = 16), in Arb. The regular simplex of 16 points in
 * R^16 and the cross-polytope {+-s e_i} in R^8, each at its centroid radius s*, for X ~ N(0, I).
 *
 * Hessian (facet formula, distinct codewords). With cell masses m_i, facets F_ik, the standard normal
 * density phi_d of R^d and L_ik = |c_k - c_i|,
 *   H_ii = 2 m_i I - 2 sum_k L_ik^-1 S_ik(c_i, c_i),   H_ik = 2 L_ik^-1 S_ik(c_i, c_k)  (k adjacent to i),
 *   S_ik(a, b) = int_{F_ik} (x - a)(x - b)^T phi_d dsigma = M2 - M1 b^T - a M1^T + M0 a b^T.
 * All facets of a code are images of one facet under its symmetry group, and m_i = 1/16.
 *  * Simplex, c_i = s (e_i - 1/16) / sqrt(15/16), nearest codeword = argmax_i x_i. Facet
 *    {x_0 = x_1 = t >= x_k}: with P = Phi(t), the moments are integrals over t in R of
 *    sqrt(2) phi(t)^2 times (M0, a1, b1, a2, c2, d2, e2) =
 *    (P^14, t P^14, -phi P^13, t^2 P^14, -t phi P^13, (P - t phi) P^13, phi^2 P^12).
 *    s* = E max_i <X, u_i> = E max_i X_i / sqrt(15/16), with E max_i X_i = int 16 t phi Phi^15 dt.
 *  * Cross-polytope, codewords +-s e_i. Facet {x_0 = x_1 = t >= |x_k|}, t >= 0, F = erf(t / sqrt 2):
 *    sqrt(2) phi(t)^2 times (M0, a1, a2, d2) = (F^6, t F^6, t^2 F^6, (F - 2 t phi) F^5).
 *    s* = E max_i |X_i| = int_0^oo (1 - F^8) dt.
 * The integrals are taken with FLINT's rigorous integrator (acb_calc_integrate) on [-L, L] or [0, L];
 * every component is at most sqrt(2) phi(t)^2 (1 + t^2) in absolute value for |t| >= 2, so each tail is
 * added as a ball of radius (sqrt 2 / (2 pi)) e^(-L^2) (3 / L + L + 2 / L^3) per side. Radius tails:
 * E max: 2 * 16 phi(L); E max |X_i|: 16 phi(L) / L^2.
 *
 * Certificate. At s*, grad D = 0 and rotation invariance gives H R = 0 for the exact integer rotation
 * directions R; with a floating-point matrix Q (computed below) whose columns span a complement of
 * R, Cholesky factorizations in Arb check that (1) Q^T H Q is positive definite and (2) the Gram
 * matrix of [Q, R] is positive definite.
 *
 * Usage: k16_hessian_certified [--prec 128] --out F */
#include "arbcert.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/acb.h>
#include <flint/acb_hypgeom.h>
#include <flint/acb_calc.h>
#include <flint/acb_mat.h>
#include <flint/arb_mat.h>

static slong PREC = 128;
#define KC 16

/* ------------------------------------------------------------------ integrands */
static void phi_c(acb_t r, const acb_t z, slong prec)
{
    acb_t t;
    acb_init(t);
    acb_mul(r, z, z, prec);
    acb_mul_2exp_si(r, r, -1);
    acb_neg(r, r);
    acb_exp(r, r, prec);
    acb_const_pi(t, prec);
    acb_mul_2exp_si(t, t, 1);
    acb_sqrt(t, t, prec);
    acb_div(r, r, t, prec);
    acb_clear(t);
}

static void Phi_c(acb_t r, const acb_t z, slong prec)        /* erfc(-z / sqrt 2) / 2 */
{
    acb_t t;
    acb_init(t);
    acb_set_ui(t, 2); acb_sqrt(t, t, prec);
    acb_div(r, z, t, prec);
    acb_neg(r, r);
    acb_hypgeom_erfc(r, r, prec);
    acb_mul_2exp_si(r, r, -1);
    acb_clear(t);
}

static void erf_c(acb_t r, const acb_t z, slong prec)        /* erf(z / sqrt 2) */
{
    acb_t t;
    acb_init(t);
    acb_set_ui(t, 2); acb_sqrt(t, t, prec);
    acb_div(r, z, t, prec);
    acb_hypgeom_erf(r, r, prec);
    acb_clear(t);
}

typedef struct { int kind, which; } ipar;   /* kind 0: simplex moment, 1: cross moment, 2: simplex E max, 3: cross E max|X| */

/* entire integrands: no analyticity check is needed for order 1 */
static int integrand(acb_ptr out, const acb_t z, void *param, slong order, slong prec)
{
    (void) order;
    const ipar *p = param;
    acb_t ph, P, f, t;
    acb_init(ph); acb_init(P); acb_init(f); acb_init(t);
    phi_c(ph, z, prec);
    if (p->kind == 0) {
        Phi_c(P, z, prec);
        switch (p->which) {
        case 0: acb_pow_ui(f, P, 14, prec); break;                                       /* M0 */
        case 1: acb_pow_ui(f, P, 14, prec); acb_mul(f, f, z, prec); break;               /* a1 */
        case 2: acb_pow_ui(f, P, 13, prec); acb_mul(f, f, ph, prec); acb_neg(f, f); break; /* b1 */
        case 3: acb_pow_ui(f, P, 14, prec); acb_mul(f, f, z, prec); acb_mul(f, f, z, prec); break; /* a2 */
        case 4: acb_pow_ui(f, P, 13, prec); acb_mul(f, f, ph, prec); acb_mul(f, f, z, prec); acb_neg(f, f); break; /* c2 */
        case 5: acb_mul(t, z, ph, prec); acb_sub(t, P, t, prec); acb_pow_ui(f, P, 13, prec); acb_mul(f, f, t, prec); break; /* d2 */
        default: acb_pow_ui(f, P, 12, prec); acb_mul(f, f, ph, prec); acb_mul(f, f, ph, prec); break; /* e2 */
        }
    } else if (p->kind == 1) {
        erf_c(P, z, prec);
        switch (p->which) {
        case 0: acb_pow_ui(f, P, 6, prec); break;
        case 1: acb_pow_ui(f, P, 6, prec); acb_mul(f, f, z, prec); break;
        case 2: acb_pow_ui(f, P, 6, prec); acb_mul(f, f, z, prec); acb_mul(f, f, z, prec); break;
        default: acb_mul(t, z, ph, prec); acb_mul_2exp_si(t, t, 1); acb_sub(t, P, t, prec);
                 acb_pow_ui(f, P, 5, prec); acb_mul(f, f, t, prec); break;
        }
    }
    if (p->kind <= 1) {                             /* sqrt(2) phi^2 f */
        acb_mul(f, f, ph, prec);
        acb_mul(f, f, ph, prec);
        acb_set_ui(t, 2); acb_sqrt(t, t, prec);
        acb_mul(out, f, t, prec);
    } else if (p->kind == 2) {                      /* 16 t phi Phi^15 */
        Phi_c(P, z, prec);
        acb_pow_ui(f, P, KC - 1, prec);
        acb_mul(f, f, ph, prec);
        acb_mul(f, f, z, prec);
        acb_mul_ui(out, f, KC, prec);
    } else {                                        /* 1 - erf^8 */
        erf_c(P, z, prec);
        acb_pow_ui(f, P, 8, prec);
        acb_neg(f, f);
        acb_add_ui(out, f, 1, prec);
    }
    acb_clear(ph); acb_clear(P); acb_clear(f); acb_clear(t);
    return 0;
}

static void integral(arb_t res, int kind, int which, double a, double b)
{
    ipar p = {kind, which};
    acb_t r, A, B;
    mag_t tol;
    acb_init(r); acb_init(A); acb_init(B); mag_init(tol);
    acb_set_d(A, a); acb_set_d(B, b);
    mag_set_ui_2exp_si(tol, 1, -110);
    acb_calc_integrate(r, integrand, &p, A, B, 100, tol, NULL, PREC);
    arb_set(res, acb_realref(r));
    acb_clear(r); acb_clear(A); acb_clear(B); mag_clear(tol);
}

/* int_L^oo sqrt(2) phi^2 (1 + t^2) dt <= (sqrt2 / (2 pi)) e^(-L^2) (3/L + L + 2/L^3) */
static void facet_tail(arb_t r, double L)
{
    arb_t t, l;
    arb_init(t); arb_init(l);
    arb_set_d(l, L);
    arb_const_pi(t, PREC); arb_mul_2exp_si(t, t, 1);
    arb_sqrt_ui(r, 2, PREC); arb_div(r, r, t, PREC);
    arb_sqr(t, l, PREC); arb_neg(t, t); arb_exp(t, t, PREC); arb_mul(r, r, t, PREC);
    arb_ui_div(t, 3, l, PREC); arb_add(t, t, l, PREC);
    arb_t u;
    arb_init(u);
    arb_pow_ui(u, l, 3, PREC); arb_ui_div(u, 2, u, PREC); arb_add(t, t, u, PREC);
    arb_mul(r, r, t, PREC);
    arb_clear(t); arb_clear(l); arb_clear(u);
}

static void widen(arb_t x, const arb_t r)
{
    arb_add_error_arf(x, arb_midref(r));            /* r >= 0 is a point bound; add its upper bound */
    arb_add_error_mag(x, arb_radref(r));
}

/* ------------------------------------------------------------------ rotation directions and a complement */
/* Floating point; not part of the proof, which checks that the Gram matrix of [Q, R] is positive definite.
 * R: a maximal independent set of the columns (A c_i)_i, A = e_a e_b^T - e_b e_a^T, a < b, for the integer codeword
 * directions 16 e_i - 1 (simplex) and +-e_i (cross-polytope), taken greedily in the order of (a, b); its entries are
 * integers. Q: an orthonormal basis of a complement, by Gram-Schmidt on e_0, e_1, ... against the columns of R. */
static void rotations_and_complement(double **Rout, double **Qout, long *rank_out, int simplex)
{
    int d = simplex ? 16 : 8; long n = (long) KC * d, ncol = (long) d * (d - 1) / 2, rank = 0, nb = 0;
    double *dirs = calloc((size_t) KC * d, sizeof(double)), *R = malloc((size_t) n * ncol * sizeof(double)), *Bs = malloc((size_t) n * n * sizeof(double));
    double *v = malloc(n * sizeof(double)), *col = malloc(n * sizeof(double));
    for (int i = 0; i < KC; i++) for (int a = 0; a < d; a++)
        dirs[i * d + a] = simplex ? (a == i ? KC - 1 : -1) : (a == i / 2 ? (i % 2 ? -1 : 1) : 0);
    for (int a = 0; a < d; a++) for (int b = a + 1; b < d; b++) {
        double nn = 0, n0 = 0;
        for (long r = 0; r < n; r++) col[r] = 0;
        for (int i = 0; i < KC; i++) { col[i * d + a] = dirs[i * d + b]; col[i * d + b] = -dirs[i * d + a]; }
        for (long r = 0; r < n; r++) { v[r] = col[r]; n0 += v[r] * v[r]; }
        for (int pass = 0; pass < 2; pass++) for (long j = 0; j < nb; j++) { double s = 0; for (long r = 0; r < n; r++) s += v[r] * Bs[j * n + r]; for (long r = 0; r < n; r++) v[r] -= s * Bs[j * n + r]; }
        for (long r = 0; r < n; r++) nn += v[r] * v[r];
        if (n0 == 0 || nn < 1e-12 * n0) continue;        /* dependent on the columns kept so far */
        for (long r = 0; r < n; r++) { Bs[nb * n + r] = v[r] / sqrt(nn); R[r * ncol + rank] = col[r]; }
        nb++; rank++;
    }
    long m = n - rank, nq = 0; double *Q = malloc((size_t) n * m * sizeof(double));
    for (long e = 0; e < n && nq < m; e++) {
        double nn = 0;
        for (long r = 0; r < n; r++) v[r] = (r == e);
        for (int pass = 0; pass < 2; pass++) for (long j = 0; j < nb; j++) { double s = 0; for (long r = 0; r < n; r++) s += v[r] * Bs[j * n + r]; for (long r = 0; r < n; r++) v[r] -= s * Bs[j * n + r]; }
        for (long r = 0; r < n; r++) nn += v[r] * v[r];
        if (sqrt(nn) < 0.2) continue;
        for (long r = 0; r < n; r++) { Bs[nb * n + r] = v[r] / sqrt(nn); Q[r * m + nq] = v[r] / sqrt(nn); }
        nb++; nq++;
    }
    if (nq != m) { fprintf(stderr, "the floating-point complement has %ld columns, not %ld\n", nq, m); exit(1); }
    double *Rk = malloc((size_t) n * rank * sizeof(double));
    for (long r = 0; r < n; r++) for (long j = 0; j < rank; j++) Rk[r * rank + j] = R[r * ncol + j];
    free(dirs); free(R); free(Bs); free(v); free(col);
    *Rout = Rk; *Qout = Q; *rank_out = rank;
}

/* ------------------------------------------------------------------ certificate */
static int cholesky_min(double *pmin, const arb_mat_t A)
{
    slong n = arb_mat_nrows(A);
    arb_mat_t L;
    arb_mat_init(L, n, n);
    int ok = arb_mat_cho(L, A, PREC);
    arb_t p;
    arb_init(p);
    *pmin = INFINITY;
    for (slong j = 0; j < n && ok; j++) { arb_sqr(p, arb_mat_entry(L, j, j), PREC); *pmin = fmin(*pmin, arb_lo_d(p)); }
    arb_clear(p);
    arb_mat_clear(L);
    return ok;
}

static void min_eig(double *ev, const arb_mat_t M)
{
    slong n = arb_mat_nrows(M);
    acb_mat_t A;
    acb_ptr E = _acb_vec_init(n);
    acb_mat_init(A, n, n);
    for (slong i = 0; i < n; i++)
        for (slong j = 0; j < n; j++)
            acb_set_d(acb_mat_entry(A, i, j), 0.5 * (arf_get_d(arb_midref(arb_mat_entry(M, i, j)), ARF_RND_NEAR)
                                                     + arf_get_d(arb_midref(arb_mat_entry(M, j, i)), ARF_RND_NEAR)));
    acb_mat_approx_eig_qr(E, NULL, NULL, A, NULL, 0, 53);
    *ev = INFINITY;
    for (slong i = 0; i < n; i++) *ev = fmin(*ev, arf_get_d(arb_midref(acb_realref(E + i)), ARF_RND_NEAR));
    _acb_vec_clear(E, n);
    acb_mat_clear(A);
}

static int run_case(FILE *f, int simplex)
{
    double t0 = wall_seconds();
    const char *name = simplex ? "simplex16_R16" : "cross8_R8";
    int d = simplex ? 16 : 8, nmom = simplex ? 7 : 4;
    const char *mnames_s[7] = {"M0", "a1", "b1", "a2", "c2", "d2", "e2"}, *mnames_c[4] = {"M0", "a1", "a2", "d2"};
    arb_struct mom[7];
    arb_t tail, s, t, u, norm;
    arb_init(tail); arb_init(s); arb_init(t); arb_init(u); arb_init(norm);
    facet_tail(tail, 10);
    if (simplex) arb_mul_2exp_si(tail, tail, 1);
    for (int k = 0; k < nmom; k++) {
        arb_init(mom + k);
        integral(mom + k, simplex ? 0 : 1, k, simplex ? -10 : 0, 10);
        widen(mom + k, tail);
    }
    /* radius */
    double L = 14;
    arb_set_d(u, L); arb_sqr(u, u, PREC); arb_mul_2exp_si(u, u, -1); arb_neg(u, u); arb_exp(u, u, PREC);
    arb_const_pi(t, PREC); arb_mul_2exp_si(t, t, 1); arb_sqrt(t, t, PREC); arb_div(u, u, t, PREC);    /* phi(L) */
    if (simplex) {
        integral(s, 2, 0, -L, L);
        arb_mul_ui(u, u, 2 * KC, PREC);
        widen(s, u);
        arb_set_ui(norm, 15); arb_div_ui(norm, norm, 16, PREC); arb_sqrt(norm, norm, PREC);
        arb_div(s, s, norm, PREC);
    } else {
        integral(s, 3, 0, 0, L);
        arb_mul_ui(u, u, 16, PREC); arb_div_ui(u, u, (ulong) (L * L), PREC);
        widen(s, u);
    }
    /* codewords */
    int n = KC * d;
    arb_mat_t C, H;
    arb_mat_init(C, KC, d);
    arb_mat_init(H, n, n);
    int idx[KC][2];
    for (int i = 0; i < KC; i++) {
        if (simplex) {
            for (int a = 0; a < d; a++) {
                arb_set_si(t, a == i ? 1 : 0); arb_set_ui(u, 1); arb_div_ui(u, u, KC, PREC); arb_sub(t, t, u, PREC);
                arb_mul(t, t, s, PREC); arb_div(arb_mat_entry(C, i, a), t, norm, PREC);
            }
        } else {
            idx[i][0] = i / 2; idx[i][1] = (i % 2) ? -1 : 1;
            for (int a = 0; a < d; a++)
                if (a == idx[i][0]) arb_mul_si(arb_mat_entry(C, i, a), s, idx[i][1], PREC);
                else arb_zero(arb_mat_entry(C, i, a));
        }
    }
    /* H_ii = 2 m I, m = 1/16 */
    arb_set_ui(t, 2); arb_div_ui(t, t, KC, PREC);
    for (int r = 0; r < n; r++) arb_add(arb_mat_entry(H, r, r), arb_mat_entry(H, r, r), t, PREC);
    arb_struct *M1 = _arb_vec_init(d);
    arb_mat_t M2;
    arb_mat_init(M2, d, d);
    arb_t Lik, sii, sik, x;
    arb_init(Lik); arb_init(sii); arb_init(sik); arb_init(x);
    for (int i = 0; i < KC; i++)
        for (int k = 0; k < KC; k++) {
            if (i == k) continue;
            if (!simplex && idx[i][0] == idx[k][0]) continue;   /* +e_i and -e_i share only the origin */
            /* facet moments */
            const arb_struct *M0 = mom + 0;
            for (int a = 0; a < d; a++) {
                if (simplex) arb_set(M1 + a, (a == i || a == k) ? mom + 1 : mom + 2);
                else {
                    int sg = a == idx[i][0] ? idx[i][1] : (a == idx[k][0] ? idx[k][1] : 0);
                    arb_mul_si(M1 + a, mom + 1, sg, PREC);
                }
            }
            for (int a = 0; a < d; a++)
                for (int b = 0; b < d; b++) {
                    arb_struct *e = arb_mat_entry(M2, a, b);
                    if (simplex) {
                        int ra = (a == i || a == k), rb = (b == i || b == k);
                        if (ra && rb) arb_set(e, mom + 3);
                        else if (ra || rb) arb_set(e, mom + 4);
                        else if (a == b) arb_set(e, mom + 5);
                        else arb_set(e, mom + 6);
                    } else {
                        int sa = a == idx[i][0] ? idx[i][1] : (a == idx[k][0] ? idx[k][1] : 0);
                        int sb = b == idx[i][0] ? idx[i][1] : (b == idx[k][0] ? idx[k][1] : 0);
                        if (sa && sb) arb_mul_si(e, mom + 2, sa * sb, PREC);
                        else if (a == b) arb_set(e, mom + 3);
                        else arb_zero(e);
                    }
                }
            arb_zero(Lik);
            for (int a = 0; a < d; a++) {
                arb_sub(x, arb_mat_entry(C, k, a), arb_mat_entry(C, i, a), PREC);
                arb_addmul(Lik, x, x, PREC);
            }
            arb_sqrt(Lik, Lik, PREC);
            for (int a = 0; a < d; a++)
                for (int b = 0; b < d; b++) {
                    const arb_struct *cia = arb_mat_entry(C, i, a), *cib = arb_mat_entry(C, i, b), *ckb = arb_mat_entry(C, k, b);
                    arb_set(sii, arb_mat_entry(M2, a, b));
                    arb_submul(sii, M1 + a, cib, PREC); arb_submul(sii, cia, M1 + b, PREC);
                    arb_mul(x, M0, cia, PREC); arb_addmul(sii, x, cib, PREC);
                    arb_set(sik, arb_mat_entry(M2, a, b));
                    arb_submul(sik, M1 + a, ckb, PREC); arb_submul(sik, cia, M1 + b, PREC);
                    arb_addmul(sik, x, ckb, PREC);
                    arb_mul_2exp_si(sii, sii, 1); arb_div(sii, sii, Lik, PREC);
                    arb_mul_2exp_si(sik, sik, 1); arb_div(sik, sik, Lik, PREC);
                    arb_sub(arb_mat_entry(H, i * d + a, i * d + b), arb_mat_entry(H, i * d + a, i * d + b), sii, PREC);
                    arb_add(arb_mat_entry(H, i * d + a, k * d + b), arb_mat_entry(H, i * d + a, k * d + b), sik, PREC);
                }
        }
    /* Q and R */
    long rank; double *Rd, *Qd;
    rotations_and_complement(&Rd, &Qd, &rank, simplex);
    long m = n - rank;
    arb_mat_t Q, Qt, QtH, QHQ, B, Bt, G, HR;
    arb_mat_init(Q, n, m); arb_mat_init(Qt, m, n); arb_mat_init(QtH, m, n); arb_mat_init(QHQ, m, m);
    arb_mat_init(B, n, m + rank); arb_mat_init(Bt, m + rank, n); arb_mat_init(G, m + rank, m + rank);
    for (int r = 0; r < n; r++) {
        for (long c = 0; c < m; c++) { arb_set_d(arb_mat_entry(Q, r, c), Qd[r * m + c]); arb_set_d(arb_mat_entry(B, r, c), Qd[r * m + c]); }
        for (long c = 0; c < rank; c++) arb_set_d(arb_mat_entry(B, r, m + c), Rd[r * rank + c]);
    }
    arb_mat_transpose(Qt, Q);
    arb_mat_mul(QtH, Qt, H, PREC);
    arb_mat_mul(QHQ, QtH, Q, PREC);
    for (long i = 0; i < m; i++)                    /* (A + A^T) / 2 */
        for (long j = 0; j < i; j++) {
            arb_add(x, arb_mat_entry(QHQ, i, j), arb_mat_entry(QHQ, j, i), PREC);
            arb_mul_2exp_si(x, x, -1);
            arb_set(arb_mat_entry(QHQ, i, j), x);
            arb_set(arb_mat_entry(QHQ, j, i), x);
        }
    double piv_h, piv_g;
    int ok_h = cholesky_min(&piv_h, QHQ);
    arb_mat_transpose(Bt, B);
    arb_mat_mul(G, Bt, B, PREC);
    int ok_g = cholesky_min(&piv_g, G);
    /* floating-point diagnostics (not part of the proof) */
    double ev, radmax = 0, sym = 0, hr = 0;
    min_eig(&ev, QHQ);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            radmax = fmax(radmax, mag_get_d(arb_radref(arb_mat_entry(H, i, j))));
            sym = fmax(sym, fabs(arf_get_d(arb_midref(arb_mat_entry(H, i, j)), ARF_RND_NEAR) - arf_get_d(arb_midref(arb_mat_entry(H, j, i)), ARF_RND_NEAR)));
        }
    arb_mat_init(HR, n, rank);
    {
        arb_mat_t Rm;
        arb_mat_init(Rm, n, rank);
        for (int r = 0; r < n; r++) for (long c = 0; c < rank; c++) arb_set_d(arb_mat_entry(Rm, r, c), Rd[r * rank + c]);
        arb_mat_mul(HR, H, Rm, PREC);
        for (int r = 0; r < n; r++) for (long c = 0; c < rank; c++) hr = fmax(hr, fabs(arf_get_d(arb_midref(arb_mat_entry(HR, r, c)), ARF_RND_NEAR)));
        arb_mat_clear(Rm);
    }
    double secs = wall_seconds() - t0;
    fprintf(f, "\"%s\": {\"name\": \"%s\", \"dimension\": %d, \"codewords\": %d, \"radius\": ", name, name, d, KC);
    json_interval(f, s);
    fprintf(f, ", \"radius_ball\": "); json_ball(f, s);
    fprintf(f, ", \"facet_moments\": {");
    for (int k = 0; k < nmom; k++) { fprintf(f, "%s\"%s\": ", k ? ", " : "", simplex ? mnames_s[k] : mnames_c[k]); json_interval(f, mom + k); }
    fprintf(f, "}, \"rotation_rank\": %ld, \"complement_dimension\": %ld, \"positive_definite_on_complement\": %s, "
               "\"cholesky_pivots_lower_min\": %.17g, \"gram_positive_definite\": %s, \"gram_pivots_lower_min\": %.17g, "
               "\"hessian_entry_radius_max\": %.17g, \"float_min_eigenvalue_on_complement\": %.17g, "
               "\"float_min_eigenvalue_over_2m\": %.17g, \"float_HR_residual\": %.17g, \"float_symmetry_defect\": %.17g, "
               "\"seconds\": %.3f, \"ok\": %s}",
            rank, m, ok_h ? "true" : "false", piv_h, ok_g ? "true" : "false", piv_g, radmax, ev, ev * KC / 2, hr, sym, secs,
            (ok_h && ok_g) ? "true" : "false");
    fprintf(stderr, "%s: radius ", name); arb_fprintd(stderr, s, 17);
    fprintf(stderr, ", PD %d (min pivot %.6g), Gram PD %d, %.1f s\n", ok_h, piv_h, ok_g, secs);
    free(Rd); free(Qd);
    return ok_h && ok_g;
}

int main(int argc, char **argv)
{
    const char *out = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else { fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!out) { fprintf(stderr, "usage: k16_hessian_certified [--prec P] --out F\n"); return 2; }
    double w0 = wall_seconds();
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "{\n");
    int ok1 = run_case(f, 1);
    fprintf(f, ",\n");
    int ok2 = run_case(f, 0);
    double wall = wall_seconds() - w0;
    fprintf(f, ",\n\"statement\": \"If ok: at its centroid radius, the code (regular simplex of 16 points in R^16; cross-polytope "
               "of 16 points in R^8) has a Hessian of the Gaussian distortion that is positive semidefinite with kernel equal to the "
               "rotation directions, so it is a strict local minimizer modulo rotations. The simplex result in R^16 implies the one "
               "in R^15.\",\n\"arb_precision_bits\": %ld,\n\"all_checks_pass\": %s,\n\"seconds\": %.3f,\n", (long) PREC,
            (ok1 && ok2) ? "true" : "false", wall);
    json_environment(f, argc, argv, PREC, 1, wall, cpu_seconds());
    fprintf(f, "\n}\n");
    fclose(f);
    fprintf(stderr, "%s\n", (ok1 && ok2) ? "ALL OK" : "FAILED");
    return (ok1 && ok2) ? 0 : 1;
}
