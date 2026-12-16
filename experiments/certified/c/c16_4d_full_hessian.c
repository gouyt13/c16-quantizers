/* C16-4D: strict local minimality in the unrestricted problem (all 64 coordinates), modulo rotations, in Arb.
 * The proof is in the paper, Appendix sec:full4-cert; its lemmas are named below.
 *
 * Input: the enclosure of the critical point (a*, gamma*) of the family, gamma = b / sqrt 2, from the output of
 * family_optimum ("local_refined", "minimizer"). Every quantity that depends on the parameters is a ball that
 * contains its value at the critical point.
 *
 * Hessian of the squared error (Lemma lem:hessian): with the masses w_i and, for the common face F_ik of two
 * cells, M0 = int phi_4, M1 = int x phi_4, M2 = int x x^T phi_4 over F_ik,
 *   H_ii = 2 w_i I - 2 sum_k S_ik(c_i, c_i) / L_ik,   H_ik = 2 S_ik(c_i, c_k) / L_ik,
 *   S_ik(a, b) = M2 - M1 b^T - a M1^T + M0 a b^T.
 * Steps:
 *  1. The 72 elements of the symmetry group, as matrices and as permutations of the codewords. A matrix maps the
 *     codebook onto itself (Theorem thm:sym); the permutation is certified by showing that the image of each
 *     codeword is at a positive distance from all codewords but one.
 *  2. For one pair {i, k} of each orbit of pairs: the hyperplane {<x, n> = h}, x = h n + E z, on which the density is
 *     (2 pi)^-2 exp(-h^2/2) exp(-|z|^2/2); the face is the polyhedron P = {<a_l, z> <= b_l} of R^3. P is enclosed
 *     between P- and P+ = {z in [-LC, LC]^3: <a'_l, z> <= b'_l -+ eta_l} with rational data (Lemma lem:squeeze): a', b'
 *     are doubles, eta_l >= |b_l - b'_l| + LC sum_j |a_lj - a'_lj|. Vertices and polygons of P+ and P- in exact
 *     rational arithmetic; a polytope has nonempty interior exactly when four of its vertices are affinely independent.
 *     Moments of a polytope with nonempty interior (Lemmas lem:poly-moments and lem:radial): with psi(r) =
 *     r^-3 int_0^r s^2 exp(-s^2/2) ds and, on a polygon in the plane {<z, nu> = d}, z = d nu + B y,
 *       mu0 = sum d K,  mu1 = -sum nu exp(-d^2/2) J0,  mu2 = mu0 I - sum exp(-d^2/2) (d J0 nu + B J1) nu^T,
 *     J0 and K are sums over the edges of kappa int F(sqrt(kappa^2 + s^2)) / (kappa^2 + s^2) ds, F = 1 - exp(-rho^2/2)
 *     for J0 and F = Psi(|d|) - Psi(sqrt(d^2 + rho^2)), Psi(u) = sqrt(pi/2) erf(u / sqrt 2) / u, for K; J1 is in closed
 *     form. The integrals are taken with FLINT's rigorous integrator; every result must be finite.
 *     The moments of P are those of P- with the error (mu0 + tr mu2)(P+) - (mu0 + tr mu2)(P-) plus the tail term
 *     4 pi (LC^3 + 4 LC + 4 / LC) exp(-LC^2 / 2); a polytope with empty interior has zero moments.
 *  3. The moments of the other pairs by symmetry (equation eq:facet-sym); the masses from m_i = -sum_k n_ik M0_ik and
 *     w_i = <m_i, c_i> / |c_i|^2 at the critical point, w_0 = 1 - sum w_i (Lemma lem:facet-mass); the Hessian.
 *  4. With the six rotation directions Xi (enclosed) and a floating-point matrix Q whose columns span a complement,
 *     Cholesky factorizations in Arb show that Q^T H Q and the Gram matrix of [Q, Xi] are positive definite.
 *     Proposition strictmin of the paper then gives the statement.
 *
 * Usage: c16_4d_full_hessian --optimum certified_family_optimum.json [--prec 128] --out F */
#include "arbcert.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/fmpq.h>
#include <flint/arb_mat.h>
#include <flint/acb.h>
#include <flint/acb_mat.h>
#include <flint/arb_calc.h>
#include <flint/acb_calc.h>
#include <flint/arb_hypgeom.h>
#include <flint/acb_hypgeom.h>
#include "certread.h"

#define K16 16
#define NPL 20                    /* 14 bisectors and 6 faces of the cube */
#define MAXV 256
#define LC 8                      /* half-width of the cube */
static slong PREC = 128;
static arb_t SQPI2;               /* sqrt(pi/2) */
static long N_INT = 0, N_NOCONV = 0, N_NONFINITE = 0;     /* integrals; without convergence; with a non-finite result */

/* ------------------------------------------------------------------ exact polytope */
typedef struct { fmpq a[3]; fmpq beta; } plane_t;
typedef struct { fmpq z[3]; unsigned mask; } vert_t;
typedef struct { int nv; vert_t v[MAXV]; } poly_t;

static void q_dot3(fmpq_t r, const fmpq *a, const fmpq *b)
{
    fmpq_t t; fmpq_init(t); fmpq_zero(r);
    for (int j = 0; j < 3; j++) { fmpq_mul(t, a + j, b + j); fmpq_add(r, r, t); }
    fmpq_clear(t);
}
static void q_cross(fmpq *r, const fmpq *a, const fmpq *b)
{
    fmpq_t t, u; fmpq_init(t); fmpq_init(u);
    for (int j = 0; j < 3; j++) {
        int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
        fmpq_mul(t, a + j1, b + j2); fmpq_mul(u, a + j2, b + j1); fmpq_sub(r + j, t, u);
    }
    fmpq_clear(t); fmpq_clear(u);
}
static void poly_build(poly_t *P, const plane_t *pl, int n)
{
    fmpq c1[3], c2[3], c3[3], z[3]; fmpq_t det, t;
    for (int j = 0; j < 3; j++) { fmpq_init(c1 + j); fmpq_init(c2 + j); fmpq_init(c3 + j); fmpq_init(z + j); }
    fmpq_init(det); fmpq_init(t);
    P->nv = 0;
    for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) for (int r = q + 1; r < n; r++) {
        q_cross(c1, pl[q].a, pl[r].a); q_dot3(det, pl[p].a, c1);
        if (fmpq_is_zero(det)) continue;
        q_cross(c2, pl[r].a, pl[p].a); q_cross(c3, pl[p].a, pl[q].a);
        for (int j = 0; j < 3; j++) {
            fmpq_mul(z + j, &pl[p].beta, c1 + j);
            fmpq_mul(t, &pl[q].beta, c2 + j); fmpq_add(z + j, z + j, t);
            fmpq_mul(t, &pl[r].beta, c3 + j); fmpq_add(z + j, z + j, t);
            fmpq_div(z + j, z + j, det);
        }
        unsigned mask = 0; int ok = 1;
        for (int m = 0; m < n && ok; m++) {
            q_dot3(t, pl[m].a, z);
            int c = fmpq_cmp(t, &pl[m].beta);
            if (c > 0) ok = 0; else if (c == 0) mask |= 1u << m;
        }
        if (!ok) continue;
        int dup = 0;
        for (int v = 0; v < P->nv && !dup; v++)
            dup = fmpq_equal(P->v[v].z, z) && fmpq_equal(P->v[v].z + 1, z + 1) && fmpq_equal(P->v[v].z + 2, z + 2);
        if (dup) continue;
        if (P->nv == MAXV) { fprintf(stderr, "too many vertices\n"); exit(1); }
        for (int j = 0; j < 3; j++) { fmpq_init(P->v[P->nv].z + j); fmpq_set(P->v[P->nv].z + j, z + j); }
        P->v[P->nv++].mask = mask;
    }
    for (int j = 0; j < 3; j++) { fmpq_clear(c1 + j); fmpq_clear(c2 + j); fmpq_clear(c3 + j); fmpq_clear(z + j); }
    fmpq_clear(det); fmpq_clear(t);
}
static void poly_clear(poly_t *P) { for (int v = 0; v < P->nv; v++) for (int j = 0; j < 3; j++) fmpq_clear(P->v[v].z + j); }

/* vertices of the face in plane m, counter-clockwise seen from outside; returns their number (0: no 2-face) */
static const poly_t *SP; static int SU, SV, SN; static fmpq SC[2];   /* SC: sum of the vertices */
static int half(const fmpq_t du, const fmpq_t dv) { int s = fmpq_sgn(dv); return (s > 0 || (s == 0 && fmpq_sgn(du) > 0)) ? 0 : 1; }
static int cmp_angle(const void *x, const void *y)
{
    int i = *(const int *)x, k = *(const int *)y, res;
    fmpq_t u1, v1, u2, v2, t, w;
    fmpq_init(u1); fmpq_init(v1); fmpq_init(u2); fmpq_init(v2); fmpq_init(t); fmpq_init(w);
    fmpq_mul_si(u1, SP->v[i].z + SU, SN); fmpq_sub(u1, u1, SC); fmpq_mul_si(v1, SP->v[i].z + SV, SN); fmpq_sub(v1, v1, SC + 1);
    fmpq_mul_si(u2, SP->v[k].z + SU, SN); fmpq_sub(u2, u2, SC); fmpq_mul_si(v2, SP->v[k].z + SV, SN); fmpq_sub(v2, v2, SC + 1);
    int h1 = half(u1, v1), h2 = half(u2, v2);
    if (h1 != h2) res = h1 - h2;
    else { fmpq_mul(t, u1, v2); fmpq_mul(w, v1, u2); fmpq_sub(t, t, w); res = -fmpq_sgn(t); }
    fmpq_clear(u1); fmpq_clear(v1); fmpq_clear(u2); fmpq_clear(v2); fmpq_clear(t); fmpq_clear(w);
    return res;
}
static int face_polygon(int *idx, const poly_t *P, const plane_t *pl, int m)
{
    int n = 0;
    for (int v = 0; v < P->nv; v++) if (P->v[v].mask >> m & 1) idx[n++] = v;
    if (n < 3) return 0;
    int ax = 0; double best = 0;
    for (int j = 0; j < 3; j++) { double x = fabs(fmpq_get_d(pl[m].a + j)); if (x > best) { best = x; ax = j; } }
    SP = P; SU = (ax + 1) % 3; SV = (ax + 2) % 3;
    fmpq_init(SC); fmpq_init(SC + 1); fmpq_zero(SC); fmpq_zero(SC + 1);
    for (int i = 0; i < n; i++) { fmpq_add(SC, SC, P->v[idx[i]].z + SU); fmpq_add(SC + 1, SC + 1, P->v[idx[i]].z + SV); }
    SN = n;
    qsort(idx, n, sizeof(int), cmp_angle);
    fmpq_t area, t, w; fmpq_init(area); fmpq_init(t); fmpq_init(w); fmpq_zero(area);
    for (int i = 0; i < n; i++) {
        const fmpq *p = P->v[idx[i]].z, *q = P->v[idx[(i + 1) % n]].z;
        fmpq_mul(t, p + SU, q + SV); fmpq_mul(w, p + SV, q + SU); fmpq_sub(t, t, w); fmpq_add(area, area, t);
    }
    int sa = fmpq_sgn(area);
    fmpq_clear(area); fmpq_clear(t); fmpq_clear(w); fmpq_clear(SC); fmpq_clear(SC + 1);
    if (sa <= 0) return 0;                             /* collinear vertices: no 2-face */
    if (fmpq_sgn(pl[m].a + ax) < 0) for (int i = 0; i < n / 2; i++) { int s = idx[i]; idx[i] = idx[n - 1 - i]; idx[n - 1 - i] = s; }
    return n;
}

/* ------------------------------------------------------------------ edge integrals */
typedef struct { arb_t kappa, d2, c; int mode; } epar;      /* mode 0: integrand of J0; 1: integrand of K */
static int edge_integrand(acb_ptr out, const acb_t s, void *param, slong order, slong prec)
{
    const epar *E = param;
    acb_t u, r, x, t;
    acb_init(u); acb_init(r); acb_init(x); acb_init(t);
    acb_mul(u, s, s, prec);
    { arb_t k2; arb_init(k2); arb_sqr(k2, E->kappa, prec); acb_add_arb(u, u, k2, prec); arb_clear(k2); }
    if (!arb_is_positive(acb_realref(u))) { acb_indeterminate(out); goto done; }
    if (E->mode == 0) {
        acb_mul_2exp_si(t, u, -1); acb_neg(t, t); acb_exp(t, t, prec); acb_sub_ui(t, t, 1, prec); acb_neg(t, t);
    } else {
        acb_add_arb(r, u, E->d2, prec);
        if (!arb_is_positive(acb_realref(r))) { acb_indeterminate(out); goto done; }
        acb_sqrt_analytic(r, r, order != 0, prec);
        { arb_t s2; arb_init(s2); arb_sqrt_ui(s2, 2, prec); acb_div_arb(x, r, s2, prec); arb_clear(s2); }
        acb_hypgeom_erf(t, x, prec);                     /* Psi(|d|) - Psi(r), Psi(u) = sqrt(pi/2) erf(u / sqrt 2) / u */
        acb_mul_arb(t, t, SQPI2, prec); acb_div(t, t, r, prec); acb_neg(t, t); acb_add_arb(t, t, E->c, prec);
    }
    acb_div(t, t, u, prec); acb_mul_arb(out, t, E->kappa, prec);
done:
    acb_clear(u); acb_clear(r); acb_clear(x); acb_clear(t);
    return 0;
}
static void integrate(arb_t res, epar *E, const arb_t a, const arb_t b)
{
    acb_t A, B, r; mag_t tol;
    acb_init(A); acb_init(B); acb_init(r); mag_init(tol);
    acb_set_arb(A, a); acb_set_arb(B, b); mag_set_ui_2exp_si(tol, 1, -80);
    int st = acb_calc_integrate(r, edge_integrand, E, A, B, 70, tol, NULL, PREC);
    N_INT++; if (st != ARB_CALC_SUCCESS) N_NOCONV++; if (!acb_is_finite(r)) N_NONFINITE++;
    arb_set(res, acb_realref(r));
    acb_clear(A); acb_clear(B); acb_clear(r); mag_clear(tol);
}

/* moments mu0, mu1[3], mu2[3][3] of exp(-|z|^2/2) over the polytope with the planes pl[0..n-1]; returns the
 * number of its polygons, or 0 if the polytope has empty interior (then the moments are zero) */
static int poly_moments(arb_t mu0, arb_struct *mu1, arb_struct (*mu2)[3], const plane_t *pl, int n)
{
    poly_t *P = malloc(sizeof(poly_t));
    poly_build(P, pl, n);
    {                                                    /* nonzero normals; nonempty interior: four affinely independent vertices (exact) */
        for (int m = 0; m < n; m++) if (fmpq_is_zero(pl[m].a) && fmpq_is_zero(pl[m].a + 1) && fmpq_is_zero(pl[m].a + 2)) { fprintf(stderr, "zero normal\n"); exit(1); }
        fmpq d1[3], d2[3], d3[3], cr[3]; fmpq_t det; int full = 0, i1 = -1, i2 = -1;
        for (int j = 0; j < 3; j++) { fmpq_init(d1 + j); fmpq_init(d2 + j); fmpq_init(d3 + j); fmpq_init(cr + j); }
        fmpq_init(det);
        for (int v = 1; v < P->nv && i1 < 0; v++) {
            for (int j = 0; j < 3; j++) fmpq_sub(d1 + j, P->v[v].z + j, P->v[0].z + j);
            if (!fmpq_is_zero(d1) || !fmpq_is_zero(d1 + 1) || !fmpq_is_zero(d1 + 2)) i1 = v;
        }
        for (int v = 1; i1 >= 0 && v < P->nv && i2 < 0; v++) {
            for (int j = 0; j < 3; j++) fmpq_sub(d2 + j, P->v[v].z + j, P->v[0].z + j);
            q_cross(cr, d1, d2);
            if (!fmpq_is_zero(cr) || !fmpq_is_zero(cr + 1) || !fmpq_is_zero(cr + 2)) i2 = v;
        }
        for (int v = 1; i2 >= 0 && v < P->nv && !full; v++) {
            for (int j = 0; j < 3; j++) fmpq_sub(d3 + j, P->v[v].z + j, P->v[0].z + j);
            q_dot3(det, cr, d3);
            if (!fmpq_is_zero(det)) full = 1;
        }
        for (int j = 0; j < 3; j++) { fmpq_clear(d1 + j); fmpq_clear(d2 + j); fmpq_clear(d3 + j); fmpq_clear(cr + j); }
        fmpq_clear(det);
        if (!full) {                                     /* a null set: all moments are zero */
            arb_zero(mu0);
            for (int i = 0; i < 3; i++) { arb_zero(mu1 + i); for (int j = 0; j < 3; j++) arb_zero(mu2[i] + j); }
            poly_clear(P); free(P);
            return 0;
        }
    }
    int nfaces = 0;
    arb_zero(mu0);
    for (int i = 0; i < 3; i++) { arb_zero(mu1 + i); for (int j = 0; j < 3; j++) arb_zero(mu2[i] + j); }
    arb_t nrm, d, ed, J0, K, t, w, len, sv, sw; arb_struct nu[3], B1[3], B2[3], J1[2], y[2 * 64], tt[2];
    arb_init(nrm); arb_init(d); arb_init(ed); arb_init(J0); arb_init(K); arb_init(t); arb_init(w); arb_init(len); arb_init(sv); arb_init(sw);
    for (int j = 0; j < 3; j++) { arb_init(nu + j); arb_init(B1 + j); arb_init(B2 + j); }
    for (int j = 0; j < 2; j++) { arb_init(J1 + j); arb_init(tt + j); }
    for (int j = 0; j < 128; j++) arb_init(y + j);
    epar E; arb_init(E.kappa); arb_init(E.d2); arb_init(E.c);
    for (int m = 0; m < n; m++) {
        int idx[MAXV], nv = face_polygon(idx, P, pl, m);
        if (nv == 0) continue;
        for (int m2 = 0; m2 < m; m2++) {                 /* no earlier polygon in the same plane */
            int idx2[MAXV]; if (!face_polygon(idx2, P, pl, m2)) continue;
            fmpq cr[3]; fmpq_t u1, u2; int same = 1; fmpq_init(u1); fmpq_init(u2);
            for (int j = 0; j < 3; j++) fmpq_init(cr + j);
            q_cross(cr, pl[m].a, pl[m2].a);
            for (int j = 0; j < 3; j++) { if (!fmpq_is_zero(cr + j)) same = 0; fmpq_mul(u1, &pl[m].beta, pl[m2].a + j); fmpq_mul(u2, &pl[m2].beta, pl[m].a + j); if (!fmpq_equal(u1, u2)) same = 0; }
            for (int j = 0; j < 3; j++) fmpq_clear(cr + j);
            fmpq_clear(u1); fmpq_clear(u2);
            if (same) { fprintf(stderr, "two polygons in one plane\n"); exit(1); }
        }
        if (nv > 64) { fprintf(stderr, "face too large\n"); exit(1); }
        nfaces++;
        arb_zero(nrm);
        for (int j = 0; j < 3; j++) { arb_set_fmpq(nu + j, pl[m].a + j, PREC); arb_addmul(nrm, nu + j, nu + j, PREC); }
        arb_sqrt(nrm, nrm, PREC);
        for (int j = 0; j < 3; j++) arb_div(nu + j, nu + j, nrm, PREC);
        arb_set_fmpq(d, &pl[m].beta, PREC); arb_div(d, d, nrm, PREC);
        int k = 0; double best = 2;
        for (int j = 0; j < 3; j++) { double x = fabs(arf_get_d(arb_midref(nu + j), ARF_RND_NEAR)); if (x < best) { best = x; k = j; } }
        int k1 = (k + 1) % 3, k2 = (k + 2) % 3;         /* B1 = nu x e_k, normalized; B2 = nu x B1 */
        arb_zero(B1 + k); arb_set(B1 + k1, nu + k2); arb_neg(B1 + k2, nu + k1);
        arb_sqr(t, B1 + k1, PREC); arb_addmul(t, B1 + k2, B1 + k2, PREC); arb_sqrt(t, t, PREC);
        for (int j = 0; j < 3; j++) arb_div(B1 + j, B1 + j, t, PREC);
        for (int j = 0; j < 3; j++) {
            int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
            arb_mul(B2 + j, nu + j1, B1 + j2, PREC); arb_submul(B2 + j, nu + j2, B1 + j1, PREC);
        }
        for (int i = 0; i < nv; i++) {
            arb_zero(y + 2 * i); arb_zero(y + 2 * i + 1);
            for (int j = 0; j < 3; j++) {
                arb_set_fmpq(t, P->v[idx[i]].z + j, PREC);
                arb_addmul(y + 2 * i, t, B1 + j, PREC); arb_addmul(y + 2 * i + 1, t, B2 + j, PREC);
            }
        }
        arb_zero(J0); arb_zero(K); arb_zero(J1); arb_zero(J1 + 1);
        arb_sqr(E.d2, d, PREC);
        int withK = !fmpq_is_zero(&pl[m].beta);
        if (withK) {                                    /* c = sqrt(pi/2) erf or erfc (|d| / sqrt 2) / |d| */
            arb_abs(t, d);
            arb_sqrt_ui(w, 2, PREC); arb_div(w, t, w, PREC);
            arb_hypgeom_erf(w, w, PREC);
            arb_mul(w, w, SQPI2, PREC); arb_div(E.c, w, t, PREC);
        }
        for (int i = 0; i < nv; i++) {
            arb_struct *p = y + 2 * i, *q = y + 2 * ((i + 1) % nv);
            arb_sub(tt, q, p, PREC); arb_sub(tt + 1, q + 1, p + 1, PREC);
            arb_sqr(len, tt, PREC); arb_addmul(len, tt + 1, tt + 1, PREC); arb_sqrt(len, len, PREC);
            arb_div(tt, tt, len, PREC); arb_div(tt + 1, tt + 1, len, PREC);
            arb_mul(sv, p, tt, PREC); arb_addmul(sv, p + 1, tt + 1, PREC);
            arb_mul(sw, q, tt, PREC); arb_addmul(sw, q + 1, tt + 1, PREC);
            arb_mul(E.kappa, p, tt + 1, PREC); arb_submul(E.kappa, p + 1, tt, PREC);
            E.mode = 0; integrate(t, &E, sv, sw); arb_add(J0, J0, t, PREC);
            if (withK) { E.mode = 1; integrate(t, &E, sv, sw); arb_add(K, K, t, PREC); }
            /* J1 -= n_e exp(-kappa^2/2) sqrt(pi/2) (erf(sw/sqrt2) - erf(sv/sqrt2)), n_e = (t2, -t1) */
            arb_sqrt_ui(w, 2, PREC);
            arb_div(t, sw, w, PREC); arb_hypgeom_erf(t, t, PREC);
            arb_div(len, sv, w, PREC); arb_hypgeom_erf(len, len, PREC); arb_sub(t, t, len, PREC);
            arb_mul(t, t, SQPI2, PREC);
            arb_sqr(w, E.kappa, PREC); arb_mul_2exp_si(w, w, -1); arb_neg(w, w); arb_exp(w, w, PREC); arb_mul(t, t, w, PREC);
            arb_submul(J1, t, tt + 1, PREC); arb_addmul(J1 + 1, t, tt, PREC);
        }
        arb_sqr(ed, d, PREC); arb_mul_2exp_si(ed, ed, -1); arb_neg(ed, ed); arb_exp(ed, ed, PREC);
        if (withK) arb_addmul(mu0, d, K, PREC);
        for (int i = 0; i < 3; i++) {
            arb_mul(t, nu + i, J0, PREC); arb_mul(t, t, ed, PREC); arb_sub(mu1 + i, mu1 + i, t, PREC);
            /* vector q_i = exp(-d^2/2) (d J0 nu_i + (B J1)_i) */
            arb_mul(t, d, J0, PREC); arb_mul(t, t, nu + i, PREC);
            arb_addmul(t, B1 + i, J1, PREC); arb_addmul(t, B2 + i, J1 + 1, PREC); arb_mul(t, t, ed, PREC);
            for (int j = 0; j < 3; j++) arb_submul(mu2[i] + j, t, nu + j, PREC);
        }
    }
    for (int i = 0; i < 3; i++) arb_add(mu2[i] + i, mu2[i] + i, mu0, PREC);
    for (int i = 0; i < 3; i++) for (int j = i + 1; j < 3; j++) {           /* symmetric part */
        arb_add(t, mu2[i] + j, mu2[j] + i, PREC); arb_mul_2exp_si(t, t, -1); arb_set(mu2[i] + j, t); arb_set(mu2[j] + i, t);
    }
    arb_clear(nrm); arb_clear(d); arb_clear(ed); arb_clear(J0); arb_clear(K); arb_clear(t); arb_clear(w); arb_clear(len); arb_clear(sv); arb_clear(sw);
    for (int j = 0; j < 3; j++) { arb_clear(nu + j); arb_clear(B1 + j); arb_clear(B2 + j); }
    for (int j = 0; j < 2; j++) { arb_clear(J1 + j); arb_clear(tt + j); }
    for (int j = 0; j < 128; j++) arb_clear(y + j);
    arb_clear(E.kappa); arb_clear(E.d2); arb_clear(E.c);
    poly_clear(P); free(P);
    return nfaces;
}

/* ------------------------------------------------------------------ codebook, group, facets */
static arb_struct C[K16][4];
static double Cd[K16][4];
static arb_struct GM[72][16]; static int GP[72][K16], NG = 0;

/* codewords in the order of c16.codebooks.c16: 0; (a u_j, 0); (0, a u_j); (-g u_j, -g u_k), index 7 + 3 j + k */
static void setup(const arb_t a, const arb_t g)
{
    arb_t s3, t, d2; arb_struct u[3][2];
    arb_init(s3); arb_init(t); arb_init(d2);
    arb_sqrt_ui(s3, 3, PREC); arb_mul_2exp_si(s3, s3, -1);
    for (int j = 0; j < 3; j++) { arb_init(u[j]); arb_init(u[j] + 1); }
    arb_one(u[0]); arb_zero(u[0] + 1);
    arb_set_d(u[1], -0.5); arb_set(u[1] + 1, s3);
    arb_set_d(u[2], -0.5); arb_neg(u[2] + 1, s3);
    for (int i = 0; i < K16; i++) for (int j = 0; j < 4; j++) { arb_init(C[i] + j); arb_zero(C[i] + j); }
    for (int j = 0; j < 3; j++) {
        for (int l = 0; l < 2; l++) { arb_mul(C[1 + j] + l, a, u[j] + l, PREC); arb_mul(C[4 + j] + 2 + l, a, u[j] + l, PREC); }
        for (int k = 0; k < 3; k++) for (int l = 0; l < 2; l++) {
            arb_mul(C[7 + 3 * j + k] + l, g, u[j] + l, PREC); arb_neg(C[7 + 3 * j + k] + l, C[7 + 3 * j + k] + l);
            arb_mul(C[7 + 3 * j + k] + 2 + l, g, u[k] + l, PREC); arb_neg(C[7 + 3 * j + k] + 2 + l, C[7 + 3 * j + k] + 2 + l);
        }
    }
    for (int i = 0; i < K16; i++) for (int j = 0; j < 4; j++) Cd[i][j] = arf_get_d(arb_midref(C[i] + j), ARF_RND_NEAR);
    /* D3: rotations by 2 pi k / 3 and their products with the reflection diag(1, -1) */
    arb_struct d3[6][4];
    for (int e = 0; e < 6; e++) {
        int k = e / 2, f = e % 2;
        for (int j = 0; j < 4; j++) arb_init(d3[e] + j);
        arb_set(d3[e], u[k]); arb_set(d3[e] + 2, u[k] + 1);          /* first column (cos, sin) */
        arb_neg(d3[e] + 1, u[k] + 1); arb_set(d3[e] + 3, u[k]);      /* second column (-sin, cos) */
        if (f) { arb_neg(d3[e] + 1, d3[e] + 1); arb_neg(d3[e] + 3, d3[e] + 3); }
    }
    /* G = {diag(A, B), S diag(A, B): A, B in D3}, S the exchange of the two planes */
    for (int e1 = 0; e1 < 6; e1++) for (int e2 = 0; e2 < 6; e2++) for (int sw = 0; sw < 2; sw++) {
        arb_struct *M = GM[NG];
        for (int j = 0; j < 16; j++) { arb_init(M + j); arb_zero(M + j); }
        for (int r = 0; r < 2; r++) for (int c = 0; c < 2; c++) {
            if (!sw) { arb_set(M + 4 * r + c, d3[e1] + 2 * r + c); arb_set(M + 4 * (2 + r) + 2 + c, d3[e2] + 2 * r + c); }
            else { arb_set(M + 4 * (2 + r) + c, d3[e1] + 2 * r + c); arb_set(M + 4 * r + 2 + c, d3[e2] + 2 * r + c); }
        }
        for (int i = 0; i < K16; i++) {
            /* the image of c_i is a codeword; it is c_best if it is at a positive distance from every other one */
            arb_struct y[4]; int best = -1; double bd = INFINITY;
            for (int r = 0; r < 4; r++) { arb_init(y + r); arb_zero(y + r); for (int c = 0; c < 4; c++) arb_addmul(y + r, M + 4 * r + c, C[i] + c, PREC); }
            for (int k = 0; k < K16; k++) {
                double dd = 0;
                for (int r = 0; r < 4; r++) { double x = arf_get_d(arb_midref(y + r), ARF_RND_NEAR) - Cd[k][r]; dd += x * x; }
                if (dd < bd) { bd = dd; best = k; }
            }
            for (int k = 0; k < K16; k++) {
                if (k == best) continue;
                arb_zero(d2);
                for (int r = 0; r < 4; r++) { arb_sub(t, y + r, C[k] + r, PREC); arb_addmul(d2, t, t, PREC); }
                if (!arb_is_positive(d2)) { fprintf(stderr, "permutation of a group element not certified\n"); exit(1); }
            }
            GP[NG][i] = best;
            for (int r = 0; r < 4; r++) arb_clear(y + r);
        }
        NG++;
    }
    for (int e = 0; e < 6; e++) for (int j = 0; j < 4; j++) arb_clear(d3[e] + j);
    for (int j = 0; j < 3; j++) { arb_clear(u[j]); arb_clear(u[j] + 1); }
    arb_clear(s3); arb_clear(t); arb_clear(d2);
}

/* enclosures of the moments M0, M1[4], M2[4][4] of the Gaussian density over the common face of the cells i and k.
 * Returns the number of polygons of the outer polytope P+ (0: P+ has empty interior, the moments are zero up to the
 * tail term); *fa_out is that number for the inner polytope P-, *eta_out the largest eta of the constraints. */
static int facet_moments(arb_t M0, arb_struct *M1, arb_struct (*M2)[4], int i, int k, int *fa_out, double *eta_out)
{
    arb_struct n[4], Ef[3][4], dc[4]; arb_t L, h, t, w, b;
    for (int j = 0; j < 4; j++) { arb_init(n + j); arb_init(dc + j); for (int r = 0; r < 3; r++) arb_init(Ef[r] + j); }
    arb_init(L); arb_init(h); arb_init(t); arb_init(w); arb_init(b);
    arb_zero(L); arb_zero(h);
    for (int j = 0; j < 4; j++) {
        arb_sub(n + j, C[k] + j, C[i] + j, PREC); arb_addmul(L, n + j, n + j, PREC);
        arb_addmul(h, C[k] + j, C[k] + j, PREC); arb_submul(h, C[i] + j, C[i] + j, PREC);
    }
    arb_sqrt(L, L, PREC);
    for (int j = 0; j < 4; j++) arb_div(n + j, n + j, L, PREC);
    arb_div(h, h, L, PREC); arb_mul_2exp_si(h, h, -1);
    {                                                    /* frame: columns of the Householder reflection e_k0 -> n */
        int k0 = 0; double best = 2;
        for (int j = 0; j < 4; j++) { double x = arf_get_d(arb_midref(n + j), ARF_RND_NEAR); if (x < best) { best = x; k0 = j; } }
        arb_struct wv[4]; arb_t ww;
        arb_init(ww); arb_zero(ww);
        for (int j = 0; j < 4; j++) { arb_init(wv + j); arb_set(wv + j, n + j); if (j == k0) arb_sub_ui(wv + j, wv + j, 1, PREC); arb_addmul(ww, wv + j, wv + j, PREC); }
        for (int r = 0, e = 0; e < 4; e++) {
            if (e == k0) continue;
            for (int j = 0; j < 4; j++) {
                arb_mul(t, wv + e, wv + j, PREC); arb_div(t, t, ww, PREC); arb_mul_2exp_si(t, t, 1);
                arb_neg(Ef[r] + j, t); if (j == e) arb_add_ui(Ef[r] + j, Ef[r] + j, 1, PREC);
            }
            r++;
        }
        for (int j = 0; j < 4; j++) arb_clear(wv + j);
        arb_clear(ww);
    }
    plane_t lo[NPL], hi[NPL]; int np = 0; double etamax = 0;
    arf_t af; arf_init(af); fmpq_t q; fmpq_init(q);
    for (int m = 0; m < K16; m++) {
        if (m == i || m == k) continue;
        arb_zero(b); arb_zero(w);
        for (int j = 0; j < 4; j++) {
            arb_sub(dc + j, C[m] + j, C[i] + j, PREC);
            arb_addmul(b, C[m] + j, C[m] + j, PREC); arb_submul(b, C[i] + j, C[i] + j, PREC);
            arb_addmul(w, n + j, dc + j, PREC);
        }
        arb_mul_2exp_si(b, b, -1); arb_submul(b, h, w, PREC);
        arb_zero(w);                                    /* w = |b - b'| + LC sum |A_j - A'_j| */
        for (int r = 0; r < 3; r++) {
            arb_zero(t); for (int j = 0; j < 4; j++) arb_addmul(t, Ef[r] + j, dc + j, PREC);
            double ad = arf_get_d(arb_midref(t), ARF_RND_NEAR);
            arf_set_d(af, ad); arf_get_fmpq(q, af);
            fmpq_init(lo[np].a + r); fmpq_init(hi[np].a + r); fmpq_set(lo[np].a + r, q); fmpq_set(hi[np].a + r, q);
            arb_sub_arf(t, t, af, PREC); arb_abs(t, t); arb_addmul_ui(w, t, LC, PREC);
        }
        double bd = arf_get_d(arb_midref(b), ARF_RND_NEAR);
        arf_set_d(af, bd); arb_sub_arf(t, b, af, PREC); arb_abs(t, t); arb_add(w, w, t, PREC);
        arb_get_abs_ubound_arf(af, w, PREC);
        double eta = arf_get_d(af, ARF_RND_UP) * (1 + 1e-9) + 1e-300;
        if (eta > etamax) etamax = eta;
        fmpq_t qe; fmpq_init(qe);
        arf_set_d(af, bd); arf_get_fmpq(q, af); arf_set_d(af, eta); arf_get_fmpq(qe, af);
        fmpq_init(&lo[np].beta); fmpq_init(&hi[np].beta);
        fmpq_sub(&lo[np].beta, q, qe); fmpq_add(&hi[np].beta, q, qe);
        fmpq_clear(qe); np++;
    }
    for (int j = 0; j < 3; j++) for (int sgn = -1; sgn <= 1; sgn += 2) {
        for (int r = 0; r < 3; r++) {
            fmpq_init(lo[np].a + r); fmpq_init(hi[np].a + r);
            fmpq_set_si(lo[np].a + r, r == j ? sgn : 0, 1); fmpq_set_si(hi[np].a + r, r == j ? sgn : 0, 1);
        }
        fmpq_init(&lo[np].beta); fmpq_init(&hi[np].beta); fmpq_set_si(&lo[np].beta, LC, 1); fmpq_set_si(&hi[np].beta, LC, 1);
        np++;
    }
    arb_t m0a, m0b, e; arb_struct m1a[3], m1b[3], m2a[3][3], m2b[3][3];
    arb_init(m0a); arb_init(m0b); arb_init(e);
    for (int r = 0; r < 3; r++) { arb_init(m1a + r); arb_init(m1b + r); for (int s = 0; s < 3; s++) { arb_init(m2a[r] + s); arb_init(m2b[r] + s); } }
    int fb = poly_moments(m0b, m1b, m2b, hi, np);
    int fa = poly_moments(m0a, m1a, m2a, lo, np);
    if (fa && !fb) { fprintf(stderr, "inner polytope full, outer not\n"); exit(1); }
    {
        if (!fb) { arb_zero(m0b); for (int r = 0; r < 3; r++) for (int s = 0; s < 3; s++) arb_zero(m2b[r] + s); }
        if (!fa) { arb_zero(m0a); for (int r = 0; r < 3; r++) { arb_zero(m1a + r); for (int s = 0; s < 3; s++) arb_zero(m2a[r] + s); } }
        /* error: (mu0 + tr mu2)(P+) - (mu0 + tr mu2)(P-), plus the tail outside the cube */
        arb_sub(e, m0b, m0a, PREC);
        for (int r = 0; r < 3; r++) { arb_add(e, e, m2b[r] + r, PREC); arb_sub(e, e, m2a[r] + r, PREC); }
        arb_set_si(t, -LC * LC); arb_mul_2exp_si(t, t, -1); arb_exp(t, t, PREC);
        arb_set_d(w, LC * LC * LC + 4.0 * LC + 4.0 / LC + 1e-9); arb_mul(t, t, w, PREC); arb_const_pi(w, PREC); arb_mul(t, t, w, PREC); arb_mul_2exp_si(t, t, 2);
        arb_abs(e, e); arb_add(e, e, t, PREC);
        arb_add_error(m0a, e); for (int r = 0; r < 3; r++) { arb_add_error(m1a + r, e); for (int s = 0; s < 3; s++) arb_add_error(m2a[r] + s, e); }
        /* to four dimensions: x = h n + E z, density factor (2 pi)^-2 exp(-h^2/2) */
        arb_sqr(t, h, PREC); arb_mul_2exp_si(t, t, -1); arb_neg(t, t); arb_exp(t, t, PREC);
        arb_const_pi(w, PREC); arb_mul_2exp_si(w, w, 1); arb_sqr(w, w, PREC); arb_div(t, t, w, PREC);        /* factor */
        arb_struct em[4]; for (int j = 0; j < 4; j++) { arb_init(em + j); arb_zero(em + j); for (int r = 0; r < 3; r++) arb_addmul(em + j, Ef[r] + j, m1a + r, PREC); }
        arb_mul(M0, t, m0a, PREC);
        for (int j = 0; j < 4; j++) { arb_mul(w, h, n + j, PREC); arb_mul(w, w, m0a, PREC); arb_add(w, w, em + j, PREC); arb_mul(M1 + j, w, t, PREC); }
        for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) {
            arb_sqr(w, h, PREC); arb_mul(w, w, n + j, PREC); arb_mul(w, w, n + l, PREC); arb_mul(w, w, m0a, PREC);
            arb_mul(b, h, n + j, PREC); arb_addmul(w, b, em + l, PREC);
            arb_mul(b, h, n + l, PREC); arb_addmul(w, b, em + j, PREC);
            for (int r = 0; r < 3; r++) for (int s = 0; s < 3; s++) { arb_mul(b, Ef[r] + j, Ef[s] + l, PREC); arb_addmul(w, b, m2a[r] + s, PREC); }
            arb_mul(M2[j] + l, w, t, PREC);
        }
        for (int j = 0; j < 4; j++) arb_clear(em + j);
    }
    for (int m = 0; m < np; m++) { for (int r = 0; r < 3; r++) { fmpq_clear(lo[m].a + r); fmpq_clear(hi[m].a + r); } fmpq_clear(&lo[m].beta); fmpq_clear(&hi[m].beta); }
    arf_clear(af); fmpq_clear(q);
    arb_clear(m0a); arb_clear(m0b); arb_clear(e);
    for (int r = 0; r < 3; r++) { arb_clear(m1a + r); arb_clear(m1b + r); for (int s = 0; s < 3; s++) { arb_clear(m2a[r] + s); arb_clear(m2b[r] + s); } }
    for (int j = 0; j < 4; j++) { arb_clear(n + j); arb_clear(dc + j); for (int r = 0; r < 3; r++) arb_clear(Ef[r] + j); }
    arb_clear(L); arb_clear(h); arb_clear(t); arb_clear(w); arb_clear(b);
    *fa_out = fa; *eta_out = etamax;
    return fb;
}

/* ------------------------------------------------------------------ main */
/* the pairs [lo, hi] of "rho" (= a) and "gamma" in "local_refined" / "minimizer" of the output of family_optimum; the
 * Krawczyk test of "local_refined" must have given a unique critical point */
static int read_optimum(double *alo, double *ahi, double *glo, double *ghi, const char *path)
{
    double a[2], g[2];
    const char *lr = cr_object(cr_root(cr_file(path)), "local_refined"), *mn = cr_object(lr, "minimizer");
    if (!mn || !cr_string_is(lr, "status", "unique") || cr_vector(mn, "rho", a, 2) || cr_vector(mn, "gamma", g, 2)) return 1;
    if (!(0 < a[0] && a[0] <= a[1] && 0 < g[0] && g[0] <= g[1])) return 1;
    *alo = a[0]; *ahi = a[1]; *glo = g[0]; *ghi = g[1];
    return 0;
}

/* symmetric hull of the lower and upper triangles, then Cholesky; lower bounds of the smallest and largest pivot */
static int cholesky_hull(double *piv_min, double *piv_max, const arb_mat_t M)
{
    slong n = arb_mat_nrows(M);
    arb_mat_t A, L; arb_t t;
    arb_mat_init(A, n, n); arb_mat_init(L, n, n); arb_init(t);
    for (slong i = 0; i < n; i++)
        for (slong j = 0; j < n; j++)
            arb_union(arb_mat_entry(A, i, j), arb_mat_entry(M, i, j), arb_mat_entry(M, j, i), PREC);
    int ok = arb_mat_cho(L, A, PREC);
    *piv_min = ok ? INFINITY : -INFINITY; *piv_max = -INFINITY;
    for (slong j = 0; ok && j < n; j++) {
        arb_sqr(t, arb_mat_entry(L, j, j), PREC);
        double x = arb_lo_d(t);
        if (x < *piv_min) *piv_min = x;
        if (x > *piv_max) *piv_max = x;
    }
    arb_mat_clear(A); arb_mat_clear(L); arb_clear(t);
    return ok;
}

int main(int argc, char **argv)
{
    const char *opt = NULL, *out = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--optimum") && i + 1 < argc) opt = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else { fprintf(stderr, "usage: c16_4d_full_hessian --optimum F [--prec 128] --out F\n"); return 2; }
    }
    if (!opt || !out) { fprintf(stderr, "usage: c16_4d_full_hessian --optimum F [--prec 128] --out F\n"); return 2; }
    double w0 = wall_seconds(), alo, ahi, glo, ghi;
    if (read_optimum(&alo, &ahi, &glo, &ghi, opt)) { fprintf(stderr, "cannot read the enclosure of the critical point from %s\n", opt); return 1; }
    arb_t a, g, t, w, M0;
    arb_init(a); arb_init(g); arb_init(t); arb_init(w); arb_init(M0);
    arb_set_d(a, alo); arb_set_d(t, ahi); arb_union(a, a, t, PREC);
    arb_set_d(g, glo); arb_set_d(t, ghi); arb_union(g, g, t, PREC);
    arb_init(SQPI2); arb_const_pi(SQPI2, PREC); arb_mul_2exp_si(SQPI2, SQPI2, -1); arb_sqrt(SQPI2, SQPI2, PREC);
    setup(a, g);

    /* steps 2 and 3: moments of one pair of each orbit, carried to the orbit */
    static arb_struct FM0[K16][K16], FM1[K16][K16][4], FM2[K16][K16][4][4];
    static int done[K16][K16];
    struct { int i, k, pairs, fb, fa; double eta; arb_t M0; } orb[16];
    int norb = 0, with_facet = 0;
    arb_struct M1[4], M2[4][4];
    for (int j = 0; j < 4; j++) { arb_init(M1 + j); for (int l = 0; l < 4; l++) arb_init(M2[j] + l); }
    for (int i = 0; i < K16; i++) for (int k = 0; k < K16; k++) {
        arb_init(&FM0[i][k]);
        for (int r = 0; r < 4; r++) { arb_init(FM1[i][k] + r); for (int s = 0; s < 4; s++) arb_init(FM2[i][k][r] + s); }
    }
    for (int i0 = 0; i0 < K16; i0++) for (int k0 = i0 + 1; k0 < K16; k0++) {
        if (done[i0][k0]) continue;
        int fa; double eta;
        int fb = facet_moments(M0, M1, M2, i0, k0, &fa, &eta);
        orb[norb].i = i0; orb[norb].k = k0; orb[norb].fb = fb; orb[norb].fa = fa; orb[norb].eta = eta; orb[norb].pairs = 0;
        arb_init(orb[norb].M0); arb_set(orb[norb].M0, M0);
        for (int e = 0; e < NG; e++) {
            int i = GP[e][i0], k = GP[e][k0];
            if (done[i][k]) continue;
            done[i][k] = done[k][i] = 1; orb[norb].pairs++;
            const arb_struct *G = GM[e];
            for (int o = 0; o < 2; o++) {                /* the moments belong to the face, so to (i, k) and (k, i) */
                int p = o ? k : i, q = o ? i : k;
                arb_set(&FM0[p][q], M0);
                for (int r = 0; r < 4; r++) { arb_zero(FM1[p][q] + r); for (int c = 0; c < 4; c++) arb_addmul(FM1[p][q] + r, G + 4 * r + c, M1 + c, PREC); }
                for (int r = 0; r < 4; r++) for (int s = 0; s < 4; s++) {
                    arb_zero(FM2[p][q][r] + s);
                    for (int c = 0; c < 4; c++) for (int e2 = 0; e2 < 4; e2++) { arb_mul(t, G + 4 * r + c, M2[c] + e2, PREC); arb_addmul(FM2[p][q][r] + s, t, G + 4 * s + e2, PREC); }
                }
            }
        }
        if (fb) with_facet += orb[norb].pairs;
        norb++;
    }
    int all_pairs = 1;
    for (int i = 0; i < K16; i++) for (int k = 0; k < K16; k++) if (i != k && !done[i][k]) all_pairs = 0;

    /* masses (Lemma lem:facet-mass) and the Hessian of the squared error */
    arb_struct wm[K16], Lik[K16][K16];
    arb_zero(w);
    for (int i = 0; i < K16; i++) {
        arb_init(wm + i); arb_zero(wm + i);
        for (int k = 0; k < K16; k++) {
            arb_init(&Lik[i][k]); arb_zero(&Lik[i][k]);
            for (int j = 0; j < 4; j++) { arb_sub(t, C[k] + j, C[i] + j, PREC); arb_addmul(&Lik[i][k], t, t, PREC); }
            arb_sqrt(&Lik[i][k], &Lik[i][k], PREC);
        }
        if (i == 0) continue;
        arb_t c2, s; arb_init(c2); arb_init(s); arb_zero(c2);
        for (int j = 0; j < 4; j++) arb_addmul(c2, C[i] + j, C[i] + j, PREC);
        for (int k = 0; k < K16; k++) if (k != i) {      /* -<n_ik, c_i> M0_ik */
            arb_zero(t);
            for (int j = 0; j < 4; j++) { arb_sub(s, C[k] + j, C[i] + j, PREC); arb_addmul(t, s, C[i] + j, PREC); }
            arb_div(t, t, &Lik[i][k], PREC); arb_submul(wm + i, t, &FM0[i][k], PREC);
        }
        arb_div(wm + i, wm + i, c2, PREC); arb_add(w, w, wm + i, PREC);
        arb_clear(c2); arb_clear(s);
    }
    arb_sub_ui(wm, w, 1, PREC); arb_neg(wm, wm);
    arb_mat_t H; arb_mat_init(H, 64, 64);
    for (int i = 0; i < K16; i++) {
        for (int j = 0; j < 4; j++) arb_mul_2exp_si(arb_mat_entry(H, 4 * i + j, 4 * i + j), wm + i, 1);
        for (int k = 0; k < K16; k++) if (k != i) {
            for (int r = 0; r < 4; r++) for (int s = 0; s < 4; s++) {
                arb_set(t, FM2[i][k][r] + s); arb_submul(t, FM1[i][k] + r, C[i] + s, PREC); arb_submul(t, C[i] + r, FM1[i][k] + s, PREC);
                arb_mul(w, C[i] + r, C[i] + s, PREC); arb_addmul(t, w, &FM0[i][k], PREC);
                arb_div(t, t, &Lik[i][k], PREC); arb_mul_2exp_si(t, t, 1);
                arb_sub(arb_mat_entry(H, 4 * i + r, 4 * i + s), arb_mat_entry(H, 4 * i + r, 4 * i + s), t, PREC);
                arb_set(t, FM2[i][k][r] + s); arb_submul(t, FM1[i][k] + r, C[k] + s, PREC); arb_submul(t, C[i] + r, FM1[i][k] + s, PREC);
                arb_mul(w, C[i] + r, C[k] + s, PREC); arb_addmul(t, w, &FM0[i][k], PREC);
                arb_div(t, t, &Lik[i][k], PREC); arb_mul_2exp_si(t, t, 1);
                arb_set(arb_mat_entry(H, 4 * i + r, 4 * k + s), t);
            }
        }
    }
    double radmax = 0;
    for (int r = 0; r < 64; r++) for (int s = 0; s < 64; s++) radmax = fmax(radmax, mag_get_d(arb_radref(arb_mat_entry(H, r, s))));

    /* step 4: rotation directions Xi (A_pq c)_c, A_pq = e_p e_q^T - e_q e_p^T, and a floating-point complement Q */
    arb_mat_t Xi, Q, Qt, HQ, A, B, Bt, Gm, HX;
    arb_mat_init(Xi, 64, 6); arb_mat_init(Q, 64, 58); arb_mat_init(Qt, 58, 64); arb_mat_init(HQ, 64, 58); arb_mat_init(A, 58, 58);
    arb_mat_init(B, 64, 64); arb_mat_init(Bt, 64, 64); arb_mat_init(Gm, 64, 64); arb_mat_init(HX, 64, 6);
    for (int p = 0, col = 0; p < 4; p++) for (int q = p + 1; q < 4; q++, col++)
        for (int i = 0; i < K16; i++) { arb_set(arb_mat_entry(Xi, 4 * i + p, col), C[i] + q); arb_neg(arb_mat_entry(Xi, 4 * i + q, col), C[i] + p); }
    static double V[64][64]; int nv = 0;                 /* Gram-Schmidt on the midpoints of Xi, then on e_0, e_1, ... */
    for (int cand = 0; cand < 6 + 64 && nv < 64; cand++) {
        double v[64], nn = 0;
        for (int r = 0; r < 64; r++) v[r] = cand < 6 ? arf_get_d(arb_midref(arb_mat_entry(Xi, r, cand)), ARF_RND_NEAR) : (r == cand - 6);
        for (int pass = 0; pass < 2; pass++) for (int j = 0; j < nv; j++) { double d = 0; for (int r = 0; r < 64; r++) d += v[r] * V[j][r]; for (int r = 0; r < 64; r++) v[r] -= d * V[j][r]; }
        for (int r = 0; r < 64; r++) nn += v[r] * v[r];
        if (sqrt(nn) < (cand < 6 ? 1e-9 : 0.2)) continue;
        for (int r = 0; r < 64; r++) V[nv][r] = v[r] / sqrt(nn);
        nv++;
    }
    if (nv != 64) { fprintf(stderr, "the floating-point complement has %d columns\n", nv - 6); return 1; }
    for (int j = 0; j < 58; j++) for (int r = 0; r < 64; r++) arb_set_d(arb_mat_entry(Q, r, j), V[6 + j][r]);
    arb_mat_transpose(Qt, Q);
    arb_mat_mul(HQ, H, Q, PREC); arb_mat_mul(A, Qt, HQ, PREC);
    double piv_h, piv_hmax, piv_g, piv_gmax;
    int ok_h = cholesky_hull(&piv_h, &piv_hmax, A);
    for (int r = 0; r < 64; r++) {
        for (int j = 0; j < 58; j++) arb_set(arb_mat_entry(B, r, j), arb_mat_entry(Q, r, j));
        for (int j = 0; j < 6; j++) arb_set(arb_mat_entry(B, r, 58 + j), arb_mat_entry(Xi, r, j));
    }
    arb_mat_transpose(Bt, B); arb_mat_mul(Gm, Bt, B, PREC);
    int ok_g = cholesky_hull(&piv_g, &piv_gmax, Gm);
    /* diagnostics, not used by the proof: |H Xi| (zero at the critical point) and floating-point eigenvalues */
    arb_mat_mul(HX, H, Xi, PREC);
    double hx = 0;
    for (int r = 0; r < 64; r++) for (int j = 0; j < 6; j++) hx = fmax(hx, arb_abs_ub_d(arb_mat_entry(HX, r, j)));
    acb_mat_t Am; acb_ptr Ev = _acb_vec_init(64); acb_mat_init(Am, 64, 64);
    for (int i = 0; i < 64; i++) for (int j = 0; j < 64; j++)
        acb_set_d(acb_mat_entry(Am, i, j), 0.5 * (arf_get_d(arb_midref(arb_mat_entry(H, i, j)), ARF_RND_NEAR) + arf_get_d(arb_midref(arb_mat_entry(H, j, i)), ARF_RND_NEAR)));
    acb_mat_approx_eig_qr(Ev, NULL, NULL, Am, NULL, 0, 53);
    double ev[64];
    for (int i = 0; i < 64; i++) ev[i] = arf_get_d(arb_midref(acb_realref(Ev + i)), ARF_RND_NEAR) / 4;      /* of Delta = squared error / 4 */
    for (int i = 1; i < 64; i++) for (int j = i; j > 0 && ev[j - 1] > ev[j]; j--) { double s = ev[j]; ev[j] = ev[j - 1]; ev[j - 1] = s; }
    double ev0 = 0; for (int i = 0; i < 6; i++) ev0 = fmax(ev0, fabs(ev[i]));

    int ok = ok_h && ok_g && all_pairs && N_NONFINITE == 0 && NG == 72;
    double wall = wall_seconds() - w0;
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "{\n\"statement\": \"If all_checks_pass: at the critical point of the C16-4D family the Hessian of the distortion in all 64 "
               "coordinates is positive semidefinite with kernel spanned by the six rotation directions, so C16-4D is a strict local "
               "minimizer modulo rotations.\",\n");
    fprintf(f, "\"parameters\": {\"a\": "); json_interval(f, a); fprintf(f, ", \"gamma\": "); json_interval(f, g);
    arb_sqrt_ui(t, 2, PREC); arb_mul(t, t, g, PREC); fprintf(f, ", \"b\": "); json_interval(f, t); fprintf(f, "},\n");
    fprintf(f, "\"optimum_file\": "); json_string(f, opt); fprintf(f, ",\n\"cube_half_width\": %d,\n\"group_elements\": %d,\n", LC, NG);
    fprintf(f, "\"pair_orbits\": [\n");
    for (int o = 0; o < norb; o++) {
        fprintf(f, "  {\"representative\": [%d, %d], \"pairs\": %d, \"outer_polytope_has_interior\": %s, \"polygons_outer\": %d, \"polygons_inner\": %d, "
                   "\"eta_max\": %.17g, \"M0\": ", orb[o].i, orb[o].k, orb[o].pairs, orb[o].fb ? "true" : "false", orb[o].fb, orb[o].fa, orb[o].eta);
        json_interval(f, orb[o].M0); fprintf(f, "}%s\n", o + 1 < norb ? "," : "");
    }
    fprintf(f, "],\n\"all_pairs_covered\": %s, \"pairs_with_facet\": %d,\n", all_pairs ? "true" : "false", with_facet);
    fprintf(f, "\"masses\": {\"origin\": "); json_interval(f, wm); fprintf(f, ", \"axis\": "); json_interval(f, wm + 1);
    fprintf(f, ", \"product\": "); json_interval(f, wm + 7); fprintf(f, "},\n");
    fprintf(f, "\"integrals\": {\"count\": %ld, \"without_convergence\": %ld, \"non_finite\": %ld},\n", N_INT, N_NOCONV, N_NONFINITE);
    fprintf(f, "\"hessian_entry_radius_max\": %.17g,\n", radmax);
    fprintf(f, "\"positive_definite_on_complement\": %s, \"cholesky_pivots_lower_min\": %.17g, \"cholesky_pivots_lower_max\": %.17g,\n", ok_h ? "true" : "false", piv_h, piv_hmax);
    fprintf(f, "\"gram_positive_definite\": %s, \"gram_pivots_lower_min\": %.17g,\n", ok_g ? "true" : "false", piv_g);
    fprintf(f, "\"diagnostics\": {\"abs_H_Xi_max\": %.17g, \"float_eigenvalues_of_Delta\": {\"six_smallest_abs_max\": %.17g, \"others_min\": %.17g, \"others_max\": %.17g}},\n",
            hx, ev0, ev[6], ev[63]);
    fprintf(f, "\"all_checks_pass\": %s,\n\"arb_precision_bits\": %ld,\n\"seconds\": %.3f,\n", ok ? "true" : "false", (long) PREC, wall);
    json_environment(f, argc, argv, PREC, 1, wall, cpu_seconds());
    fprintf(f, "\n}\n");
    fclose(f);
    fprintf(stderr, "PD on complement %d (pivots %.4e to %.4e), Gram PD %d (min pivot %.4e), pairs with a facet %d, entry radius %.2e, "
                    "integrals %ld (no convergence %ld, non-finite %ld), %.1f s\n",
            ok_h, piv_h, piv_hmax, ok_g, piv_g, with_facet, radmax, N_INT, N_NOCONV, N_NONFINITE, wall);
    return ok ? 0 : 1;
}
