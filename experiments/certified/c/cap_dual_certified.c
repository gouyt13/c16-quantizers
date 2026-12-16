/* Certified lower bounds on the optimal sixteen-point distortion from the shell-wise relaxation
 * (Theorem thm:cap; Theorem thm:cert-lower), in Arb. Cases: C16-4D (p = 4) and C16-2D (p = 2); the K = 16 family at p = 8 and p = 15.
 *
 * For X ~ N(0, I_p), R = |X|, a dual function lambda and every codebook C of K points,
 *     E min_c |X - c|^2  >=  E lambda(R) - K sup_{t >= 0} W(t),
 *     W(t) = E (lambda(|X|) - |X - t e_1|^2)_+ .
 * lambda is piecewise linear through the stored knots and constant beyond the last knot. The program
 * encloses E lambda(R) and proves sup_t W(t) <= S for a stated number S:
 *  * V(t, tau) = E (lambda(|X|) - |X|^2 + 2 t X_1 - tau)_+ is convex and even in t, so it is
 *    nondecreasing in t >= 0, and it is nonincreasing in tau. Hence W(t) = V(t, t^2) <= V(t2, t1^2)
 *    for t1 <= t <= t2. The interval [0, T] is bisected until V(t2, t1^2) <= S on every piece.
 *  * For t >= T: W(t) <= lmax P(R >= t - sqrt(lmax)), lmax = max lambda.
 *  * V(t, tau) = int Psi(2 r t, r^2 + tau - lambda(r)) f_p(r) dr, f_p the chi_p density and
 *    Psi(d, g) = E (d u - g)_+ for the first coordinate u of a uniform point of S^{p-1}:
 *      g >= d: 0;   g <= -d: -g;   otherwise, with c = g / d = cos(theta),
 *      p = 2: (d / pi) (sin(theta) - c theta),
 *      p = 4: d ((2 / (3 pi)) sin(theta)^3 - c (theta - sin(theta) cos(theta)) / pi),
 *      p = 8: d (16 / (5 pi)) (sin(theta)^7 / 7 - c I_6(theta)),
 *             I_6(theta) = 5 theta / 16 - sin(theta) c (sin^4 / 6 + 5 sin^2 / 24 + 5 / 16),
 *      p = 15: d G_15(c), G_15(z) = (3003 / 2048) int_z^1 (u - z) (1 - u^2)^6 du, a polynomial in z.
 *    Psi is nondecreasing in d and nonincreasing in g. The radial integral is taken piece by piece
 *    between the knots with FLINT's rigorous integrator (acb_calc_integrate). In the scaled variable
 *    s = r / h (h the knot spacing) the knots are integers.
 *  * P(R >= q) for the chi_p law: exp(-x) sum_{k < p/2} x^k / k! (p even, x = q^2 / 2) and
 *    erfc(q / sqrt 2) + sqrt(2 / pi) exp(-x) sum_{j=1}^{(p-1)/2} q^(2j-1) / (2j-1)!! (p odd).
 *  * p = 15 also gives the bound for p = 16 by Flury's projection argument.
 * The location of the supremum (and so S = floating-point maximum + 1e-5) is found by evaluating W on
 * a grid; this search is not part of the proof.
 *
 * Usage: cap_dual_certified CASE... [--root DIR] [--prec 96] --out F    (CASE: c16_4d c16_2d k16_p8 k16_p15) */
#include "arbcert.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <flint/fmpz.h>
#include <flint/fmpq.h>
#include <flint/acb.h>
#include <flint/acb_calc.h>
#include <flint/acb_hypgeom.h>
#include <flint/arb_hypgeom.h>

static slong PREC = 96;

typedef struct { const char *name; int p, K; const char *knots; int T; const char *slack; } case_t;
static const case_t CASES[4] = {
    {"c16_4d", 4, 16, "results/bounds/bounds_cap_dual_lambda.txt", 13, "1e-5"},
    {"c16_2d", 2, 16, "results/bounds/bounds_cap_dual_lambda_2d.txt", 12, "1e-5"},
    {"k16_p8", 8, 16, "results/numerics/k16_family/dual_bound/dual_p8_K16_lambda.txt", 14, "1e-5"},
    {"k16_p15", 15, 16, "results/numerics/k16_family/dual_bound/dual_p15_K16_lambda.txt", 16, "1e-5"},
};

/* ------------------------------------------------------------------ G_15, G_8, chi constants */
static fmpq_t G15[15];

static void init_g15(void)
{
    for (int i = 0; i < 15; i++) fmpq_init(G15[i]);
    fmpq_t a, t;
    fmpq_init(a); fmpq_init(t);
    for (int k = 0; k <= 6; k++) {
        fmpz_t bin;
        fmpz_init(bin);
        fmpz_bin_uiui(bin, 6, k);
        if (k % 2) fmpz_neg(bin, bin);
        fmpq_set_fmpz_frac(a, bin, (fmpz_t) {1});
        fmpq_div_fmpz(t, a, (fmpz_t) {2 * k + 2}); fmpq_add(G15[0], G15[0], t); fmpq_sub(G15[2 * k + 2 > 14 ? 14 : 2 * k + 2], G15[2 * k + 2 > 14 ? 14 : 2 * k + 2], t);
        fmpq_div_fmpz(t, a, (fmpz_t) {2 * k + 1}); fmpq_sub(G15[1], G15[1], t); fmpq_add(G15[2 * k + 2 > 14 ? 14 : 2 * k + 2], G15[2 * k + 2 > 14 ? 14 : 2 * k + 2], t);
        fmpz_clear(bin);
    }
    fmpq_set_si(t, 3003, 2048);
    for (int i = 0; i < 15; i++) fmpq_mul(G15[i], G15[i], t);
    fmpq_clear(a); fmpq_clear(t);
}

static void g15_acb(acb_t v, const acb_t z, slong prec)
{
    acb_t c;
    acb_init(c);
    acb_zero(v);
    for (int i = 14; i >= 0; i--) {
        acb_mul(v, v, z, prec);
        arb_set_fmpq(acb_realref(c), G15[i], prec);
        arb_zero(acb_imagref(c));
        acb_add(v, v, c, prec);
    }
    acb_clear(c);
}

/* G_8 with q = sin(theta), th = theta, c = cos(theta) */
static void g8_acb(acb_t r, const acb_t c, const acb_t q, const acb_t th, const acb_t pi, slong prec)
{
    acb_t i6, t, u;
    acb_init(i6); acb_init(t); acb_init(u);
    acb_pow_ui(t, q, 4, prec); acb_div_ui(t, t, 6, prec);
    acb_mul(u, q, q, prec); acb_mul_ui(u, u, 5, prec); acb_div_ui(u, u, 24, prec); acb_add(t, t, u, prec);
    acb_set_ui(u, 5); acb_div_ui(u, u, 16, prec); acb_add(t, t, u, prec);
    acb_mul(t, t, c, prec); acb_mul(t, t, q, prec);
    acb_mul_ui(i6, th, 5, prec); acb_div_ui(i6, i6, 16, prec); acb_sub(i6, i6, t, prec);
    acb_pow_ui(t, q, 7, prec); acb_div_ui(t, t, 7, prec);
    acb_mul(u, c, i6, prec); acb_sub(t, t, u, prec);
    acb_mul_ui(t, t, 16, prec); acb_mul_ui(u, pi, 5, prec); acb_div(r, t, u, prec);
    acb_clear(i6); acb_clear(t); acb_clear(u);
}

static void chi_const(acb_t r, int p, slong prec)
{
    if (p == 8) { acb_set_ui(r, 1); acb_div_ui(r, r, 48, prec); return; }
    acb_t t;                                        /* 2^(13/2) Gamma(15/2) = 135135 sqrt(2 pi) / 2 */
    acb_init(t);
    acb_const_pi(t, prec); acb_mul_2exp_si(t, t, 1); acb_sqrt(t, t, prec); acb_mul_ui(t, t, 135135, prec);
    acb_set_ui(r, 2); acb_div(r, r, t, prec);
    acb_clear(t);
}

/* chi_p density */
static void density(acb_t res, int p, const acb_t r, slong prec)
{
    acb_t e, t;
    acb_init(e); acb_init(t);
    acb_mul(e, r, r, prec); acb_mul_2exp_si(e, e, -1); acb_neg(e, e); acb_exp(e, e, prec);
    if (p == 2) acb_mul(res, r, e, prec);
    else if (p == 4) { acb_pow_ui(t, r, 3, prec); acb_mul(t, t, e, prec); acb_mul_2exp_si(res, t, -1); }
    else { acb_pow_ui(t, r, p - 1, prec); acb_mul(t, t, e, prec); acb_t c; acb_init(c); chi_const(c, p, prec); acb_mul(res, t, c, prec); acb_clear(c); }
    acb_clear(e); acb_clear(t);
}

/* ------------------------------------------------------------------ Psi on real balls */
static void psi_point(arb_t res, int p, const arb_t d, const arb_t g, slong prec)
{
    if (arb_ge(g, d)) { arb_zero(res); return; }
    arb_t t;
    arb_init(t);
    arb_neg(t, d);
    if (arb_le(g, t)) { arb_neg(res, g); arb_clear(t); return; }
    if (!arb_is_positive(d)) { arb_neg(t, g); arb_zero(res); arb_union(res, t, res, prec); arb_clear(t); return; }
    arb_t c, one, mone;
    arb_init(c); arb_init(one); arb_init(mone);
    arb_div(c, g, d, prec);
    arb_one(one); arb_set_si(mone, -1);
    if (arb_lt(c, one) && arb_gt(c, mone)) {
        acb_t cc, q, th, pi, v;
        acb_init(cc); acb_init(q); acb_init(th); acb_init(pi); acb_init(v);
        arb_t thr, s;
        arb_init(thr); arb_init(s);
        arb_acos(thr, c, prec);
        arb_sin(s, thr, prec);
        if (p == 2) {
            arb_mul(t, c, thr, prec); arb_sub(t, s, t, prec); arb_mul(t, t, d, prec);
            arb_const_pi(c, prec); arb_div(res, t, c, prec);
        } else if (p == 8 || p == 15) {
            acb_set_arb(cc, c); acb_set_arb(q, s); acb_set_arb(th, thr); acb_const_pi(pi, prec);
            if (p == 8) g8_acb(v, cc, q, th, pi, prec); else g15_acb(v, cc, prec);
            arb_mul(res, d, acb_realref(v), prec);
        } else {                                    /* p = 4 */
            arb_t pir, u;
            arb_init(pir); arb_init(u);
            arb_const_pi(pir, prec);
            arb_pow_ui(t, s, 3, prec); arb_mul_2exp_si(t, t, 1); arb_mul_ui(u, pir, 3, prec); arb_div(t, t, u, prec);
            arb_mul(u, s, c, prec); arb_sub(u, thr, u, prec); arb_mul(u, c, u, prec); arb_div(u, u, pir, prec);
            arb_sub(t, t, u, prec); arb_mul(res, d, t, prec);
            arb_clear(pir); arb_clear(u);
        }
        arb_clear(thr); arb_clear(s);
        acb_clear(cc); acb_clear(q); acb_clear(th); acb_clear(pi); acb_clear(v);
    } else {                                        /* c overlaps +1 or -1: 0 <= Psi <= d + |g| */
        arb_abs(t, g); arb_add(t, d, t, prec);
        arb_zero(res);
        arb_union(res, res, t, prec);
    }
    arb_clear(c); arb_clear(one); arb_clear(mone); arb_clear(t);
}

static void ball_from_arf(arb_t r, const arf_t x) { arb_set_arf(r, x); }

/* Psi over real balls d >= 0, g of any radius, by monotonicity */
static void psi_range(arb_t res, int p, const arb_t d, const arb_t g, slong prec)
{
    arf_t x;
    arb_t dl, du, gl, gu, a, b;
    arf_init(x); arb_init(dl); arb_init(du); arb_init(gl); arb_init(gu); arb_init(a); arb_init(b);
    arb_get_lbound_arf(x, d, prec); ball_from_arf(dl, x);
    arb_get_ubound_arf(x, d, prec); ball_from_arf(du, x);
    arb_get_lbound_arf(x, g, prec); ball_from_arf(gl, x);
    arb_get_ubound_arf(x, g, prec); ball_from_arf(gu, x);
    if (arb_is_negative(dl)) arb_zero(dl);
    psi_point(a, p, dl, gu, prec);
    psi_point(b, p, du, gl, prec);
    arb_union(res, a, b, prec);
    arf_clear(x); arb_clear(dl); arb_clear(du); arb_clear(gl); arb_clear(gu); arb_clear(a); arb_clear(b);
}

/* ------------------------------------------------------------------ integrands */
typedef struct { int p; arb_struct t, tau, A, B, h; } vpar;

static void density_real(arb_t res, int p, const arb_t r, slong prec)
{
    acb_t z, v;
    acb_init(z); acb_init(v);
    acb_set_arb(z, r);
    density(v, p, z, prec);
    arb_set(res, acb_realref(v));
    acb_clear(z); acb_clear(v);
}

/* f(s) on one piece; r = h s; order 1: also check holomorphy on the ball s */
static int v_integrand(acb_ptr out, const acb_t s, void *param, slong order, slong prec)
{
    const vpar *P = param;
    arb_t sr, r_re, g_re, d_re, two_t, x, md;
    arb_init(sr); arb_init(r_re); arb_init(g_re); arb_init(d_re); arb_init(two_t); arb_init(x); arb_init(md);
    arb_set(sr, acb_realref(s));
    arb_mul(r_re, &P->h, sr, prec);
    arb_mul_2exp_si(two_t, &P->t, 1);
    arb_sqr(g_re, r_re, prec); arb_add(g_re, g_re, &P->tau, prec); arb_sub(g_re, g_re, &P->A, prec);
    arb_mul(x, &P->B, sr, prec); arb_sub(g_re, g_re, x, prec);
    arb_mul(d_re, two_t, r_re, prec);
    arb_neg(md, d_re);
    if (order == 0 && arb_is_zero(acb_imagref(s))) {
        psi_range(x, P->p, d_re, g_re, prec);
        arb_t den;
        arb_init(den);
        density_real(den, P->p, r_re, prec);
        arb_mul(x, x, den, prec);
        arb_mul(x, x, &P->h, prec);
        acb_set_arb(out, x);
        arb_clear(den);
    } else if (arb_gt(g_re, d_re)) {
        acb_zero(out);
    } else {
        acb_t r, g, d, c, q, th, val, den, t, I, pi;
        acb_init(r); acb_init(g); acb_init(d); acb_init(c); acb_init(q); acb_init(th); acb_init(val); acb_init(den);
        acb_init(t); acb_init(I); acb_init(pi);
        acb_mul_arb(r, s, &P->h, prec);
        acb_mul(g, r, r, prec); acb_add_arb(g, g, &P->tau, prec); acb_sub_arb(g, g, &P->A, prec);
        acb_mul_arb(t, s, &P->B, prec); acb_sub(g, g, t, prec);
        if (arb_lt(g_re, md)) {
            density(den, P->p, r, prec);
            acb_neg(out, g); acb_mul(out, out, den, prec); acb_mul_arb(out, out, &P->h, prec);
        } else if (arb_lt(g_re, d_re) && arb_gt(g_re, md)) {
            acb_mul_arb(d, r, two_t, prec);
            acb_div(c, g, d, prec);
            if (!acb_is_finite(c)) acb_indeterminate(out);
            else {
                acb_mul(t, c, c, prec); acb_neg(t, t); acb_add_ui(t, t, 1, prec);
                acb_sqrt_analytic(q, t, order != 0, prec);
                acb_onei(I);
                acb_mul(t, I, q, prec); acb_add(t, c, t, prec);
                acb_log_analytic(th, t, order != 0, prec);
                acb_mul(th, th, I, prec); acb_neg(th, th);              /* -i log(c + i q) */
                acb_const_pi(pi, prec);
                if (P->p == 2) {
                    acb_mul(t, c, th, prec); acb_sub(t, q, t, prec); acb_mul(t, d, t, prec); acb_div(val, t, pi, prec);
                } else if (P->p == 8) {
                    g8_acb(t, c, q, th, pi, prec); acb_mul(val, d, t, prec);
                } else if (P->p == 15) {
                    g15_acb(t, c, prec); acb_mul(val, d, t, prec);
                } else {
                    acb_t u, w;
                    acb_init(u); acb_init(w);
                    acb_pow_ui(u, q, 3, prec); acb_mul_2exp_si(u, u, 1); acb_mul_ui(w, pi, 3, prec); acb_div(u, u, w, prec);
                    acb_mul(w, q, c, prec); acb_sub(w, th, w, prec); acb_mul(w, c, w, prec); acb_div(w, w, pi, prec);
                    acb_sub(u, u, w, prec); acb_mul(val, d, u, prec);
                    acb_clear(u); acb_clear(w);
                }
                density(den, P->p, r, prec);
                acb_mul(out, val, den, prec); acb_mul_arb(out, out, &P->h, prec);
            }
        } else acb_indeterminate(out);
        acb_clear(r); acb_clear(g); acb_clear(d); acb_clear(c); acb_clear(q); acb_clear(th); acb_clear(val); acb_clear(den);
        acb_clear(t); acb_clear(I); acb_clear(pi);
    }
    arb_clear(sr); arb_clear(r_re); arb_clear(g_re); arb_clear(d_re); arb_clear(two_t); arb_clear(x); arb_clear(md);
    return 0;
}

typedef struct { int p; arb_struct A, B, h; } mpar;

static int m_integrand(acb_ptr out, const acb_t s, void *param, slong order, slong prec)
{
    (void) order;
    const mpar *P = param;
    acb_t r, den, l;
    acb_init(r); acb_init(den); acb_init(l);
    acb_mul_arb(r, s, &P->h, prec);
    density(den, P->p, r, prec);
    acb_mul_arb(l, s, &P->B, prec); acb_add_arb(l, l, &P->A, prec);
    acb_mul(out, l, den, prec);
    acb_mul_arb(out, out, &P->h, prec);
    acb_clear(r); acb_clear(den); acb_clear(l);
    return 0;
}

/* ------------------------------------------------------------------ dual function */
typedef struct { arb_struct *l; int n; arb_t h; char hstr[32]; arb_t lmax; } dual_t;

static void dual_read(dual_t *D, const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    char line[512];
    int cap = 256, m = 0;
    double ks[1024];
    char vals[1024][64];
    while (fgets(line, sizeof line, f)) {
        /* every line, also a comment, must fit the buffer */
        if (!strchr(line, '\n') && !feof(f)) { fprintf(stderr, "%s: a line is too long\n", path); exit(1); }
        if (line[0] == '#' || strspn(line, " \t\r\n") == strlen(line)) continue;
        char a[64], b[64], more, *end;
        /* a line of the table is two complete fields: the knot, a finite number, and its value */
        if (sscanf(line, "%63s %63s %c", a, b, &more) != 2 || strlen(a) >= 63 || strlen(b) >= 63) {
            fprintf(stderr, "%s: a line is not a knot and a value\n", path); exit(1);
        }
        ks[m] = strtod(a, &end);
        if (end == a || *end || !isfinite(ks[m])) { fprintf(stderr, "%s: a knot is not a finite number\n", path); exit(1); }
        strcpy(vals[m], b);
        m++;
        if (m >= 1024) { fprintf(stderr, "too many knots\n"); exit(1); }
    }
    fclose(f);
    (void) cap;
    /* spacing: Fraction(ks[1] - ks[0]).limit_denominator(1000); the files use h = 1/10 */
    if (m < 2) { fprintf(stderr, "%s: fewer than two knots\n", path); exit(1); }
    double hd = ks[1] - ks[0];
    int den = 0;
    for (int q = 1; q <= 1000; q++) if (fabs(hd * q - round(hd * q)) < 1e-9) { den = q; break; }
    long num = den ? lround(hd * den) : 0;
    if (!den || num < 1) { fprintf(stderr, "%s: the spacing of the knots is not a positive fraction with denominator up to 1000\n", path); exit(1); }
    for (int i = 0; i < m; i++) if (fabs(ks[i] - i * (double) num / den) >= 1e-9) { fprintf(stderr, "knots are not equally spaced\n"); exit(1); }
    arb_init(D->h);
    arb_set_si(D->h, num); arb_div_si(D->h, D->h, den, PREC);
    snprintf(D->hstr, sizeof D->hstr, "%ld/%d", num, den);
    D->n = m - 1;
    D->l = _arb_vec_init(m);
    for (int i = 0; i < m; i++)
        if (arb_set_str(D->l + i, vals[i], PREC) || !arb_is_finite(D->l + i)) { fprintf(stderr, "%s: knot %d has no finite value\n", path, i); exit(1); }
    arb_init(D->lmax);
    arb_set(D->lmax, D->l + 0);
    for (int i = 1; i < m; i++) arb_max(D->lmax, D->lmax, D->l + i, PREC);
}

static void dual_coef(arb_t A, arb_t B, const dual_t *D, int k)
{
    if (k >= D->n) { arb_set(A, D->l + D->n); arb_zero(B); return; }
    arb_sub(B, D->l + k + 1, D->l + k, PREC);
    arb_mul_si(A, B, k, PREC);
    arb_sub(A, D->l + k, A, PREC);
}

/* P(R >= q) for R ~ chi_p and a real ball q > 0 */
static void chi_tail(arb_t res, int p, const arb_t q)
{
    arb_t x, term, tot, e;
    arb_init(x); arb_init(term); arb_init(tot); arb_init(e);
    arb_sqr(x, q, PREC); arb_mul_2exp_si(x, x, -1);
    arb_neg(e, x); arb_exp(e, e, PREC);
    if (p == 2) arb_set(res, e);
    else if (p == 4) { arb_add_ui(tot, x, 1, PREC); arb_mul(res, e, tot, PREC); }
    else if (p % 2 == 0) {
        arb_one(term); arb_one(tot);
        for (int k = 1; k < p / 2; k++) { arb_mul(term, term, x, PREC); arb_div_ui(term, term, k, PREC); arb_add(tot, tot, term, PREC); }
        arb_mul(res, e, tot, PREC);
    } else {
        int m = (p - 1) / 2;
        arb_set(term, q); arb_set(tot, q);
        for (int j = 2; j <= m; j++) { arb_mul(term, term, q, PREC); arb_mul(term, term, q, PREC); arb_div_ui(term, term, 2 * j - 1, PREC); arb_add(tot, tot, term, PREC); }
        arb_t s2, er, c;
        arb_init(s2); arb_init(er); arb_init(c);
        arb_sqrt_ui(s2, 2, PREC); arb_div(er, q, s2, PREC); arb_hypgeom_erfc(er, er, PREC);
        arb_const_pi(c, PREC); arb_ui_div(c, 2, c, PREC); arb_sqrt(c, c, PREC);
        arb_mul(c, c, e, PREC); arb_mul(c, c, tot, PREC);
        arb_add(res, er, c, PREC);
        arb_clear(s2); arb_clear(er); arb_clear(c);
    }
    arb_clear(x); arb_clear(term); arb_clear(tot); arb_clear(e);
}

static void integrate(arb_t res, acb_calc_func_t f, void *param, double a, double b, slong goal, const mag_t tol)
{
    acb_t r, A, B;
    acb_init(r); acb_init(A); acb_init(B);
    acb_set_d(A, a); acb_set_d(B, b);
    acb_calc_integrate(r, f, param, A, B, goal, tol, NULL, PREC);
    arb_set(res, acb_realref(r));
    acb_clear(r); acb_clear(A); acb_clear(B);
}

/* enclosure of V(t, tau) for balls t > 0 and tau <= t^2 (tol: relative and absolute 2^-e).
 * Beyond the last knot lambda = lambda_n, and the integrand vanishes for r >= t + sqrt(max(rad, 0)),
 * rad = t^2 + lambda_n - tau. The cut uses the upper end of the ball of rad; without a finite ball, or
 * with a cut beyond 1e12 knots, the result is indeterminate. */
static void V_upper(arb_t tot, int p, const dual_t *D, const arb_t t, const arb_t tau, int e)
{
    mag_t tol;
    mag_init(tol);
    mag_set_ui_2exp_si(tol, 1, -e);
    arb_t rad, rcut, x;
    arb_init(rad); arb_init(rcut); arb_init(x);
    arb_sqr(rad, t, PREC); arb_add(rad, rad, D->l + D->n, PREC); arb_sub(rad, rad, tau, PREC);
    if (!arb_is_finite(rad) || !arb_is_finite(t)) {
        arb_indeterminate(tot);
        arb_clear(rad); arb_clear(rcut); arb_clear(x);
        mag_clear(tol);
        return;
    }
    {
        arf_t ub;
        arf_init(ub);
        arb_get_ubound_arf(ub, rad, PREC);
        if (arf_sgn(ub) > 0) { arb_set_arf(x, ub); arb_sqrt(x, x, PREC); arb_add(rcut, t, x, PREC); } else arb_set(rcut, t);
        arf_clear(ub);
    }
    arb_div(x, rcut, D->h, PREC);
    double xu = arb_hi_d(x);
    if (!(xu <= 1e12)) {                            /* also NaN */
        arb_indeterminate(tot);
        arb_clear(rad); arb_clear(rcut); arb_clear(x);
        mag_clear(tol);
        return;
    }
    int64_t sc = (int64_t) ceil(xu) + 1;
    int64_t s_cut = sc > D->n ? sc : D->n;
    vpar P;
    P.p = p;
    arb_init(&P.t); arb_init(&P.tau); arb_init(&P.A); arb_init(&P.B); arb_init(&P.h);
    arb_set(&P.t, t); arb_set(&P.tau, tau); arb_set(&P.h, D->h);
    arb_zero(tot);
    for (int k = 0; k < D->n; k++) {
        dual_coef(&P.A, &P.B, D, k);
        integrate(x, v_integrand, &P, k, k + 1, e, tol);
        arb_add(tot, tot, x, PREC);
    }
    if (s_cut > D->n) {
        dual_coef(&P.A, &P.B, D, D->n);
        integrate(x, v_integrand, &P, D->n, s_cut, e, tol);
        arb_add(tot, tot, x, PREC);
    }
    arb_clear(&P.t); arb_clear(&P.tau); arb_clear(&P.A); arb_clear(&P.B); arb_clear(&P.h);
    arb_clear(rad); arb_clear(rcut); arb_clear(x);
    mag_clear(tol);
}

static void mean_lambda(arb_t tot, int p, const dual_t *D)
{
    mag_t tol;
    mag_init(tol);
    mag_set_ui_2exp_si(tol, 1, -PREC);              /* relative 2^-60, absolute 2^-prec */
    mpar P;
    P.p = p;
    arb_init(&P.A); arb_init(&P.B); arb_init(&P.h);
    arb_set(&P.h, D->h);
    arb_t x;
    arb_init(x);
    arb_zero(tot);
    for (int k = 0; k < D->n; k++) {
        dual_coef(&P.A, &P.B, D, k);
        integrate(x, m_integrand, &P, k, k + 1, 60, tol);
        arb_add(tot, tot, x, PREC);
    }
    arb_mul_si(x, D->h, D->n, PREC);
    chi_tail(x, p, x);
    arb_mul(x, x, D->l + D->n, PREC);
    arb_add(tot, tot, x, PREC);
    arb_clear(&P.A); arb_clear(&P.B); arb_clear(&P.h); arb_clear(x);
    mag_clear(tol);
}

/* shortest decimal string that reads back as x (Python's repr) */
static void shortest_repr(char *buf, double x)
{
    for (int dgt = 1; dgt <= 17; dgt++) {
        snprintf(buf, 32, "%.*g", dgt, x);
        if (strtod(buf, NULL) == x) return;
    }
}

static void w_float(double *val, double *tm, int p, const dual_t *D, const arb_t t)
{
    arb_t tau, v;
    arb_init(tau); arb_init(v);
    arb_sqr(tau, t, PREC);
    V_upper(v, p, D, t, tau, 30);
    *val = arf_get_d(arb_midref(v), ARF_RND_NEAR);
    *tm = arf_get_d(arb_midref(t), ARF_RND_NEAR);
    arb_clear(tau); arb_clear(v);
}

static int better(double v, double t, double bv, double bt) { return v > bv || (v == bv && t > bt); }

/* float(Fraction): correctly rounded quotient of the (small) numerator and denominator */
static double qd(const fmpq_t x) { return fmpz_get_d(fmpq_numref(x)) / fmpz_get_d(fmpq_denref(x)); }

static int run_case(FILE *f, const case_t *C, const char *root, int first)
{
    double t0 = wall_seconds();
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", root, C->knots);
    dual_t D;
    dual_read(&D, path);
    int p = C->p;
    arb_t El, t, S, q, tail, a1, a2, u, x;
    arb_init(El); arb_init(t); arb_init(S); arb_init(q); arb_init(tail); arb_init(a1); arb_init(a2); arb_init(u); arb_init(x);
    mean_lambda(El, p, &D);
    /* floating-point location of the supremum (not part of the proof): W on a grid */
    double bv = -INFINITY, bt = 0, v, tm;
    for (int j = 1; j < 50 * 6; j++) {
        arb_set_si(t, j); arb_div_ui(t, t, 50, PREC);
        w_float(&v, &tm, p, &D, t);
        if (better(v, tm, bv, bt)) { bv = v; bt = tm; }
    }
    int steps[2] = {2000, 100000};
    for (int si = 0; si < 2; si++) {
        double cbv = bv, cbt = bt, base = bt;
        for (int j = -50; j <= 50; j++) {
            if (!(base + (double) j / steps[si] > 0)) continue;
            arb_set_d(t, base); arb_set_si(x, j); arb_div_ui(x, x, steps[si], PREC); arb_add(t, t, x, PREC);
            w_float(&v, &tm, p, &D, t);
            if (better(v, tm, cbv, cbt)) { cbv = v; cbt = tm; }
        }
        bv = cbv; bt = cbt;
    }
    char rep[40];
    shortest_repr(rep, bv);
    arb_set_str(S, rep, PREC);
    arb_set_str(x, C->slack, PREC);
    arb_add(S, S, x, PREC);
    double Sd = nextafter(arf_get_d(arb_midref(S), ARF_RND_NEAR), INFINITY);
    {   /* S = nextafter(float(S.upper()), +inf): a double; the certified statement is sup W <= S */
        arf_t ub;
        arf_init(ub);
        arb_get_ubound_arf(ub, S, PREC);
        Sd = nextafter(arf_get_d(ub, ARF_RND_NEAR), INFINITY);
        arf_clear(ub);
    }
    arb_set_d(S, Sd);
    /* tail t >= T */
    arb_sqrt(x, D.lmax, PREC);
    arb_set_si(q, C->T); arb_sub(q, q, x, PREC);
    chi_tail(tail, p, q);
    arb_mul(tail, D.lmax, tail, PREC);
    int ok = arb_is_positive(q) && arb_lt(tail, S);
    /* bisection on [0, T]: stack of exact rational endpoints (numerators over 20 * 2^k) */
    typedef struct { fmpq_t lo, hi; } seg;
    long cap = 4096, top = 0;
    seg *st = malloc(cap * sizeof(seg));
    for (int j = 20 * C->T - 1; j >= 0; j--) {
        fmpq_init(st[top].lo); fmpq_init(st[top].hi);
        fmpq_set_si(st[top].lo, j, 20); fmpq_set_si(st[top].hi, j + 1, 20);
        top++;
    }
    long accepted = 0, evals = 0;
    double min_width = 1.0, wt1 = 0, wt2 = 0, wsl = INFINITY;
    int have_worst = 0;
    fmpq_t w, m, lim;
    fmpq_init(w); fmpq_init(m); fmpq_init(lim);
    fmpq_set_si(lim, 1, 1 << 26);
    while (top && ok) {
        seg sg = st[--top];
        arb_set_fmpq(a1, sg.lo, PREC);
        arb_set_fmpq(a2, sg.hi, PREC);
        arb_sqr(x, a1, PREC);
        V_upper(u, p, &D, a2, x, 44);
        evals++;
        fmpq_sub(w, sg.hi, sg.lo);
        if (arb_lt(u, S)) {
            accepted++;
            min_width = fmin(min_width, qd(w));
            arb_sub(x, S, u, PREC);
            double sl = arf_get_d(arb_midref(x), ARF_RND_NEAR) - mag_get_d(arb_radref(x));
            {
                arf_t lb;
                arf_init(lb);
                arb_get_lbound_arf(lb, x, PREC);
                sl = arf_get_d(lb, ARF_RND_NEAR);
                arf_clear(lb);
            }
            if (!have_worst || sl < wsl) { wt1 = qd(sg.lo); wt2 = qd(sg.hi); wsl = sl; have_worst = 1; }
            fmpq_clear(sg.lo); fmpq_clear(sg.hi);
        } else if (fmpq_cmp(w, lim) < 0) {
            ok = 0;
            arb_sub(x, S, u, PREC);
            wt1 = qd(sg.lo); wt2 = qd(sg.hi); wsl = arb_lo_d(x);
        } else {
            fmpq_add(m, sg.lo, sg.hi); fmpq_div_2exp(m, m, 1);
            if (top + 2 > cap) { cap *= 2; st = realloc(st, cap * sizeof(seg)); }
            fmpq_init(st[top].lo); fmpq_init(st[top].hi); fmpq_set(st[top].lo, m); fmpq_set(st[top].hi, sg.hi); top++;
            fmpq_init(st[top].lo); fmpq_init(st[top].hi); fmpq_set(st[top].lo, sg.lo); fmpq_set(st[top].hi, m); top++;
            fmpq_clear(sg.lo); fmpq_clear(sg.hi);
        }
        if (evals % 200 == 0)
            fprintf(stderr, "  %s: %ld evaluations, %ld accepted, %ld pending, at t = %.5f, %.0f s\n", C->name, evals, accepted, top,
                    fmpq_get_d(st[top > 0 ? top - 1 : 0].lo), wall_seconds() - t0);
    }
    arb_t bound, bpd;
    arb_init(bound); arb_init(bpd);
    arb_mul_ui(x, S, C->K, PREC);
    arb_sub(bound, El, x, PREC);
    arb_div_ui(bpd, bound, p, PREC);
    /* the bound passes only if the subdivision is complete and E lambda, the bound and every number
     * written below are finite */
    int done = ok && top == 0 && arb_is_finite(El) && arb_is_finite(bpd);
    done = done && isfinite(arb_hi_d(D.lmax)) && isfinite(arb_lo_d(El)) && isfinite(arb_hi_d(El)) && isfinite(Sd)
           && isfinite(arb_hi_d(tail)) && isfinite(arb_lo_d(bound)) && isfinite(arb_lo_d(bpd));
    if (p == 15) {
        arb_add_ui(x, bound, 1, PREC); arb_div_ui(x, x, 16, PREC);
        done = done && isfinite(arb_lo_d(x));
    }
    double secs = wall_seconds() - t0;
    fprintf(f, "%s\"%s\": {\"p\": %d, \"K\": %d, \"knots_file\": \"%s\", \"knot_spacing\": \"%s\", \"knots\": %d, "
               "\"lambda_max_upper\": %.17g, \"mean_lambda\": ", first ? "" : ",\n", C->name, p, C->K, C->knots, D.hstr, D.n + 1,
            arb_hi_d(D.lmax));
    json_interval(f, El);
    fprintf(f, ", \"float_sup_W\": %.17g, \"float_argsup\": %.17g, \"sup_W_certified_upper\": %.17g, \"T\": %d, \"tail_upper\": %.17g, "
               "\"intervals_accepted\": %ld, \"evaluations\": %ld, \"min_interval_width\": %.17g, \"least_slack\": [%.17g, %.17g, %.17g], "
               "\"lower_bound_total\": %.17g, \"lower_bound_per_dim\": %.17g, \"ok\": %s, \"seconds\": %.3f",
            bv, bt, Sd, C->T, arb_hi_d(tail), accepted, evals, min_width, wt1, wt2, wsl, arb_lo_d(bound), arb_lo_d(bpd),
            done ? "true" : "false", secs);
    if (p == 15) {                                  /* Flury's projection: (p - 15) plus the bound in R^15, here p = 16 */
        arb_add_ui(x, bound, 1, PREC); arb_div_ui(x, x, 16, PREC);
        fprintf(f, ", \"lower_bound_per_dim_p16_by_projection\": %.17g", arb_lo_d(x));
    }
    fprintf(f, "}");
    fprintf(stderr, "%s: S %.17g, lower bound per dim %.10f, %ld intervals, ok %d, %.0f s\n", C->name, Sd, arb_lo_d(bpd), accepted, done, secs);
    return done;
}

int main(int argc, char **argv)
{
    const char *out = NULL, *root = ".";
    int sel[4] = {0, 0, 0, 0}, nsel = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--root") && i + 1 < argc) root = argv[++i];
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else {
            int found = 0;
            for (int c = 0; c < 4; c++) if (!strcmp(argv[i], CASES[c].name)) { sel[c] = 1; found = 1; nsel++; }
            if (!found) { fprintf(stderr, "unknown case %s\n", argv[i]); return 2; }
        }
    }
    if (!out || !nsel) { fprintf(stderr, "usage: cap_dual_certified CASE... [--root DIR] [--prec P] --out F\n"); return 2; }
    init_g15();
    double w0 = wall_seconds();
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "{\n");
    int all = 1, first = 1;
    for (int c = 0; c < 4; c++)
        if (sel[c]) { all &= run_case(f, CASES + c, root, first); first = 0; }
    double wall = wall_seconds() - w0;
    fprintf(f, ",\n\"arb_precision_bits\": %ld,\n\"all_checks_pass\": %s,\n\"seconds\": %.3f,\n", (long) PREC, all ? "true" : "false", wall);
    json_environment(f, argc, argv, PREC, 1, wall, cpu_seconds());
    fprintf(f, "\n}\n");
    fclose(f);
    fprintf(stderr, "%s\n", all ? "ALL OK" : "FAILED");
    return all ? 0 : 1;
}
