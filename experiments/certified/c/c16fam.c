/* Certified cubature for the C16 family distortion in Arb: see c16fam.h. Reduction to pieces,
 * integrand, Gauss-Legendre rule with a remainder bounded by Taylor series, rule for the band term,
 * refinement. */
#include "c16fam.h"
#include "nseries.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/fmpz.h>
#include <flint/arb_hypgeom.h>

#define PSI_T 7.0          /* band term may be dropped (with its bound) where r >= PSI_T */

static void arb_ui_sub(arb_t r, ulong c, const arb_t x, slong prec)
{
    arb_sub_ui(r, x, c, prec);
    arb_neg(r, r);
}

static void arb_add_d(arb_t r, const arb_t x, double c, slong prec)
{
    arb_t t;
    arb_init(t);
    arb_set_d(t, c);
    arb_add(r, x, t, prec);
    arb_clear(t);
}

static void arb_mul_d(arb_t r, const arb_t x, double c, slong prec)
{
    arb_t t;
    arb_init(t);
    arb_set_d(t, c);
    arb_mul(r, x, t, prec);
    arb_clear(t);
}

static const char *KNAME[K_NUM] = {"0", "m", "M", "klo", "khi", "klo-m", "klo-M", "khi-m", "khi-M",
                                   "a", "b", "b2a2", "dk", "r2i"};

void C_D(arb_t r, slong prec)
{
    arb_const_pi(r, prec);
    arb_sqr(r, r, prec);
    arb_mul_2exp_si(r, r, 1);
    arb_ui_div(r, 9, r, prec);
}

/* ------------------------------------------------------------------ parameters and pieces */
#define NBP 5
static const int BP[NBP] = {K_m, K_klo_m, K_klo_M, K_khi_m, K_khi_M};

static int sym_order(int s1, int s2)
{
    return (s1 == K_klo_m && s2 == K_khi_m) || (s1 == K_klo_M && s2 == K_khi_M) ||
           (s1 == K_klo && s2 == K_khi);
}

/* Breakpoints bp[0..nbp-1] strictly inside (lo_end, hi_end), sorted; pos[] relative to the sorted
 * list (-1 below, ninside above). Returns 1 if undecidable. */
static int ordered_breakpoints(int *inside, int *ninside, int *pos, const params_t P,
                               const int *bp, int nbp, int lo_end, int hi_end)
{
    int below[NBP], above[NBP], in[NBP], k = 0;
    for (int i = 0; i < nbp; i++) {
        const arb_struct *v = P->c[bp[i]];
        below[i] = arb_le(v, P->c[lo_end]);
        above[i] = !below[i] && arb_ge(v, P->c[hi_end]);
        in[i] = !below[i] && !above[i] && arb_gt(v, P->c[lo_end]) && arb_lt(v, P->c[hi_end]);
        if (!below[i] && !above[i] && !in[i])
            return 1;
        if (in[i])
            inside[k++] = i;
    }
    /* sort by (lo, hi) */
    for (int i = 1; i < k; i++)
        for (int j = i; j > 0; j--) {
            const arb_struct *u = P->c[bp[inside[j - 1]]], *v = P->c[bp[inside[j]]];
            double ul = arb_lo_d(u), vl = arb_lo_d(v);
            if (ul > vl || (ul == vl && arb_hi_d(u) > arb_hi_d(v))) {
                int t = inside[j - 1];
                inside[j - 1] = inside[j];
                inside[j] = t;
            }
        }
    for (int i = 0; i + 1 < k; i++) {
        int s1 = bp[inside[i]], s2 = bp[inside[i + 1]];
        if (!(arb_lt(P->c[s1], P->c[s2]) || sym_order(s1, s2)))
            return 1;
    }
    for (int i = 0; i < nbp; i++) {
        if (below[i])
            pos[i] = -1;
        else if (above[i])
            pos[i] = k;
        else
            for (int j = 0; j < k; j++)
                if (inside[j] == i)
                    pos[i] = j;
    }
    *ninside = k;
    return 0;
}

static int bp_index(int K)
{
    for (int i = 0; i < NBP; i++)
        if (BP[i] == K)
            return i;
    abort();
}

/* kappa-slabs of [1/sqrt2, sqrt2] for the aligned family */
static int make_pieces_aligned(params_t P)
{
    static const int ABP[2] = {K_klo, K_khi};
    int inside[2], ninside, pos[2];
    if (ordered_breakpoints(inside, &ninside, pos, P, ABP, 2, K_r2i, K_M))
        return 1;
    int names[4], nn = 0;
    names[nn++] = K_r2i;
    for (int j = 0; j < ninside; j++)
        names[nn++] = ABP[inside[j]];
    names[nn++] = K_M;
    P->npieces = 0;
    for (int i = 0; i < nn - 1; i++) {
        piece_t p = {'P', K_ZERO, K_ZERO, 0, 0, names[i], 0, names[i + 1]};
        if (pos[0] >= i) p.reg = 'A';
        else if (pos[1] >= i) p.reg = 'B';
        P->pieces[P->npieces++] = p;
    }
    return 0;
}

static int make_pieces(params_t P)
{
    int inside[NBP], ninside, pos[NBP];
    if (ordered_breakpoints(inside, &ninside, pos, P, BP, NBP, K_ZERO, K_M))
        return 1;
    int names[NBP + 2], nn = 0;
    names[nn++] = K_ZERO;
    for (int j = 0; j < ninside; j++)
        names[nn++] = BP[inside[j]];
    names[nn++] = K_M;
    P->npieces = 0;
    for (int i = 0; i < nn - 1; i++) {
#define BELOW(K) (pos[bp_index(K)] >= i)
        int low_m = BELOW(K_m);
        int A_exists = BELOW(K_klo_m);
        int klo_inside = !BELOW(K_klo_M);
        int khi_inside = !BELOW(K_khi_M);
        int khi_above = BELOW(K_khi_m);
#undef BELOW
        piece_t base = {0, names[i], names[i + 1], low_m, 0, K_m, 0, K_M};
        if (A_exists) {
            piece_t p = base;
            p.reg = 'A';
            if (klo_inside) { p.kB_c = 1; p.kB = K_klo; }
            P->pieces[P->npieces++] = p;
        }
        if (khi_above && klo_inside) {
            piece_t p = base;
            p.reg = 'B';
            if (A_exists) { p.kA_c = 1; p.kA = K_klo; }
            if (khi_inside) { p.kB_c = 1; p.kB = K_khi; }
            P->pieces[P->npieces++] = p;
        }
        if (khi_inside) {
            piece_t p = base;
            p.reg = 'P';
            if (khi_above) { p.kA_c = 1; p.kA = K_khi; }
            P->pieces[P->npieces++] = p;
        }
    }
    return 0;
}

void piece_name(char *buf, size_t len, const piece_t *pz)
{
    if (pz->sa == K_ZERO && pz->sb == K_ZERO) {      /* aligned family */
        snprintf(buf, len, "{'reg': '%c', 'kA': '%s', 'kB': '%s'}", pz->reg,
                 pz->kA == K_M ? "r2" : KNAME[pz->kA], pz->kB == K_M ? "r2" : KNAME[pz->kB]);
        return;
    }
    snprintf(buf, len, "{'reg': '%c', 'sa': '%s', 'sb': '%s', 'low': '%s', 'kA': ('%c', '%s'), 'kB': ('%c', '%s')}",
             pz->reg, KNAME[pz->sa], KNAME[pz->sb], pz->low_m ? "m" : "sig",
             pz->kA_c ? 'c' : 's', KNAME[pz->kA], pz->kB_c ? 'c' : 's', KNAME[pz->kB]);
}

int params_init(params_t P, const arb_t a, const arb_t beta, slong prec)
{
    return params_init_family(P, a, beta, FAM_C16, prec);
}

int params_init_family(params_t P, const arb_t a, const arb_t beta, int family, slong prec)
{
    slong p = prec;
    P->family = family;
    arb_t q, t;
    P->prec = prec;
    P->ni = 1;
    for (int k = 0; k < K_NUM; k++) {
        arb_init(P->c[k]);
        arb_poly_init(P->cs + k);
    }
    arb_init(q); arb_init(t);
    if (!arb_is_positive(a) || !arb_is_positive(beta)) {
        fprintf(stderr, "a and beta must be positive\n");
        abort();
    }
    arb_one(t);
    if (arb_ge(beta, t))
        P->orient = 1;
    else if (arb_le(beta, t))
        P->orient = -1;
    else {
        arb_clear(q); arb_clear(t);
        return 1;                                   /* beta straddles 1 */
    }
    arb_set(P->c[K_a], a);
    arb_mul(P->c[K_b], a, beta, p);
    if (P->orient > 0) {
        arb_sub_ui(q, beta, 1, p);                  /* q = beta - 1 */
        arb_inv(P->c[K_klo], beta, p);
        arb_set(P->c[K_khi], beta);
        arb_add_ui(t, q, 2, p);
        arb_mul(P->c[K_dk], q, t, p);
        arb_div(P->c[K_dk], P->c[K_dk], beta, p);   /* q (q + 2) / beta */
        arb_sqr(P->c[K_b2a2], a, p);
        arb_mul(P->c[K_b2a2], P->c[K_b2a2], q, p);
        arb_mul(P->c[K_b2a2], P->c[K_b2a2], t, p);  /* a^2 q (q + 2) */
    } else {
        arb_ui_sub(q, 1, beta, p);                  /* p = 1 - beta */
        arb_set(P->c[K_klo], beta);
        arb_inv(P->c[K_khi], beta, p);
        arb_ui_sub(t, 2, q, p);
        arb_mul(P->c[K_dk], q, t, p);
        arb_div(P->c[K_dk], P->c[K_dk], beta, p);   /* p (2 - p) / beta */
        arb_sqr(P->c[K_b2a2], a, p);
        arb_mul(P->c[K_b2a2], P->c[K_b2a2], q, p);
        arb_mul(P->c[K_b2a2], P->c[K_b2a2], t, p);  /* a^2 p (2 - p) */
    }
    arb_zero(P->c[K_ZERO]);
    arb_sqrt_ui(P->c[K_M], 2, p);                   /* M = sqrt 2 */
    arb_mul_2exp_si(P->c[K_m], P->c[K_M], -2);      /* m = sqrt2 / 4 */
    arb_sub(P->c[K_klo_m], P->c[K_klo], P->c[K_m], p);
    arb_sub(P->c[K_klo_M], P->c[K_klo], P->c[K_M], p);
    arb_sub(P->c[K_khi_m], P->c[K_khi], P->c[K_m], p);
    arb_sub(P->c[K_khi_M], P->c[K_khi], P->c[K_M], p);
    arb_inv(P->c[K_r2i], P->c[K_M], p);             /* 1 / sqrt 2 */
    arb_clear(q); arb_clear(t);
    for (int k = 0; k < K_NUM; k++)
        arb_poly_set_arb(P->cs + k, P->c[k]);
    return family == FAM_ALIGNED ? make_pieces_aligned(P) : make_pieces(P);
}

int params_init_series(params_t P, const arb_poly_t a, const arb_poly_t beta, slong ni, int family, slong prec)
{
    tsctx_t C;
    C->n = ni; C->prec = prec;
    arb_t a0, b0;
    arb_init(a0); arb_init(b0);
    arb_poly_get_coeff_arb(a0, a, 0);
    arb_poly_get_coeff_arb(b0, beta, 0);
    int amb = params_init_family(P, a0, b0, family, prec);   /* base values, orientation, pieces */
    arb_clear(a0); arb_clear(b0);
    if (amb) return 1;
    P->ni = ni;
    ts_t q, t, one;
    ts_init(q); ts_init(t); ts_init(one);
    ts_set_si(one, 1);
    arb_poly_struct *cs = P->cs;
    arb_poly_set(cs + K_a, a); arb_poly_truncate(cs + K_a, ni);
    ts_mul(cs + K_b, a, beta, C);
    if (P->orient > 0) {
        ts_add_si(q, beta, -1, C);                  /* q = beta - 1 */
        ts_div(cs + K_klo, one, beta, C);
        arb_poly_set(cs + K_khi, beta); arb_poly_truncate(cs + K_khi, ni);
        ts_add_si(t, q, 2, C);
    } else {
        ts_si_sub(q, 1, beta, C);                   /* p = 1 - beta */
        arb_poly_set(cs + K_klo, beta); arb_poly_truncate(cs + K_klo, ni);
        ts_div(cs + K_khi, one, beta, C);
        ts_si_sub(t, 2, q, C);
    }
    ts_mul(cs + K_dk, q, t, C);
    ts_div(cs + K_dk, cs + K_dk, beta, C);          /* q (q + 2) / beta  or  p (2 - p) / beta */
    ts_sqr(cs + K_b2a2, a, C);
    ts_mul(cs + K_b2a2, cs + K_b2a2, q, C);
    ts_mul(cs + K_b2a2, cs + K_b2a2, t, C);         /* a^2 q (q + 2)  or  a^2 p (2 - p) */
    ts_sub(cs + K_klo_m, cs + K_klo, cs + K_m, C);
    ts_sub(cs + K_klo_M, cs + K_klo, cs + K_M, C);
    ts_sub(cs + K_khi_m, cs + K_khi, cs + K_m, C);
    ts_sub(cs + K_khi_M, cs + K_khi, cs + K_M, C);
    ts_clear(q); ts_clear(t); ts_clear(one);
    return 0;
}

void params_init_single(params_t P, const arb_t r, char which, slong prec)
{
    P->prec = prec;
    P->family = FAM_C16;
    P->orient = 1;
    for (int k = 0; k < K_NUM; k++)
        arb_init(P->c[k]);
    arb_set(P->c[K_a], r);
    arb_set(P->c[K_b], r);
    arb_zero(P->c[K_ZERO]);
    arb_sqrt_ui(P->c[K_M], 2, prec);
    arb_mul_2exp_si(P->c[K_m], P->c[K_M], -2);
    piece_t p1 = {which, K_ZERO, K_m, 1, 0, K_m, 0, K_M};
    piece_t p2 = {which, K_m, K_M, 0, 0, K_m, 0, K_M};
    P->npieces = 2;
    P->pieces[0] = p1;
    P->pieces[1] = p2;
    P->ni = 1;
    for (int k = 0; k < K_NUM; k++) {
        arb_poly_init(P->cs + k);
        arb_poly_set_arb(P->cs + k, P->c[k]);
    }
}

void params_clear(params_t P)
{
    for (int k = 0; k < K_NUM; k++) {
        arb_clear(P->c[k]);
        arb_poly_clear(P->cs + k);
    }
}

/* ------------------------------------------------------------------ integrand */
/* name + '-m' and name + '-M' for C in {klo, khi} */
static int minus_m(int C) { return C == K_klo ? K_klo_m : K_khi_m; }
static int minus_M(int C) { return C == K_klo ? K_klo_M : K_khi_M; }

/* ------------------------------------------------------------------ integrand instances */
/* One-level series: the variable is a cube coordinate (inner = 0: parameters are numbers, the
 * constants are numbers) or the parameter direction (inner = 1: cube coordinates are numbers, the
 * constants are series of length n in that direction). */
typedef struct { tsctx_t t; int inner; } evts;

static void ts_const(ts_t r, const params_struct *P, int K, const evts *C)
{
    if (C->inner) { arb_poly_set(r, P->cs + K); arb_poly_truncate(r, C->t->n); }
    else ts_set_arb(r, P->c[K]);
}

#define NT ts_t
#define NTS ts_struct
#define EV evts
#define FN(name) name##_ts
#define N_INIT(x) ts_init(x)
#define N_CLEAR(x) ts_clear(x)
#define N_SET(r, x) ts_set(r, x)
#define N_ADD(r, x, y) ts_add(r, x, y, C->t)
#define N_SUB(r, x, y) ts_sub(r, x, y, C->t)
#define N_NEG(r, x) ts_neg(r, x)
#define N_MUL(r, x, y) ts_mul(r, x, y, C->t)
#define N_SQR(r, x) ts_sqr(r, x, C->t)
#define N_DIV(r, x, y) ts_div(r, x, y, C->t)
#define N_SQRT(r, x) ts_sqrt(r, x, C->t)
#define N_PSI(r, x) ts_psi(r, x, C->t)
#define N_PT(r, x) ts_pt(r, x, C->t)
#define N_MT(r, x) ts_mt(r, x, C->t)
#define N_ADD_SI(r, x, v) ts_add_si(r, x, v, C->t)
#define N_SI_SUB(r, v, x) ts_si_sub(r, v, x, C->t)
#define N_MUL_SI(r, x, v) ts_mul_si(r, x, v, C->t)
#define N_ADD_D(r, x, v) do { arb_t _d; arb_init(_d); arb_set_d(_d, v); ts_add_arb(r, x, _d, C->t); arb_clear(_d); } while (0)
#define N_SET_D(r, v) do { arb_t _d; arb_init(_d); arb_set_d(_d, v); ts_set_arb(r, _d); arb_clear(_d); } while (0)
#define N_CONST(r, K) ts_const(r, P, K, C)
#define N_ADDC(r, x, K) do { if (C->inner) { ts_t _c; ts_init(_c); ts_const(_c, P, K, C); ts_add(r, x, _c, C->t); ts_clear(_c); } \
                             else ts_add_arb(r, x, P->c[K], C->t); } while (0)
#define N_MULC(r, x, K) do { if (C->inner) { ts_t _c; ts_init(_c); ts_const(_c, P, K, C); ts_mul(r, x, _c, C->t); ts_clear(_c); } \
                             else ts_mul_arb(r, x, P->c[K], C->t); } while (0)
#define N_DIVC(r, x, K) do { if (C->inner) { ts_t _c; ts_init(_c); ts_const(_c, P, K, C); ts_div(r, x, _c, C->t); ts_clear(_c); } \
                             else ts_div_arb(r, x, P->c[K], C->t); } while (0)
#define N_CSUB(r, K, x) do { if (C->inner) { ts_t _c; ts_init(_c); ts_const(_c, P, K, C); ts_sub(r, _c, x, C->t); ts_clear(_c); } \
                             else ts_arb_sub(r, P->c[K], x, C->t); } while (0)
#include "c16fam_eval.h"
#undef NT
#undef NTS
#undef EV
#undef FN
#undef N_INIT
#undef N_CLEAR
#undef N_SET
#undef N_ADD
#undef N_SUB
#undef N_NEG
#undef N_MUL
#undef N_SQR
#undef N_DIV
#undef N_SQRT
#undef N_PSI
#undef N_PT
#undef N_MT
#undef N_ADD_SI
#undef N_SI_SUB
#undef N_MUL_SI
#undef N_ADD_D
#undef N_SET_D
#undef N_CONST
#undef N_ADDC
#undef N_MULC
#undef N_DIVC
#undef N_CSUB

/* Nested series: outer variable a cube coordinate, inner variable the parameter direction. */
typedef struct { nsctx_struct *n; } evns;

#define NT ns_t
#define NTS ns_struct
#define EV evns
#define FN(name) name##_ns
#define N_INIT(x) ns_init(x, C->n)
#define N_CLEAR(x) ns_clear(x, C->n)
#define N_SET(r, x) ns_set(r, x, C->n)
#define N_ADD(r, x, y) ns_add(r, x, y, C->n)
#define N_SUB(r, x, y) ns_sub(r, x, y, C->n)
#define N_NEG(r, x) ns_neg(r, x, C->n)
#define N_MUL(r, x, y) ns_mul(r, x, y, C->n)
#define N_SQR(r, x) ns_sqr(r, x, C->n)
#define N_DIV(r, x, y) ns_div(r, x, y, C->n)
#define N_SQRT(r, x) ns_sqrt(r, x, C->n)
#define N_PSI(r, x) ns_psi(r, x, C->n)
#define N_PT(r, x) ns_pt(r, x, C->n)
#define N_MT(r, x) ns_mt(r, x, C->n)
#define N_ADD_SI(r, x, v) ns_add_si(r, x, v, C->n)
#define N_SI_SUB(r, v, x) ns_si_sub(r, v, x, C->n)
#define N_MUL_SI(r, x, v) ns_mul_si(r, x, v, C->n)
#define N_ADD_D(r, x, v) do { ns_t _c; ns_init(_c, C->n); arb_t _d; arb_init(_d); arb_set_d(_d, v); ns_set_arb(_c, _d, C->n); \
                              ns_add(r, x, _c, C->n); arb_clear(_d); ns_clear(_c, C->n); } while (0)
#define N_SET_D(r, v) do { arb_t _d; arb_init(_d); arb_set_d(_d, v); ns_set_arb(r, _d, C->n); arb_clear(_d); } while (0)
#define N_CONST(r, K) ns_set_inner(r, P->cs + (K), C->n)
#define N_ADDC(r, x, K) do { ns_t _c; ns_init(_c, C->n); N_CONST(_c, K); ns_add(r, x, _c, C->n); ns_clear(_c, C->n); } while (0)
#define N_MULC(r, x, K) do { ns_t _c; ns_init(_c, C->n); N_CONST(_c, K); ns_mul(r, x, _c, C->n); ns_clear(_c, C->n); } while (0)
#define N_DIVC(r, x, K) do { ns_t _c; ns_init(_c, C->n); N_CONST(_c, K); ns_div(r, x, _c, C->n); ns_clear(_c, C->n); } while (0)
#define N_CSUB(r, K, x) do { ns_t _c; ns_init(_c, C->n); N_CONST(_c, K); ns_sub(r, _c, x, C->n); ns_clear(_c, C->n); } while (0)
#include "c16fam_eval.h"
#undef NT
#undef NTS
#undef EV
#undef FN

/* ------------------------------------------------------------------ outputs */
static int out_coeff(int out)
{
    if (out == OUT_H) return 2;
    if (out >= OUT_T0 && out <= OUT_T3) return out - OUT_T0;
    return 0;
}

/* ------------------------------------------------------------------ band term */
static void box_ts(ts_t X, double lo, double hi, slong prec)
{
    arb_t t;
    arf_t l, h;
    arb_init(t); arf_init(l); arf_init(h);
    arf_set_d(l, lo);
    arf_set_d(h, hi);
    arb_set_interval_arf(t, l, h, prec);
    ts_set_arb(X, t);
    arb_clear(t); arf_clear(l); arf_clear(h);
}

/* lower bound *rlo of r = R_A / zeta over the box (rounded down) and whether zeta reaches 0; base
 * values of the parameters. Returns 1 if the geometry is not enclosed on the box (a marked operation,
 * 2 h not finite and positive, zeta not finite or negative throughout; zeta may contain zero): then
 * *touch and *rlo have no meaning and the box is to be bisected. */
static int band_info(double *rlo_out, int *touch, const piece_t *pz, const double *lo, const double *hi,
                     const params_t P)
{
    evts C = {{{1, P->prec}}, 0};
    geom_t_ts g;
    ts_t X, Y, Z, RA;
    arb_t ra, ze;
    arf_t num, den, q;
    geom_init_ts(&g, &C); ts_init(X); ts_init(Y); ts_init(Z); ts_init(RA);
    arb_init(ra); arb_init(ze); arf_init(num); arf_init(den); arf_init(q);
    box_ts(X, lo[0], hi[0], P->prec);
    box_ts(Y, lo[1], hi[1], P->prec);
    box_ts(Z, lo[2], hi[2], P->prec);
    cert_fail_reset();
    geom_ts(&g, pz, X, Y, Z, P, &C);
    ts_mul_si(RA, g.h, 2, C.t);
    ts_coeff(ra, RA, 0);                            /* 2 h */
    ts_coeff(ze, g.zeta, 0);
    int bad = cert_fail_seen() || !arb_is_finite(ra) || !arb_is_positive(ra) || !arb_is_finite(ze) || arb_is_negative(ze);
    double rlo = 0.0;
    *touch = 0;
    if (!bad) {
        arb_div(ra, P->c[K_a], ra, P->prec);        /* R_A = a / (2 h), the divisor is positive */
        *touch = arb_lo_d(ze) <= 0;
        arb_get_lbound_arf(num, ra, 53);
        arb_get_ubound_arf(den, ze, 53);
        if (arf_cmp_d(den, 1e-300) < 0)
            arf_set_d(den, 1e-300);
        if (arb_is_finite(ra) && arf_sgn(num) > 0) {
            arf_div(q, num, den, 53, ARF_RND_FLOOR);
            rlo = arf_get_d(q, ARF_RND_FLOOR);
            if (!isfinite(rlo)) rlo = 0.0;          /* no lower bound that can be used */
        }
    }
    *rlo_out = rlo;
    geom_clear_ts(&g, &C); ts_clear(X); ts_clear(Y); ts_clear(Z); ts_clear(RA);
    arb_clear(ra); arb_clear(ze); arf_clear(num); arf_clear(den); arf_clear(q);
    return bad;
}

/* Series (length ni <= 4) of omega(q) = q Psi(1/q) for an inner series q with 0 < q <= 1/rlo,
 * rlo >= 7. With r = 1/q >= rlo:
 *   omega = Psi(r)/r in [0, Psi(rlo)/rlo],     omega' = M(r) in [0, M(rlo)],
 *   omega''/2 = r^6 e^{-r^2/2}/4 in [0, rlo^6 e^{-rlo^2/2}/4],
 *   omega^(3)/6 = e^{-r^2/2} r^7 (r^2 - 6)/12 in [0, rlo^9 e^{-rlo^2/2}/12]
 * (all decreasing in r for r >= 7), composed with q by FLINT's series composition. */
static void omega_series(arb_poly_t res, const arb_poly_t q, double rlo, slong n, slong prec)
{
    if (n > 4) { fprintf(stderr, "omega series beyond order 3\n"); abort(); }
    arb_t R, e, r6, v, z;
    arb_init(R); arb_init(e); arb_init(r6); arb_init(v); arb_init(z);
    arb_set_d(R, rlo);
    arb_sqr(e, R, prec); arb_mul_2exp_si(e, e, -1); arb_neg(e, e); arb_exp(e, e, prec);
    arb_pow_ui(r6, R, 6, prec);
    arb_poly_t W, Q;
    arb_poly_init(W); arb_poly_init(Q);
    arf_t hi;
    arf_init(hi);
    for (int j = 0; j < 4; j++) {
        if (j == 0) { cf_psi(v, R, prec); arb_div(v, v, R, prec); }
        else if (j == 1) cf_mt(v, R, prec);
        else if (j == 2) { arb_mul(v, r6, e, prec); arb_mul_2exp_si(v, v, -2); }
        else { arb_pow_ui(v, R, 9, prec); arb_mul(v, v, e, prec); arb_div_ui(v, v, 12, prec); }
        arb_get_ubound_arf(hi, v, prec);
        arb_zero(z);
        arb_set_interval_arf(v, arb_midref(z), hi, prec);   /* [0, upper bound] */
        arb_poly_set_coeff_arb(W, j, v);
    }
    arb_poly_set(Q, q);
    arb_poly_set_coeff_si(Q, 0, 0);
    arb_poly_compose_series(res, W, Q, n, prec);
    arf_clear(hi);
    arb_poly_clear(W); arb_poly_clear(Q);
    arb_clear(R); arb_clear(e); arb_clear(r6); arb_clear(v); arb_clear(z);
}

/* sup over the box of |dropped band term| for each output (rlo >= PSI_T); upper bounds. Returns 1 if a
 * bound is not certified (a marked operation, or a bound that is not finite): then the term may not
 * be dropped. */
static int neg_bound(double *nb, const piece_t *pz, const double *lo, const double *hi,
                     const params_t P, const certify_opts *o, double rlo)
{
    slong prec = P->prec;
    evts C = {{{1, prec}}, 0};
    geom_t_ts g;
    ts_t X, Y, Z;
    arb_t R, psi, pt, mt, h, wj, kap, zeta, v, t;
    geom_init_ts(&g, &C); ts_init(X); ts_init(Y); ts_init(Z);
    arb_init(R); arb_init(psi); arb_init(pt); arb_init(mt); arb_init(h); arb_init(wj);
    arb_init(kap); arb_init(zeta); arb_init(v); arb_init(t);
    box_ts(X, lo[0], hi[0], prec);
    box_ts(Y, lo[1], hi[1], prec);
    box_ts(Z, lo[2], hi[2], prec);
    int bad = 0;
    cert_fail_reset();                              /* read after the last coefficient is taken */
    geom_ts(&g, pz, X, Y, Z, P, &C);
    ts_coeff(h, g.h, 0); ts_coeff(wj, g.wj, 0); ts_coeff(kap, g.kap, 0); ts_coeff(zeta, g.zeta, 0);
    arb_set_d(R, rlo);
    cf_psi(psi, R, prec);
    cf_pt(pt, R, prec);
    cf_mt(mt, R, prec);
    for (int q = 0; q < o->nouts; q++) {
        int out = o->outs[q];
        if (out == OUT_D) {                         /* h (b^2 - a^2) zeta Psi 2 / a wj */
            arb_mul(v, h, P->c[K_b2a2], prec);
            arb_mul(v, v, zeta, prec);
            arb_mul(v, v, psi, prec);
            arb_mul_2exp_si(v, v, 1);
            arb_div(v, v, P->c[K_a], prec);
            arb_mul(v, v, wj, prec);
        } else if (out == OUT_DA) {                 /* (a P + h M) 2 wj */
            arb_mul(v, P->c[K_a], pt, prec);
            arb_mul(t, h, mt, prec);
            arb_add(v, v, t, prec);
            arb_mul_2exp_si(v, v, 1);
            arb_mul(v, v, wj, prec);
        } else if (out == OUT_DB) {                 /* (h kappa M + b P) 2 wj */
            arb_mul(v, h, kap, prec);
            arb_mul(v, v, mt, prec);
            arb_mul(t, P->c[K_b], pt, prec);
            arb_add(v, v, t, prec);
            arb_mul_2exp_si(v, v, 1);
            arb_mul(v, v, wj, prec);
        } else {
            /* H, Tk: inner coefficient k of (2 h (b^2 - a^2) / a) R_A omega(zeta / R_A) wj, with
             * the inner series over the box */
            evts Ci = {{{P->ni, prec}}, 1};
            geom_t_ts gi;
            ts_t q2, RA, w, s;
            geom_init_ts(&gi, &Ci); ts_init(q2); ts_init(RA); ts_init(w); ts_init(s);
            geom_ts(&gi, pz, X, Y, Z, P, &Ci);
            ts_mul_si(RA, gi.h, 2, Ci.t);
            ts_const(s, P, K_a, &Ci);
            ts_div(RA, s, RA, Ci.t);                /* R_A */
            ts_div(q2, gi.zeta, RA, Ci.t);          /* q = zeta / R_A */
            omega_series(w, q2, rlo, P->ni, prec);
            ts_const(s, P, K_b2a2, &Ci);
            ts_mul(s, gi.h, s, Ci.t);
            ts_mul_si(s, s, 2, Ci.t);
            ts_const(q2, P, K_a, &Ci);
            ts_div(s, s, q2, Ci.t);
            ts_mul(s, s, RA, Ci.t);
            ts_mul(s, s, w, Ci.t);
            ts_mul(s, s, gi.wj, Ci.t);
            ts_coeff(v, s, out_coeff(out));
            geom_clear_ts(&gi, &Ci); ts_clear(q2); ts_clear(RA); ts_clear(w); ts_clear(s);
        }
        nb[q] = arb_is_finite(v) ? arb_abs_ub_d(v) : INFINITY;
        if (!isfinite(nb[q]) || nb[q] < 0) bad = 1;
    }
    if (cert_fail_seen()) bad = 1;
    geom_clear_ts(&g, &C); ts_clear(X); ts_clear(Y); ts_clear(Z);
    arb_clear(R); arb_clear(psi); arb_clear(pt); arb_clear(mt); arb_clear(h); arb_clear(wj);
    arb_clear(kap); arb_clear(zeta); arb_clear(v); arb_clear(t);
    return bad;
}

/* direction towards the face zeta = 0 of a band piece, or -1 if it has none */
static int flat_face_split(const piece_t *pz, const params_t P, const double *L)
{
    if (P->family == FAM_ALIGNED)
        return ((P->orient > 0 && pz->kA == K_klo) || (P->orient < 0 && pz->kB == K_khi)) ? 2 : -1;
    int kAklo = pz->kA_c && pz->kA == K_klo, kBkhi = pz->kB_c && pz->kB == K_khi;
    if (P->orient > 0) {
        if (kAklo) return 2;
        if (pz->sa == K_klo_m) return L[0] >= L[2] ? 0 : 2;
    } else {
        if (kBkhi && !pz->kA_c && pz->sb == K_khi_m) return L[0] >= L[2] ? 0 : 2;
        if (kBkhi) return 2;
        if (pz->sb == K_khi_M) return L[0] >= L[2] ? 0 : 2;
    }
    return -1;
}

/* ------------------------------------------------------------------ Gauss-Legendre rule */
typedef struct {
    int n;
    arb_struct *x, *w;           /* nodes and weights on [-1, 1] */
    arb_t ecoef;                 /* (n!)^4 / ((2n + 1) ((2n)!)^2) */
} glrule;

static void glrule_init(glrule *g, int n, slong prec)
{
    g->n = n;
    g->x = _arb_vec_init(n);
    g->w = _arb_vec_init(n);
    for (int k = 0; k < n; k++)
        arb_hypgeom_legendre_p_ui_root(g->x + k, g->w + k, n, k, prec);
    fmpz_t f, num, den;
    fmpz_init(f); fmpz_init(num); fmpz_init(den);
    fmpz_fac_ui(f, n);
    fmpz_pow_ui(num, f, 4);
    fmpz_fac_ui(f, 2 * n);
    fmpz_mul(den, f, f);
    fmpz_mul_ui(den, den, 2 * n + 1);
    arb_init(g->ecoef);
    arb_fmpz_div_fmpz(g->ecoef, num, den, prec);
    fmpz_clear(f); fmpz_clear(num); fmpz_clear(den);
}

static void glrule_clear(glrule *g)
{
    _arb_vec_clear(g->x, g->n);
    _arb_vec_clear(g->w, g->n);
    arb_clear(g->ecoef);
}

/* rule value of each output on the box (balls); the integrand is a series of length ni in the
 * parameter direction (a number when ni = 1), of which the output's coefficient is taken */
static void gl_sum(arb_struct *sums, const piece_t *pz, const double *lo, const double *hi,
                   const params_t P, const glrule *rule, const certify_opts *o, int full)
{
    int n = rule->n;
    slong prec = P->prec;
    evts C = {{{P->ni, prec}}, P->ni > 1};
    arb_struct *nodes[3], *wts[3];
    arb_t half, t, W;
    arb_init(half); arb_init(t); arb_init(W);
    for (int d = 0; d < 3; d++) {
        nodes[d] = _arb_vec_init(n);
        wts[d] = _arb_vec_init(n);
        arb_set_d(half, hi[d] - lo[d]);             /* exact: dyadic box edges */
        arb_mul_2exp_si(half, half, -1);
        for (int k = 0; k < n; k++) {
            arb_add_ui(t, rule->x + k, 1, prec);
            arb_mul(t, t, half, prec);
            arb_set_d(nodes[d] + k, lo[d]);
            arb_add(nodes[d] + k, nodes[d] + k, t, prec);
            arb_mul(wts[d] + k, half, rule->w + k, prec);
        }
    }
    for (int q = 0; q < o->nouts; q++)
        arb_zero(sums + q);
    cert_fail_reset();
    ts_t X, Y, Z;
    ts_struct vals[OUT_NUM];
    int have[OUT_NUM];
    ts_init(X); ts_init(Y); ts_init(Z);
    for (int q = 0; q < OUT_NUM; q++)
        ts_init(vals + q);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++) {
                ts_set_arb(X, nodes[0] + i);
                ts_set_arb(Y, nodes[1] + j);
                ts_set_arb(Z, nodes[2] + k);
                integrand_ts(vals, have, pz, X, Y, Z, P, o->outs, o->nouts, full, &C);
                arb_mul(W, wts[0] + i, wts[1] + j, prec);
                arb_mul(W, W, wts[2] + k, prec);
                for (int q = 0; q < o->nouts; q++)
                    if (have[q]) {
                        ts_coeff(t, vals + q, out_coeff(o->outs[q]));
                        arb_addmul(sums + q, t, W, prec);
                    }
            }
    if (cert_fail_seen())                           /* an operation could not be certified at a node */
        for (int q = 0; q < o->nouts; q++) arb_indeterminate(sums + q);
    for (int d = 0; d < 3; d++) {
        _arb_vec_clear(nodes[d], n);
        _arb_vec_clear(wts[d], n);
    }
    ts_clear(X); ts_clear(Y); ts_clear(Z);
    for (int q = 0; q < OUT_NUM; q++)
        ts_clear(vals + q);
    arb_clear(half); arb_clear(t); arb_clear(W);
}

/* remainder bound of the tensor rule on the box: err[q][d], upper bounds; coefficient 2n in the
 * cube coordinate d (one-level series when ni = 1, nested series otherwise) */
static void gl_error(double err[OUT_NUM][3], const piece_t *pz, const double *lo, const double *hi,
                     const params_t P, const glrule *rule, const certify_opts *o, int full, nsctx_struct *nsc)
{
    int K = 2 * rule->n;
    slong prec = P->prec;
    int have[OUT_NUM];
    arb_t rng, ck, e, Ld;
    arf_t l, h;
    arb_poly_t inner;
    arb_init(rng); arb_init(ck); arb_init(e); arb_init(Ld); arf_init(l); arf_init(h);
    arb_poly_init(inner);
    evts Ct = {{{K + 1, prec}}, 0};
    evns Cn = {nsc};
    for (int d = 0; d < 3; d++) {
        if (P->ni == 1) {
            ts_t args[3];
            ts_struct vals[OUT_NUM];
            for (int dd = 0; dd < 3; dd++) ts_init(args[dd]);
            for (int q = 0; q < OUT_NUM; q++) ts_init(vals + q);
            for (int dd = 0; dd < 3; dd++) {
                arf_set_d(l, lo[dd]);
                arf_set_d(h, hi[dd]);
                arb_set_interval_arf(rng, l, h, prec);
                if (dd == d) ts_var(args[dd], rng, Ct.t);
                else ts_set_arb(args[dd], rng);
            }
            cert_fail_reset();
            integrand_ts(vals, have, pz, args[0], args[1], args[2], P, o->outs, o->nouts, full, &Ct);
            int failed = cert_fail_seen();          /* an operation could not be certified on the box */
            double others = 1.0;                     /* exact: products of dyadic lengths */
            for (int dd = 0; dd < 3; dd++)
                if (dd != d)
                    others *= hi[dd] - lo[dd];
            arb_set_d(Ld, hi[d] - lo[d]);
            arb_pow_ui(Ld, Ld, K + 1, prec);
            for (int q = 0; q < o->nouts; q++) {
                err[q][d] = 0.0;
                if (!have[q])
                    continue;
                ts_coeff(ck, vals + q, K);
                arb_get_abs_ubound_arf(h, ck, prec);
                arb_set_arf(e, h);
                arb_mul(e, e, rule->ecoef, prec);
                arb_mul(e, e, Ld, prec);
                arb_set_d(ck, others);
                arb_mul(e, e, ck, prec);
                err[q][d] = !failed && arb_is_finite(e) ? arb_hi_d(e) : INFINITY;
            }
            for (int dd = 0; dd < 3; dd++) ts_clear(args[dd]);
            for (int q = 0; q < OUT_NUM; q++) ts_clear(vals + q);
        } else {
            ns_t args[3];
            ns_struct vals[OUT_NUM];
            for (int dd = 0; dd < 3; dd++) ns_init(args[dd], nsc);
            for (int q = 0; q < OUT_NUM; q++) ns_init(vals + q, nsc);
            for (int dd = 0; dd < 3; dd++) {
                arf_set_d(l, lo[dd]);
                arf_set_d(h, hi[dd]);
                arb_set_interval_arf(rng, l, h, prec);
                if (dd == d) ns_var(args[dd], rng, nsc);
                else ns_set_arb(args[dd], rng, nsc);
            }
            cert_fail_reset();
            integrand_ns(vals, have, pz, args[0], args[1], args[2], P, o->outs, o->nouts, full, &Cn);
            arb_struct cks[OUT_NUM];
            for (int q = 0; q < o->nouts; q++) {
                arb_init(cks + q);
                if (!have[q]) continue;
                ns_coeff(inner, vals + q, K, nsc);  /* taking a coefficient can set the mark too */
                arb_poly_get_coeff_arb(cks + q, inner, out_coeff(o->outs[q]));
            }
            int failed = cert_fail_seen();          /* an operation could not be certified on the box */
            for (int q = 0; q < o->nouts; q++) {
                err[q][d] = 0.0;
                arb_set(ck, cks + q);
                arb_clear(cks + q);
                if (!have[q]) continue;
                if (failed || !arb_is_finite(ck)) { err[q][d] = INFINITY; continue; }
                arb_get_abs_ubound_arf(h, ck, prec);
                arb_set_arf(e, h);
                arb_set_d(Ld, hi[d] - lo[d]);
                arb_pow_ui(Ld, Ld, K + 1, prec);
                double others = 1.0;
                for (int dd = 0; dd < 3; dd++) if (dd != d) others *= hi[dd] - lo[dd];
                arb_mul(e, e, rule->ecoef, prec);
                arb_mul(e, e, Ld, prec);
                arb_set_d(ck, others);
                arb_mul(e, e, ck, prec);
                err[q][d] = arb_is_finite(e) ? arb_hi_d(e) : INFINITY;
            }
            for (int dd = 0; dd < 3; dd++) ns_clear(args[dd], nsc);
            for (int q = 0; q < OUT_NUM; q++) ns_clear(vals + q, nsc);
        }
    }
    (void) Cn;
    arb_poly_clear(inner);
    arb_clear(rng); arb_clear(ck); arb_clear(e); arb_clear(Ld); arf_clear(l); arf_clear(h);
}

/* ------------------------------------------------------------------ cubature */
void certify_result_init(certify_result *r)
{
    memset(r, 0, sizeof *r);
    for (int q = 0; q < OUT_NUM; q++)
        arb_init(r->F[q]);
}

void certify_result_clear(certify_result *r)
{
    for (int q = 0; q < OUT_NUM; q++)
        arb_clear(r->F[q]);
}

typedef struct { double lo[3], hi[3]; } box_t;

typedef struct { box_t *b; long n, cap; } boxlist;

static void push(boxlist *L, const box_t *b)
{
    if (L->n == L->cap) {
        L->cap = L->cap ? 2 * L->cap : 1024;
        L->b = realloc(L->b, L->cap * sizeof(box_t));
        if (!L->b) abort();
    }
    L->b[L->n++] = *b;
}

/* Every accepted box contributes [rule value] + [-E, E] (+ the dropped-term bound in 'neg'
 * mode); a box is accepted when E <= tol * vol / (number of pieces), else bisected. */
int certify(certify_result *res, const params_t P, const certify_opts *o)
{
    /* the initial grid must exist, and its cells must have lengths that are exact in binary */
    if (o->init < 1 || o->init > 4096 || (o->init & (o->init - 1))) { fprintf(stderr, "certify: the initial grid must be a power of two\n"); abort(); }
    if (!(o->tol > 0) || !isfinite(o->tol)) { fprintf(stderr, "certify: the tolerance must be positive and finite\n"); abort(); }
    slong prec = P->prec;
    nsctx_t nsc;
    if (P->ni > 1)
        nsctx_init(nsc, 2 * o->n + 1, P->ni, prec);
    glrule rule;
    glrule_init(&rule, o->n, prec);
    double V_tot = (double) P->npieces;
    arb_t S[OUT_NUM], E[OUT_NUM], t;
    double glw[OUT_NUM];
    arb_struct sums[OUT_NUM];
    for (int q = 0; q < OUT_NUM; q++) {
        arb_init(S[q]); arb_init(E[q]); arb_init(sums + q);
        glw[q] = 0.0;
    }
    arb_init(t);
    res->pieces = P->npieces;
    double t0 = wall_seconds();
    char name[512];
    for (int ip = 0; ip < P->npieces; ip++) {
        const piece_t *pz = P->pieces + ip;
        piece_name(name, sizeof name, pz);
        boxlist act = {0}, nxt = {0};
        for (int i = 0; i < o->init; i++)
            for (int j = 0; j < o->init; j++)
                for (int k = 0; k < o->init; k++) {
                    int idx[3] = {i, j, k};
                    box_t b;
                    for (int d = 0; d < 3; d++) {
                        b.lo[d] = (double) idx[d] / o->init;
                        b.hi[d] = (double) (idx[d] + 1) / o->init;
                    }
                    push(&act, &b);
                }
        int rnd = 0;
        while (act.n) {
            rnd++;
            if (rnd > o->max_rounds) {
                fprintf(stderr, "%s: no convergence\n", name);
                return 1;
            }
            if (o->max_active > 0 && act.n > o->max_active) {
                free(act.b);
                free(nxt.b);
                for (int q = 0; q < OUT_NUM; q++) { arb_clear(S[q]); arb_clear(E[q]); arb_clear(sums + q); }
                arb_clear(t);
                glrule_clear(&rule);
                if (P->ni > 1) nsctx_clear(nsc);
                return 2;
            }
            nxt.n = 0;
            for (long ib = 0; ib < act.n; ib++) {
                const box_t *b = act.b + ib;
                double L[3], vol = 1.0;
                for (int d = 0; d < 3; d++) {
                    L[d] = b->hi[d] - b->lo[d];
                    vol *= L[d];
                }
                double thr = o->tol * vol / V_tot;
                int neg = 0, split_dir = -1, band_bad = 0;
                double extra[OUT_NUM] = {0}, errs[OUT_NUM][3] = {{0}};
                if (pz->reg == 'B') {
                    int touch = 0;
                    double rlo = 0.0;
                    band_bad = band_info(&rlo, &touch, pz, b->lo, b->hi, P);   /* then the box is bisected below */
                    int cand = !band_bad && (touch || rlo >= PSI_T);
                    if (cand) {
                        double nbc[OUT_NUM];
                        int nb_ok = 0;
                        if (rlo >= PSI_T) {
                            /* the term is dropped only with certified bounds; without them a box that
                             * touches zeta = 0 is bisected and any other takes the full integrand */
                            nb_ok = !neg_bound(nbc, pz, b->lo, b->hi, P, o, rlo);
                            for (int q = 0; q < o->nouts; q++)
                                if (!(nbc[q] <= 0.5 * thr))
                                    nb_ok = 0;
                        }
                        if (nb_ok) {
                            neg = 1;
                            for (int q = 0; q < o->nouts; q++) {
                                arb_set_d(t, nbc[q]);
                                arb_mul_d(t, t, vol, prec);
                                extra[q] = arb_hi_d(t);
                            }
                        }
                    }
                    if (!band_bad && touch && !neg) {
                        split_dir = flat_face_split(pz, P, L);
                        if (split_dir < 0) {
                            fprintf(stderr, "touching a face without a flat face\n");
                            abort();
                        }
                    }
                }
                if (split_dir < 0 && !band_bad) {
                    gl_sum(sums, pz, b->lo, b->hi, P, &rule, o, !neg);
                    gl_error(errs, pz, b->lo, b->hi, P, &rule, o, !neg, P->ni > 1 ? nsc : NULL);
                    res->evals += (long) o->n * o->n * o->n;
                }
                int ok = split_dir < 0 && !band_bad;
                double tot[OUT_NUM];
                for (int q = 0; q < o->nouts; q++) {
                    if (ok && !arb_is_finite(sums + q))
                        ok = 0;
                    arb_set_d(t, errs[q][0]);
                    arb_add_d(t, t, errs[q][1], prec);
                    arb_add_d(t, t, errs[q][2], prec);
                    arb_add_d(t, t, extra[q], prec);
                    tot[q] = arb_is_finite(t) ? arb_hi_d(t) : INFINITY;
                    if (!(tot[q] <= thr))
                        ok = 0;
                }
                if (ok) {
                    for (int q = 0; q < o->nouts; q++) {
                        arb_add(S[q], S[q], sums + q, prec);
                        arb_add_d(E[q], E[q], tot[q], prec);
                        glw[q] += 2 * mag_get_d(arb_radref(sums + q));
                    }
                    res->boxes++;
                    if (neg)
                        res->neg_boxes++;
                } else {
                    int d = split_dir;
                    if (band_bad) {                 /* no evaluation: the longest side */
                        d = 0;
                        for (int dd = 1; dd < 3; dd++) if (L[dd] > L[d]) d = dd;
                    } else if (d < 0) {             /* the direction with the largest remainder */
                        double worst = -1.0, m[3];
                        for (int dd = 0; dd < 3; dd++) {
                            m[dd] = -INFINITY;
                            for (int q = 0; q < o->nouts; q++)
                                m[dd] = fmax(m[dd], errs[q][dd] / thr);
                            if (m[dd] > worst) { worst = m[dd]; d = dd; }
                        }
                        if (isinf(worst))           /* no finite bound: the longest side among them */
                            for (int dd = 0; dd < 3; dd++)
                                if (isinf(m[dd]) && L[dd] > L[d]) d = dd;
                    }
                    box_t b1 = *b, b2 = *b;
                    double mid = 0.5 * (b->lo[d] + b->hi[d]);
                    b1.hi[d] = mid;
                    b2.lo[d] = mid;
                    push(&nxt, &b1);
                    push(&nxt, &b2);
                }
            }
            boxlist sw = act;
            act = nxt;
            nxt = sw;
            if (rnd > res->rounds)
                res->rounds = rnd;
            if (o->verbose)
                fprintf(stderr, "  %s round %d: active %ld  accepted %ld  t=%.1fs\n", name, rnd,
                        act.n, res->boxes, wall_seconds() - t0);
        }
        free(act.b);
        free(nxt.b);
    }
    for (int q = 0; q < o->nouts; q++) {
        arb_set(res->F[q], S[q]);
        arb_add_error(res->F[q], E[q]);             /* F = sum of rule values + [-E, E] */
        res->remainder[q] = arb_hi_d(E[q]);
        res->gl_width[q] = glw[q];
    }
    res->seconds = wall_seconds() - t0;
    for (int q = 0; q < OUT_NUM; q++) {
        arb_clear(S[q]); arb_clear(E[q]); arb_clear(sums + q);
    }
    arb_clear(t);
    glrule_clear(&rule);
    if (P->ni > 1)
        nsctx_clear(nsc);
    return 0;
}

double planner_D(const params_t P, int n, int k)
{
    glrule rule;
    glrule_init(&rule, n, P->prec);
    certify_opts o = {1, {OUT_D}, 0, n, k, 0, 0, 0};
    arb_struct s;
    arb_init(&s);
    double F = 0;
    for (int ip = 0; ip < P->npieces; ip++)
        for (int i = 0; i < k; i++)
            for (int j = 0; j < k; j++)
                for (int l = 0; l < k; l++) {
                    double lo[3] = {(double) i / k, (double) j / k, (double) l / k};
                    double hi[3] = {(double) (i + 1) / k, (double) (j + 1) / k, (double) (l + 1) / k};
                    gl_sum(&s, P->pieces + ip, lo, hi, P, &rule, &o, 1);
                    F += arf_get_d(arb_midref(&s), ARF_RND_NEAR);
                }
    arb_t cd;
    arb_init(cd);
    C_D(cd, P->prec);
    double v = 1 - arf_get_d(arb_midref(cd), ARF_RND_NEAR) * F;
    arb_clear(cd);
    arb_clear(&s);
    glrule_clear(&rule);
    return v;
}
