/* Nested truncated series: a series in an outer variable x (length no) whose coefficients are series
 * in an inner variable s (length ni) with arb coefficients, on FLINT's gr_poly over gr_series. Used
 * for the cubature remainder of parameter derivatives: Taylor coefficients in a cube coordinate x of
 * a function whose parameters are series along a direction s. */
#ifndef NSERIES_H
#define NSERIES_H

#include "arbcert.h"
#include <flint/gr.h>
#include <flint/gr_poly.h>

typedef struct {
    slong no, ni, prec;
    gr_ctx_t R, S;               /* arb, and series in s of length ni over arb */
} nsctx_struct;
typedef nsctx_struct nsctx_t[1];

typedef gr_poly_struct ns_struct;
typedef ns_struct ns_t[1];

void nsctx_init(nsctx_t c, slong no, slong ni, slong prec);
void nsctx_clear(nsctx_t c);

void ns_init(ns_t x, nsctx_t c);
void ns_clear(ns_t x, nsctx_t c);
void ns_set(ns_t r, const ns_t x, nsctx_t c);
void ns_set_inner(ns_t r, const arb_poly_t s, nsctx_t c);     /* outer constant */
void ns_set_arb(ns_t r, const arb_t v, nsctx_t c);
void ns_var(ns_t r, const arb_t x0, nsctx_t c);              /* x0 + x */
void ns_coeff(arb_poly_t r, const ns_t x, slong k, nsctx_t c);  /* outer coefficient k */
void ns_add(ns_t r, const ns_t x, const ns_t y, nsctx_t c);
void ns_sub(ns_t r, const ns_t x, const ns_t y, nsctx_t c);
void ns_neg(ns_t r, const ns_t x, nsctx_t c);
void ns_add_si(ns_t r, const ns_t x, slong v, nsctx_t c);
void ns_si_sub(ns_t r, slong v, const ns_t x, nsctx_t c);
void ns_mul(ns_t r, const ns_t x, const ns_t y, nsctx_t c);
void ns_sqr(ns_t r, const ns_t x, nsctx_t c);
void ns_mul_si(ns_t r, const ns_t x, slong v, nsctx_t c);
void ns_mul_d(ns_t r, const ns_t x, double v, nsctx_t c);
void ns_div(ns_t r, const ns_t x, const ns_t y, nsctx_t c);
void ns_exp(ns_t r, const ns_t x, nsctx_t c);
void ns_sqrt(ns_t r, const ns_t x, nsctx_t c);
void ns_psi(ns_t r, const ns_t f, nsctx_t c);
void ns_pt(ns_t r, const ns_t f, nsctx_t c);
void ns_mt(ns_t r, const ns_t f, nsctx_t c);

#endif
