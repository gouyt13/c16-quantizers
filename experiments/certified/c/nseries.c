/* Nested truncated series: see nseries.h. */
#include "nseries.h"

#include <stdlib.h>
#include <flint/gr_series.h>
#include <flint/gr_special.h>

#define GRCHK(x) do { int _s = (x); if (_s != GR_SUCCESS) { \
    fprintf(stderr, "%s:%d: FLINT generic-ring operation failed (status %d)\n", __FILE__, __LINE__, _s); abort(); } } while (0)

/* An operation whose result is the nested series r. If FLINT cannot decide it (GR_UNABLE), r is set
 * to indeterminate and the evaluation is marked as failed; any other failure stops the program. */
static void ns_indeterminate(ns_t r, nsctx_t c);
#define NSOP(r, x) do { int _s = (x); if (_s == GR_UNABLE) ns_indeterminate(r, c); else if (_s != GR_SUCCESS) { \
    fprintf(stderr, "%s:%d: FLINT generic-ring operation failed (status %d)\n", __FILE__, __LINE__, _s); abort(); } } while (0)

void nsctx_init(nsctx_t c, slong no, slong ni, slong prec)
{
    c->no = no; c->ni = ni; c->prec = prec;
    gr_ctx_init_real_arb(c->R, prec);
    gr_ctx_init_gr_series(c->S, c->R, ni);
}

void nsctx_clear(nsctx_t c)
{
    gr_ctx_clear(c->S);
    gr_ctx_clear(c->R);
}

/* inner series <-> arb_poly */
static void s_get(arb_poly_t r, gr_srcptr e, nsctx_t c)
{
    const gr_poly_struct *p = GR_SERIES_POLY((const gr_series_struct *) e);
    slong err = GR_SERIES_ERROR((const gr_series_struct *) e);
    arb_poly_zero(r);
    for (slong k = 0; k < p->length && k < c->ni; k++)
        arb_poly_set_coeff_arb(r, k, (const arb_struct *) GR_ENTRY(p->coeffs, k, c->R->sizeof_elem));
    if (err < c->ni) {                                  /* known only up to O(x^err): the rest is not zero */
        cert_fail_mark();
        arb_t z;
        arb_init(z);
        arb_indeterminate(z);
        for (slong k = err < 0 ? 0 : err; k < c->ni; k++) arb_poly_set_coeff_arb(r, k, z);
        arb_clear(z);
    }
}

static void s_set(gr_ptr e, const arb_poly_t s, nsctx_t c)
{
    gr_poly_t t;
    gr_poly_init(t, c->R);
    slong len = FLINT_MIN(arb_poly_length(s), c->ni);
    gr_poly_fit_length(t, len, c->R);
    for (slong k = 0; k < len; k++)
        arb_set((arb_struct *) GR_ENTRY(t->coeffs, k, c->R->sizeof_elem), s->coeffs + k);
    _gr_poly_set_length(t, len, c->R);
    _gr_poly_normalise(t, c->R);
    GRCHK(gr_series_set_gr_poly((gr_series_struct *) e, t, c->S));
    gr_poly_clear(t, c->R);
}

void ns_init(ns_t x, nsctx_t c) { gr_poly_init(x, c->S); }
void ns_clear(ns_t x, nsctx_t c) { gr_poly_clear(x, c->S); }
void ns_set(ns_t r, const ns_t x, nsctx_t c) { GRCHK(gr_poly_set(r, x, c->S)); }

void ns_set_inner(ns_t r, const arb_poly_t s, nsctx_t c)
{
    gr_ptr e = gr_heap_init(c->S);
    s_set(e, s, c);
    GRCHK(gr_poly_set_scalar(r, e, c->S));
    gr_heap_clear(e, c->S);
}

void ns_set_arb(ns_t r, const arb_t v, nsctx_t c)
{
    arb_poly_t s;
    arb_poly_init(s);
    arb_poly_set_arb(s, v);
    ns_set_inner(r, s, c);
    arb_poly_clear(s);
}

void ns_var(ns_t r, const arb_t x0, nsctx_t c)
{
    ns_set_arb(r, x0, c);
    if (c->no > 1)
        GRCHK(gr_poly_set_coeff_si(r, 1, 1, c->S));
}

void ns_coeff(arb_poly_t r, const ns_t x, slong k, nsctx_t c)
{
    if (k >= x->length) { arb_poly_zero(r); return; }
    s_get(r, GR_ENTRY(x->coeffs, k, c->S->sizeof_elem), c);
}

static void ns_trunc(ns_t r, nsctx_t c) { NSOP(r, gr_poly_truncate(r, r, c->no, c->S)); }

void ns_add(ns_t r, const ns_t x, const ns_t y, nsctx_t c) { NSOP(r, gr_poly_add(r, x, y, c->S)); }
void ns_sub(ns_t r, const ns_t x, const ns_t y, nsctx_t c) { NSOP(r, gr_poly_sub(r, x, y, c->S)); }
void ns_neg(ns_t r, const ns_t x, nsctx_t c) { NSOP(r, gr_poly_neg(r, x, c->S)); }

void ns_add_si(ns_t r, const ns_t x, slong v, nsctx_t c)
{
    ns_t t;
    ns_init(t, c);
    GRCHK(gr_poly_set_si(t, v, c->S));
    ns_add(r, x, t, c);
    ns_clear(t, c);
}

void ns_si_sub(ns_t r, slong v, const ns_t x, nsctx_t c)
{
    ns_t t;
    ns_init(t, c);
    GRCHK(gr_poly_set_si(t, v, c->S));
    ns_sub(r, t, x, c);
    ns_clear(t, c);
}

void ns_mul(ns_t r, const ns_t x, const ns_t y, nsctx_t c) { NSOP(r, gr_poly_mullow(r, x, y, c->no, c->S)); }
void ns_sqr(ns_t r, const ns_t x, nsctx_t c) { NSOP(r, gr_poly_mullow(r, x, x, c->no, c->S)); }

void ns_mul_si(ns_t r, const ns_t x, slong v, nsctx_t c)
{
    gr_ptr e = gr_heap_init(c->S);
    GRCHK(gr_set_si(e, v, c->S));
    NSOP(r, gr_poly_mul_scalar(r, x, e, c->S));
    gr_heap_clear(e, c->S);
}

void ns_mul_d(ns_t r, const ns_t x, double v, nsctx_t c)
{
    arb_poly_t s;
    arb_poly_init(s);
    arb_poly_set_coeff_si(s, 0, 0);
    {
        arb_t a;
        arb_init(a);
        arb_set_d(a, v);
        arb_poly_set_arb(s, a);
        arb_clear(a);
    }
    gr_ptr e = gr_heap_init(c->S);
    s_set(e, s, c);
    NSOP(r, gr_poly_mul_scalar(r, x, e, c->S));
    gr_heap_clear(e, c->S);
    arb_poly_clear(s);
}

/* r = indeterminate in every outer and inner coefficient, and the evaluation is marked as failed
 * (cert_fail_mark). A caller discards a marked evaluation whatever coefficient it takes from it. */
static void ns_indeterminate(ns_t r, nsctx_t c)
{
    cert_fail_mark();
    arb_poly_t s;
    arb_poly_init(s);
    arb_poly_fit_length(s, c->ni);
    for (slong k = 0; k < c->ni; k++) arb_indeterminate(s->coeffs + k);
    _arb_poly_set_length(s, c->ni);
    gr_ptr e = gr_heap_init(c->S);
    s_set(e, s, c);
    GRCHK(gr_poly_zero(r, c->S));
    for (slong k = 0; k < c->no; k++) GRCHK(gr_poly_set_coeff_scalar(r, k, e, c->S));
    gr_heap_clear(e, c->S);
    arb_poly_clear(s);
}

/* the constant term, in both variables, of a nested series: its range over the box (0 for the zero series) */
static void const_const(arb_t v, const ns_t y, nsctx_t c)
{
    arb_zero(v);
    if (y->length == 0) return;
    arb_poly_t s;
    arb_poly_init(s);
    s_get(s, y->coeffs, c);
    arb_poly_get_coeff_arb(v, s, 0);
    arb_poly_clear(s);
}

/* The constant term of a divisor must be finite and exclude zero, that of the argument of a square
 * root finite and positive. Checked before the call, since FLINT accepts some inputs without it. */
void ns_div(ns_t r, const ns_t x, const ns_t y, nsctx_t c)
{
    arb_t v;
    arb_init(v);
    const_const(v, y, c);
    int okc = arb_is_finite(v) && !arb_contains_zero(v);
    arb_clear(v);
    if (!okc) { ns_indeterminate(r, c); return; }
    NSOP(r, gr_poly_div_series(r, x, y, c->no, c->S));
}
void ns_exp(ns_t r, const ns_t x, nsctx_t c) { NSOP(r, gr_poly_exp_series(r, x, c->no, c->S)); }

/* apply a one-level arbcert function to the inner series of the outer constant term */
static void inner_fn(gr_ptr e, gr_srcptr f0, nsctx_t c, void (*fn)(ts_t, const ts_t, const tsctx_t))
{
    tsctx_t ic;
    ic->n = c->ni; ic->prec = c->prec;
    arb_poly_t s, t;
    arb_poly_init(s); arb_poly_init(t);
    s_get(s, f0, c);
    fn(t, s, ic);
    s_set(e, t, c);
    arb_poly_clear(s); arb_poly_clear(t);
}

void ns_sqrt(ns_t r, const ns_t f, nsctx_t c)
{
    arb_t v;
    arb_init(v);
    const_const(v, f, c);
    int okc = arb_is_finite(v) && arb_is_positive(v);
    arb_clear(v);
    if (!okc) { ns_indeterminate(r, c); return; }
    NSOP(r, gr_poly_sqrt_series_basecase(r, f, c->no, c->S));
}

/* P(f) = exp(-f^2/2) (1 + f^2/2) */
void ns_pt(ns_t r, const ns_t f, nsctx_t c)
{
    ns_t h, e;
    ns_init(h, c); ns_init(e, c);
    ns_sqr(h, f, c);
    ns_mul_d(h, h, 0.5, c);
    ns_neg(e, h, c);
    ns_exp(e, e, c);
    ns_add_si(h, h, 1, c);
    ns_mul(r, e, h, c);
    ns_clear(h, c); ns_clear(e, c);
}

/* Psi(f) = Psi(f(0)) - int P(f) f', since Psi' = -P */
void ns_psi(ns_t r, const ns_t f, nsctx_t c)
{
    ns_t q, d;
    gr_ptr p0 = gr_heap_init(c->S);
    ns_init(q, c); ns_init(d, c);
    if (f->length > 0) inner_fn(p0, f->coeffs, c, ts_psi);
    else { gr_ptr z = gr_heap_init(c->S); inner_fn(p0, z, c, ts_psi); gr_heap_clear(z, c->S); }   /* f = 0 */
    if (c->no > 1) {
        ns_pt(q, f, c);
        NSOP(d, gr_poly_derivative(d, f, c->S));
        NSOP(q, gr_poly_mullow(q, q, d, c->no - 1, c->S));
        NSOP(q, gr_poly_integral(q, q, c->S));
        ns_trunc(q, c);
        ns_neg(q, q, c);
        NSOP(q, gr_poly_set_coeff_scalar(q, 0, p0, c->S));
        ns_set(r, q, c);
    } else
        GRCHK(gr_poly_set_scalar(r, p0, c->S));
    ns_clear(q, c); ns_clear(d, c);
    gr_heap_clear(p0, c->S);
}

/* M(f) = Psi(f) + f P(f) */
void ns_mt(ns_t r, const ns_t f, nsctx_t c)
{
    ns_t p, s;
    ns_init(p, c); ns_init(s, c);
    ns_pt(p, f, c);
    ns_mul(p, p, f, c);
    ns_psi(s, f, c);
    ns_add(r, s, p, c);
    ns_clear(p, c); ns_clear(s, c);
}
