/* unit test of the failure mark: every case prints its result; exit code 1 if one differs from what is required.
 * The source of the nested series is included with two FLINT calls renamed, so that the test sees the
 * status that FLINT returns to the macro NSOP: a status GR_UNABLE that is seen, with the program going
 * on, shows that the branch of NSOP for GR_UNABLE was taken. (Link without nseries.c.) */
#include <stdio.h>
#define gr_poly_exp_series test_gr_poly_exp_series
#define gr_poly_integral test_gr_poly_integral
#include "nseries.c"
#undef gr_poly_exp_series
#undef gr_poly_integral
#include "arbcert.h"
int gr_poly_exp_series(gr_poly_t f, const gr_poly_t h, slong n, gr_ctx_t ctx);
int gr_poly_integral(gr_poly_t res, const gr_poly_t poly, gr_ctx_t ctx);
static long exp_unable = 0, exp_calls = 0, int_unable = 0, int_calls = 0;
int test_gr_poly_exp_series(gr_poly_t f, const gr_poly_t h, slong n, gr_ctx_t ctx)
{
    int s = gr_poly_exp_series(f, h, n, ctx);
    exp_calls++; if (s == GR_UNABLE) exp_unable++;
    return s;
}
int test_gr_poly_integral(gr_poly_t res, const gr_poly_t poly, gr_ctx_t ctx)
{
    int s = gr_poly_integral(res, poly, ctx);
    int_calls++; if (s == GR_UNABLE) int_unable++;
    return s;
}
static int bad = 0;
static void expect(const char *what, int got, int want) { printf("%-78s %d (required %d)%s\n", what, got, want, got == want ? "" : "   <-- FAIL"); if (got != want) bad = 1; }
int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    arb_t a, z, neg; arb_init(a); arb_init(z); arb_init(neg);
    arb_zero(z); mag_set_d(arb_radref(z), 0.5);          /* [-0.5, 0.5] */
    arb_set_d(neg, -1.0);
    /* ---- nested series ---- */
    nsctx_t c; nsctx_init(c, 13, 3, 128);
    ns_t x, y, q, r, zero; ns_init(x, c); ns_init(y, c); ns_init(q, c); ns_init(r, c); ns_init(zero, c);
    arb_set_d(a, 1.5); ns_var(x, a, c);
    arb_poly_t p; arb_poly_init(p);
    cert_fail_reset(); ns_div(q, x, x, c); ns_sqrt(r, x, c); ns_add(r, r, q, c);
    expect("nested: division and square root of 1.5 + t: mark", cert_fail_seen(), 0);
    ns_set_arb(y, z, c);
    cert_fail_reset(); ns_div(q, x, y, c); ns_add(r, q, x, c);
    int finite = 0;
    for (slong k = 0; k < 13; k++) { ns_coeff(p, r, k, c); for (slong m = 0; m < 3; m++) { arb_poly_get_coeff_arb(a, p, m); finite += arb_is_finite(a); } }
    expect("nested: division by [-0.5, 0.5], then an addition: finite coefficients of 39", finite, 0);
    expect("nested: the same: mark", cert_fail_seen(), 1);
    cert_fail_reset(); ns_div(q, x, y, c); arb_zero(a); ns_set_arb(zero, a, c); ns_mul(r, q, zero, c);
    finite = 0;
    for (slong k = 0; k < 13; k++) { ns_coeff(p, r, k, c); for (slong m = 0; m < 3; m++) { arb_poly_get_coeff_arb(a, p, m); finite += arb_is_finite(a); } }
    printf("nested: failed division times an exact zero: finite coefficients %d of 39 (no requirement)\n", finite);
    expect("nested: failed division times an exact zero: mark", cert_fail_seen(), 1);
    ns_set_arb(y, z, c);
    cert_fail_reset(); ns_sqrt(r, y, c);
    expect("nested: square root of [-0.5, 0.5]: mark", cert_fail_seen(), 1);
    cert_fail_reset();
    expect("after a reset: mark", cert_fail_seen(), 0);
    /* operations on the result of a failed division (indeterminate in every coefficient). The mark is
     * reset before each, so that a mark afterwards was set by this operation; the status seen by the
     * wrapper shows that it was set in the branch of NSOP for GR_UNABLE and not elsewhere. */
    ns_set_arb(y, z, c);
    ns_div(q, x, y, c);
    cert_fail_reset(); exp_unable = exp_calls = 0;
    ns_exp(r, q, c);
    finite = 0;
    for (slong k = 0; k < 13; k++) { ns_coeff(p, r, k, c); for (slong m = 0; m < 3; m++) { arb_poly_get_coeff_arb(a, p, m); finite += arb_is_finite(a); } }
    expect("nested: exponential after a failed division: FLINT returned GR_UNABLE (calls with it)", (int) exp_unable, 1);
    expect("nested: the same: the program went on and the mark is set", cert_fail_seen(), 1);
    expect("nested: the same: finite coefficients of 39", finite, 0);
    cert_fail_reset(); int_unable = int_calls = 0; exp_unable = exp_calls = 0;
    ns_psi(r, q, c);
    printf("nested: Psi after a failed division: GR_UNABLE from gr_poly_exp_series %ld of %ld calls, from gr_poly_integral %ld of %ld calls\n",
           exp_unable, exp_calls, int_unable, int_calls);
    expect("nested: Psi after a failed division: FLINT returned GR_UNABLE to NSOP at least once", int_unable + exp_unable > 0, 1);
    expect("nested: the same: the program went on and the mark is set", cert_fail_seen(), 1);
    /* ---- one-level series ---- */
    tsctx_t t; t->n = 13; t->prec = 128;
    ts_t X, Y, Q, R; ts_init(X); ts_init(Y); ts_init(Q); ts_init(R);
    arb_set_d(a, 1.5); ts_var(X, a, t);
    cert_fail_reset(); ts_div(Q, X, X, t); ts_sqrt(R, X, t); ts_div_arb(R, R, a, t);
    expect("one level: division and square root of 1.5 + s: mark", cert_fail_seen(), 0);
    ts_set_arb(Y, z);
    cert_fail_reset(); ts_div(Q, X, Y, t);
    finite = 0; for (slong k = 0; k < 13; k++) { ts_coeff(a, Q, k); finite += arb_is_finite(a); }
    printf("one level: division by the constant [-0.5, 0.5]: finite coefficients %d of 13 (no requirement)\n", finite);
    expect("one level: the same: mark", cert_fail_seen(), 1);
    cert_fail_reset(); ts_div_arb(Q, X, z, t);
    expect("one level: division by the number [-0.5, 0.5]: mark", cert_fail_seen(), 1);
    ts_set_arb(Y, neg);
    cert_fail_reset(); ts_sqrt(Q, Y, t);
    expect("one level: square root of -1: mark", cert_fail_seen(), 1);
    ts_set_arb(Y, z);
    cert_fail_reset(); ts_sqrt(Q, Y, t);
    expect("one level: square root of [-0.5, 0.5]: mark", cert_fail_seen(), 1);
    ts_set_si(Y, 0);
    cert_fail_reset(); ts_div(Q, X, Y, t);
    expect("one level: division by the zero series: mark", cert_fail_seen(), 1);
    printf(bad ? "FAILED\n" : "all required results hold\n");
    return bad;
}
