/* Shared layer of the validated computations in Arb (FLINT): truncated Taylor series over arb,
 * the chi_4 tail functionals Psi, P, M, and the JSON output with its environment record.
 *
 * Every arithmetic operation, constant and special function is FLINT's. A truncated series is an
 * arb_poly of a fixed length n (n = 1: a number); its operations are FLINT's series routines.
 * If every input series is built at a ball X of the variable, the computed coefficient k encloses
 * f^(k)(x)/k! for every x in X. */
#ifndef ARBCERT_H
#define ARBCERT_H

#include <stdio.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/arb_poly.h>

/* Counts and indexes are of type long (and slong of FLINT): the programs are for platforms where long
 * has 64 bits (LP64, for example 64-bit Linux). */
_Static_assert(sizeof(long) >= 8, "these programs need a long of 64 bits");

/* ------------------------------------------------------------------ truncated series */
typedef struct { slong n; slong prec; } tsctx_struct;
typedef tsctx_struct tsctx_t[1];

typedef arb_poly_struct ts_struct;
typedef ts_struct ts_t[1];

/* waits for one worker process; 0 if it ended with status 0, 1 otherwise (also if the wait itself failed) */
int wait_worker(void);

/* Failure mark, per thread. A series operation that cannot be certified (a divisor that may vanish, a
 * square root or a tail functional whose argument may leave its domain) sets it. A caller resets it
 * before an evaluation and discards the result if it is set, whatever the coefficients are. */
void cert_fail_reset(void);
void cert_fail_mark(void);
int cert_fail_seen(void);

void ts_init(ts_t x);
void ts_clear(ts_t x);
void ts_set(ts_t r, const ts_t x);
void ts_set_arb(ts_t r, const arb_t c);
void ts_set_si(ts_t r, slong c);
void ts_var(ts_t r, const arb_t x0, const tsctx_t ctx);          /* x0 + s */
void ts_coeff(arb_t r, const ts_t x, slong k);
void ts_add(ts_t r, const ts_t x, const ts_t y, const tsctx_t ctx);
void ts_sub(ts_t r, const ts_t x, const ts_t y, const tsctx_t ctx);
void ts_neg(ts_t r, const ts_t x);
void ts_add_arb(ts_t r, const ts_t x, const arb_t c, const tsctx_t ctx);
void ts_add_si(ts_t r, const ts_t x, slong c, const tsctx_t ctx);
void ts_si_sub(ts_t r, slong c, const ts_t x, const tsctx_t ctx);   /* c - x */
void ts_arb_sub(ts_t r, const arb_t c, const ts_t x, const tsctx_t ctx);
void ts_mul(ts_t r, const ts_t x, const ts_t y, const tsctx_t ctx);
void ts_sqr(ts_t r, const ts_t x, const tsctx_t ctx);
void ts_mul_arb(ts_t r, const ts_t x, const arb_t c, const tsctx_t ctx);
void ts_mul_si(ts_t r, const ts_t x, slong c, const tsctx_t ctx);
void ts_mul_d(ts_t r, const ts_t x, double c, const tsctx_t ctx);  /* c exactly representable */
void ts_div(ts_t r, const ts_t x, const ts_t y, const tsctx_t ctx);
void ts_div_arb(ts_t r, const ts_t x, const arb_t c, const tsctx_t ctx);
void ts_sqrt(ts_t r, const ts_t x, const tsctx_t ctx);
void ts_exp(ts_t r, const ts_t x, const tsctx_t ctx);

/* chi_4 tail functionals, R ~ chi_4, t >= 0 (decreasing in t):
 *   Psi(t) = E (R - t)_+ = (3/4) sqrt(2 pi) erfc(t / sqrt 2) + (t/2) exp(-t^2/2)
 *   P(t)   = Pr(R >= t) = exp(-t^2/2) (1 + t^2/2)
 *   M(t)   = E[R 1{R >= t}] = Psi(t) + t P(t)
 * Numbers (n = 1): direct evaluation on narrow balls, endpoint values on wide ones (monotonicity).
 * Series (n > 1): P and M by series operations; Psi(f) = Psi(f(0)) - int_0^s P(f) f', since
 * Psi' = -P. */
void cf_psi(arb_t r, const arb_t t, slong prec);
void cf_pt(arb_t r, const arb_t t, slong prec);
void cf_mt(arb_t r, const arb_t t, slong prec);
void ts_psi(ts_t r, const ts_t f, const tsctx_t ctx);
void ts_pt(ts_t r, const ts_t f, const tsctx_t ctx);
void ts_mt(ts_t r, const ts_t f, const tsctx_t ctx);

/* ------------------------------------------------------------------ exact rationals */
#include <flint/fmpq.h>
void fmpq_set_dec(fmpq_t r, const char *s);      /* decimal string such as "2.8839" or "7.435e-5" */
void fmpq_set_double(fmpq_t r, double x);         /* exact value of a double */

/* ------------------------------------------------------------------ output */
double arb_lo_d(const arb_t x);          /* a double <= every point of x */
double arb_hi_d(const arb_t x);          /* a double >= every point of x */
double arb_abs_ub_d(const arb_t x);      /* a double >= |y| for every y in x */
double wall_seconds(void);
double cpu_seconds(void);

void json_interval(FILE *f, const arb_t x);                   /* [lo, hi] as outward doubles */
void json_ball(FILE *f, const arb_t x);                       /* "[mid +/- rad]" string, 30 digits */
void json_string(FILE *f, const char *s);
/* "environment": {...} with versions, argv, git revision, precision, threads, timing */
void json_environment(FILE *f, int argc, char **argv, slong prec, int threads,
                      double wall, double cpu);

#endif
