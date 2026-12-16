/* Shared layer of the validated computations in Arb: see arbcert.h. */
#define _GNU_SOURCE
#include <errno.h>
#include <sys/types.h>
#include <sys/wait.h>
#include "arbcert.h"

#include <math.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/utsname.h>
#include <sys/resource.h>
#include <gmp.h>
#include <mpfr.h>
#include <flint/arb_hypgeom.h>

#ifndef CERT_DIR
#error "CERT_DIR (the directory experiments/certified) must be defined by the Makefile"
#endif

int wait_worker(void)
{
    int status = 0;
    pid_t p;
    do p = wait(&status); while (p < 0 && errno == EINTR);
    return !(p > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

/* ------------------------------------------------------------------ truncated series */
static _Thread_local int CERT_FAIL = 0;
void cert_fail_reset(void) { CERT_FAIL = 0; }
void cert_fail_mark(void) { CERT_FAIL = 1; }
int cert_fail_seen(void) { return CERT_FAIL; }

/* the constant term of a series as a ball that excludes zero, or is positive */
static int const_nonzero(const ts_t y) { return arb_poly_length(y) > 0 && arb_is_finite(y->coeffs) && !arb_contains_zero(y->coeffs); }
static int const_positive(const ts_t y) { return arb_poly_length(y) > 0 && arb_is_finite(y->coeffs) && arb_is_positive(y->coeffs); }

void ts_init(ts_t x) { arb_poly_init(x); }
void ts_clear(ts_t x) { arb_poly_clear(x); }
void ts_set(ts_t r, const ts_t x) { arb_poly_set(r, x); }
void ts_set_arb(ts_t r, const arb_t c) { arb_poly_set_arb(r, c); }
void ts_set_si(ts_t r, slong c) { arb_poly_set_si(r, c); }

void ts_var(ts_t r, const arb_t x0, const tsctx_t ctx)
{
    arb_poly_set_arb(r, x0);
    if (ctx->n > 1)
        arb_poly_set_coeff_si(r, 1, 1);
}

void ts_coeff(arb_t r, const ts_t x, slong k) { arb_poly_get_coeff_arb(r, x, k); }

void ts_add(ts_t r, const ts_t x, const ts_t y, const tsctx_t ctx) { arb_poly_add(r, x, y, ctx->prec); }
void ts_sub(ts_t r, const ts_t x, const ts_t y, const tsctx_t ctx) { arb_poly_sub(r, x, y, ctx->prec); }
void ts_neg(ts_t r, const ts_t x) { arb_poly_neg(r, x); }

void ts_add_arb(ts_t r, const ts_t x, const arb_t c, const tsctx_t ctx)
{
    arb_t t;
    arb_init(t);
    arb_poly_set(r, x);
    arb_poly_get_coeff_arb(t, r, 0);
    arb_add(t, t, c, ctx->prec);
    arb_poly_set_coeff_arb(r, 0, t);
    arb_clear(t);
}

void ts_add_si(ts_t r, const ts_t x, slong c, const tsctx_t ctx) { arb_poly_add_si(r, x, c, ctx->prec); }

void ts_si_sub(ts_t r, slong c, const ts_t x, const tsctx_t ctx)
{
    arb_poly_neg(r, x);
    arb_poly_add_si(r, r, c, ctx->prec);
}

void ts_arb_sub(ts_t r, const arb_t c, const ts_t x, const tsctx_t ctx)
{
    arb_poly_neg(r, x);
    ts_add_arb(r, r, c, ctx);
}

void ts_mul(ts_t r, const ts_t x, const ts_t y, const tsctx_t ctx) { arb_poly_mullow(r, x, y, ctx->n, ctx->prec); }
void ts_sqr(ts_t r, const ts_t x, const tsctx_t ctx) { arb_poly_mullow(r, x, x, ctx->n, ctx->prec); }
void ts_mul_arb(ts_t r, const ts_t x, const arb_t c, const tsctx_t ctx) { arb_poly_scalar_mul(r, x, c, ctx->prec); }

void ts_mul_si(ts_t r, const ts_t x, slong c, const tsctx_t ctx)
{
    arb_t t;
    arb_init(t);
    arb_set_si(t, c);
    arb_poly_scalar_mul(r, x, t, ctx->prec);
    arb_clear(t);
}

void ts_mul_d(ts_t r, const ts_t x, double c, const tsctx_t ctx)
{
    arb_t t;
    arb_init(t);
    arb_set_d(t, c);
    arb_poly_scalar_mul(r, x, t, ctx->prec);
    arb_clear(t);
}

void ts_div(ts_t r, const ts_t x, const ts_t y, const tsctx_t ctx)
{
    if (!const_nonzero(y)) cert_fail_mark();
    arb_poly_div_series(r, x, y, ctx->n, ctx->prec);
}
void ts_div_arb(ts_t r, const ts_t x, const arb_t c, const tsctx_t ctx)
{
    if (!arb_is_finite(c) || arb_contains_zero(c)) cert_fail_mark();
    arb_poly_scalar_div(r, x, c, ctx->prec);
}
void ts_sqrt(ts_t r, const ts_t x, const tsctx_t ctx)
{
    if (!const_positive(x)) cert_fail_mark();
    arb_poly_sqrt_series(r, x, ctx->n, ctx->prec);
}
void ts_exp(ts_t r, const ts_t x, const tsctx_t ctx) { arb_poly_exp_series(r, x, ctx->n, ctx->prec); }

/* ------------------------------------------------------------------ chi_4 tail functionals */
#define NARROW 1e-9

/* The argument must be a finite ball in [0, inf). A wide ball can fail this although every value
 * that it encloses is positive (ball products lose the sign of wide factors); the result is then
 * an indeterminate ball, so that the box is subdivided. */
static int admissible(const arb_t t)
{
    return arb_is_finite(t) && arb_lo_d(t) >= 0;
}

static int narrow(const arb_t t)
{
    double lo = arb_lo_d(t), hi = arb_hi_d(t);
    return (hi - lo) <= NARROW * fmax(1.0, fabs(lo));
}

static void psi_direct(arb_t r, const arb_t t, slong prec)
{
    arb_t x, e, c;
    arb_init(x); arb_init(e); arb_init(c);
    arb_sqrt_ui(c, 2, prec);
    arb_div(x, t, c, prec);                     /* t / sqrt 2 */
    arb_hypgeom_erfc(x, x, prec);
    arb_const_pi(c, prec);
    arb_mul_2exp_si(c, c, 1);
    arb_sqrt(c, c, prec);
    arb_mul_ui(c, c, 3, prec);
    arb_mul_2exp_si(c, c, -2);                  /* (3/4) sqrt(2 pi) */
    arb_mul(x, x, c, prec);
    arb_sqr(e, t, prec);
    arb_mul_2exp_si(e, e, -1);
    arb_neg(e, e);
    arb_exp(e, e, prec);
    arb_mul(e, e, t, prec);
    arb_mul_2exp_si(e, e, -1);                  /* (t/2) exp(-t^2/2) */
    arb_add(r, x, e, prec);
    arb_nonnegative_part(r, r);
    arb_clear(x); arb_clear(e); arb_clear(c);
}

static void pt_direct(arb_t r, const arb_t t, slong prec)
{
    arb_t s, e;
    arb_init(s); arb_init(e);
    arb_sqr(s, t, prec);
    arb_mul_2exp_si(s, s, -1);
    arb_neg(e, s);
    arb_exp(e, e, prec);
    arb_add_ui(s, s, 1, prec);
    arb_mul(r, e, s, prec);
    arb_nonnegative_part(r, r);
    arb_clear(s); arb_clear(e);
}

static void mt_direct(arb_t r, const arb_t t, slong prec)
{
    arb_t p;
    arb_init(p);
    pt_direct(p, t, prec);
    arb_mul(p, p, t, prec);
    psi_direct(r, t, prec);
    arb_add(r, r, p, prec);
    arb_nonnegative_part(r, r);
    arb_clear(p);
}

/* decreasing f: direct on narrow balls, hull of the endpoint values on wide ones */
static void decreasing_eval(arb_t r, const arb_t t, slong prec,
                            void (*direct)(arb_t, const arb_t, slong), const char *name)
{
    (void) name;
    if (!admissible(t)) {
        cert_fail_mark();
        arb_indeterminate(r);
        return;
    }
    if (narrow(t)) {
        direct(r, t, prec);
        return;
    }
    arf_t lo, hi;
    arb_t a, b;
    arf_init(lo); arf_init(hi); arb_init(a); arb_init(b);
    arb_get_lbound_arf(lo, t, prec);
    arb_get_ubound_arf(hi, t, prec);
    arb_set_arf(a, lo);
    arb_set_arf(b, hi);
    direct(a, a, prec);
    direct(b, b, prec);
    arb_union(r, a, b, prec);
    arf_clear(lo); arf_clear(hi); arb_clear(a); arb_clear(b);
}

void cf_psi(arb_t r, const arb_t t, slong prec) { decreasing_eval(r, t, prec, psi_direct, "Psi"); }
void cf_pt(arb_t r, const arb_t t, slong prec) { decreasing_eval(r, t, prec, pt_direct, "P"); }
void cf_mt(arb_t r, const arb_t t, slong prec) { decreasing_eval(r, t, prec, mt_direct, "M"); }

static void ts_scalar_fn(ts_t r, const ts_t f, const tsctx_t ctx, void (*fn)(arb_t, const arb_t, slong))
{
    arb_t c;
    arb_init(c);
    arb_poly_get_coeff_arb(c, f, 0);
    fn(c, c, ctx->prec);
    arb_poly_set_arb(r, c);
    arb_clear(c);
}

void ts_pt(ts_t r, const ts_t f, const tsctx_t ctx)
{
    if (ctx->n == 1) {
        ts_scalar_fn(r, f, ctx, cf_pt);
        return;
    }
    ts_t h, e;
    ts_init(h); ts_init(e);
    ts_sqr(h, f, ctx);
    ts_mul_d(h, h, 0.5, ctx);
    ts_neg(e, h);
    ts_exp(e, e, ctx);
    ts_add_si(h, h, 1, ctx);
    ts_mul(r, e, h, ctx);
    ts_clear(h); ts_clear(e);
}

void ts_psi(ts_t r, const ts_t f, const tsctx_t ctx)
{
    if (ctx->n == 1) {
        ts_scalar_fn(r, f, ctx, cf_psi);
        return;
    }
    ts_t q, df;
    arb_t c0;
    ts_init(q); ts_init(df); arb_init(c0);
    ts_pt(q, f, ctx);
    arb_poly_derivative(df, f, ctx->prec);
    arb_poly_mullow(q, q, df, ctx->n - 1, ctx->prec);
    arb_poly_integral(q, q, ctx->prec);
    arb_poly_truncate(q, ctx->n);
    arb_poly_neg(q, q);
    arb_poly_get_coeff_arb(c0, f, 0);
    cf_psi(c0, c0, ctx->prec);
    arb_poly_set_coeff_arb(q, 0, c0);
    arb_poly_swap(r, q);
    ts_clear(q); ts_clear(df); arb_clear(c0);
}

void ts_mt(ts_t r, const ts_t f, const tsctx_t ctx)
{
    if (ctx->n == 1) {
        ts_scalar_fn(r, f, ctx, cf_mt);
        return;
    }
    ts_t p, s;
    ts_init(p); ts_init(s);
    ts_pt(p, f, ctx);
    ts_mul(p, p, f, ctx);
    ts_psi(s, f, ctx);
    ts_add(r, s, p, ctx);
    ts_clear(p); ts_clear(s);
}

/* ------------------------------------------------------------------ exact rationals */
void fmpq_set_dec(fmpq_t r, const char *s)
{
    fmpz_t num, den, t;
    fmpz_init(num); fmpz_init(den); fmpz_init(t);
    char buf[128];
    int k = 0, frac = -1, neg = 0;
    long ex = 0;
    const char *p = s;
    if (*p == '-') { neg = 1; p++; }
    else if (*p == '+') p++;
    for (; *p && *p != 'e' && *p != 'E' && k < 120; p++) {
        if (*p == '.') { frac = 0; continue; }
        buf[k++] = *p;
        if (frac >= 0) frac++;
    }
    buf[k] = '\0';
    if (*p == 'e' || *p == 'E') ex = atol(p + 1);
    if (fmpz_set_str(num, buf, 10)) { fprintf(stderr, "bad decimal %s\n", s); abort(); }
    if (neg) fmpz_neg(num, num);
    long e = ex - (frac > 0 ? frac : 0);
    fmpz_one(den);
    if (e >= 0) { fmpz_ui_pow_ui(t, 10, e); fmpz_mul(num, num, t); }
    else fmpz_ui_pow_ui(den, 10, -e);
    fmpq_set_fmpz_frac(r, num, den);
    fmpz_clear(num); fmpz_clear(den); fmpz_clear(t);
}

void fmpq_set_double(fmpq_t r, double x)
{
    arf_t a;
    arf_init(a);
    arf_set_d(a, x);
    arf_get_fmpq(r, a);
    arf_clear(a);
}

/* ------------------------------------------------------------------ output */
double arb_lo_d(const arb_t x)
{
    arf_t t;
    arf_init(t);
    arb_get_lbound_arf(t, x, 53);
    double d = arf_get_d(t, ARF_RND_FLOOR);
    arf_clear(t);
    return d;
}

double arb_hi_d(const arb_t x)
{
    arf_t t;
    arf_init(t);
    arb_get_ubound_arf(t, x, 53);
    double d = arf_get_d(t, ARF_RND_CEIL);
    arf_clear(t);
    return d;
}

double arb_abs_ub_d(const arb_t x)
{
    arf_t t;
    arf_init(t);
    arb_get_abs_ubound_arf(t, x, 53);
    double d = arf_get_d(t, ARF_RND_CEIL);
    arf_clear(t);
    return d;
}

double wall_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

double cpu_seconds(void)
{
    struct rusage u, v;                              /* this process and its finished children */
    getrusage(RUSAGE_SELF, &u);
    getrusage(RUSAGE_CHILDREN, &v);
    return u.ru_utime.tv_sec + 1e-6 * u.ru_utime.tv_usec + u.ru_stime.tv_sec + 1e-6 * u.ru_stime.tv_usec
         + v.ru_utime.tv_sec + 1e-6 * v.ru_utime.tv_usec + v.ru_stime.tv_sec + 1e-6 * v.ru_stime.tv_usec;
}

void json_interval(FILE *f, const arb_t x)
{
    fprintf(f, "[%.17g, %.17g]", arb_lo_d(x), arb_hi_d(x));
}

void json_ball(FILE *f, const arb_t x)
{
    char *s = arb_get_str(x, 30, 0);
    json_string(f, s);
    flint_free(s);
}

void json_string(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\')
            fprintf(f, "\\%c", *s);
        else if ((unsigned char) *s < 0x20)
            fprintf(f, "\\u%04x", (unsigned char) *s);
        else
            fputc(*s, f);
    }
    fputc('"', f);
}

static void command_output(char *buf, size_t len, const char *cmd)
{
    buf[0] = '\0';
    FILE *p = popen(cmd, "r");
    if (p == NULL)
        return;
    size_t n = fread(buf, 1, len - 1, p);
    buf[n] = '\0';
    pclose(p);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == ' '))
        buf[--n] = '\0';
}

void json_environment(FILE *f, int argc, char **argv, slong prec, int threads, double wall, double cpu)
{
    char buf[4096];
    time_t now = time(NULL);
    struct tm tm;
    gmtime_r(&now, &tm);
    strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S+00:00", &tm);
    fprintf(f, "\"environment\": {\n  \"utc\": ");
    json_string(f, buf);
    struct utsname u;
    uname(&u);
    snprintf(buf, sizeof buf, "%s-%s-%s", u.sysname, u.release, u.machine);
    fprintf(f, ",\n  \"platform\": ");
    json_string(f, buf);
    cpu_set_t set;
    CPU_ZERO(&set);
    sched_getaffinity(0, sizeof set, &set);
    fprintf(f, ",\n  \"cpu_affinity\": [");
    for (int c = 0, first = 1; c < CPU_SETSIZE; c++)
        if (CPU_ISSET(c, &set)) {
            fprintf(f, first ? "%d" : ", %d", c);
            first = 0;
        }
    double la[3] = {0, 0, 0};
    getloadavg(la, 3);
    fprintf(f, "],\n  \"loadavg\": [%.2f, %.2f, %.2f]", la[0], la[1], la[2]);
    fprintf(f, ",\n  \"flint\": ");
    json_string(f, flint_version);
    fprintf(f, ",\n  \"flint_headers\": ");
    json_string(f, FLINT_VERSION);
    fprintf(f, ",\n  \"gmp\": ");
    json_string(f, gmp_version);
    fprintf(f, ",\n  \"mpfr\": ");
    json_string(f, mpfr_get_version());
    fprintf(f, ",\n  \"compiler\": ");
    json_string(f, __VERSION__);
    command_output(buf, sizeof buf, "git -C " CERT_DIR " rev-parse HEAD 2>/dev/null");
    fprintf(f, ",\n  \"git_revision\": ");
    json_string(f, buf);
    command_output(buf, sizeof buf, "git -C " CERT_DIR " status --porcelain -- . 2>/dev/null");
    fprintf(f, ",\n  \"git_dirty\": %s", buf[0] ? "true" : "false");
    fprintf(f, ",\n  \"argv\": [");
    for (int i = 0; i < argc; i++) {
        if (i)
            fprintf(f, ", ");
        json_string(f, argv[i]);
    }
    fprintf(f, "],\n  \"arb_precision_bits\": %ld", (long) prec);
    fprintf(f, ",\n  \"threads\": %d", threads);
    fprintf(f, ",\n  \"wall_seconds\": %.3f", wall);
    fprintf(f, ",\n  \"cpu_seconds\": %.3f\n}", cpu);
}
