/* Certified cubature for the distortion of the C16 family in Arb.
 * Notation and derivation: the paper, Appendix "Validated Computation for the Sixteen-Point
 * Codes" (reduction, regularity, cubature). a = rho, b = sqrt2 * gamma, beta = b / a,
 * D = 1 - (9 / (2 pi^2)) F, F = sum over pieces of an integral over [0,1]^3. */
#ifndef C16FAM_H
#define C16FAM_H

#include "arbcert.h"

/* named constants of a parameter point; the piece description refers to them by index */
enum {
    K_ZERO, K_m, K_M, K_klo, K_khi, K_klo_m, K_klo_M, K_khi_m, K_khi_M,
    K_a, K_b, K_b2a2, K_dk, K_r2i, K_NUM
};

typedef struct {
    char reg;          /* 'A', 'B' or 'P' */
    /* family 'aligned': only reg, kA and kB are used (kappa-slab between constants kA and kB) */
    int sa, sb;        /* sigma range: constants (K_ZERO, K_m, K_klo_m, ...) */
    int low_m;         /* 1: k2 starts at m; 0: k2 starts at sigma */
    int kA_c, kA;      /* kA = ('s', K_m) if kA_c == 0, else ('c', K_klo / K_khi) */
    int kB_c, kB;      /* kB = ('s', K_M) if kB_c == 0, else ('c', K_klo / K_khi) */
} piece_t;

#define MAX_PIECES 32

enum { FAM_C16, FAM_ALIGNED };

typedef struct {
    int family;                 /* FAM_C16 or FAM_ALIGNED */
    int orient;                 /* +1: beta >= 1, -1: beta <= 1 */
    arb_t c[K_NUM];             /* constants (base values when the parameters are series) */
    slong ni;                   /* 1: parameters are numbers; > 1: series of length ni in a direction s */
    arb_poly_struct cs[K_NUM];  /* the constants as series in s (length <= ni) */
    int npieces;
    piece_t pieces[MAX_PIECES];
    slong prec;
} params_struct;
typedef params_struct params_t[1];

/* outputs of the integrand: D, its partial derivatives in a and b (numbers as parameters), and the
 * Taylor coefficients along s of the D-integrand (series parameters): H = coefficient 2, Tk = k */
enum { OUT_D, OUT_DA, OUT_DB, OUT_H, OUT_T0, OUT_T1, OUT_T2, OUT_T3, OUT_NUM };

/* Parameters from a and beta = b / a (c16 family); returns 0, or 1 if the piece structure is
 * not decided (beta straddles 1 or a breakpoint is not separated). */
int params_init(params_t P, const arb_t a, const arb_t beta, slong prec);
/* the same for family FAM_C16 or FAM_ALIGNED ({0} u A+(a) u P+(b / sqrt2), kappa = (1 + u)/sqrt2) */
int params_init_family(params_t P, const arb_t a, const arb_t beta, int family, slong prec);
/* Single shell plus origin: which = 'A' ({0} u six planar codewords of
 * radius r) or 'P' ({0} u nine product codewords of radius r); same coordinates, one regime. */
void params_init_single(params_t P, const arb_t r, char which, slong prec);
/* Parameters given as series of length ni in a direction s: a(s), beta(s); constants and pieces as
 * in params_init_family, pieces from the base values a(0), beta(0). */
int params_init_series(params_t P, const arb_poly_t a, const arb_poly_t beta, slong ni, int family, slong prec);
void params_clear(params_t P);
void piece_name(char *buf, size_t len, const piece_t *pz);

typedef struct {
    int nouts;
    int outs[OUT_NUM];
    double tol;
    int n;                      /* Gauss-Legendre points per coordinate */
    int init;                   /* initial grid init^3 */
    int max_rounds;
    int verbose;
    long max_active;            /* > 0: give up (return 2) when a piece has more active boxes */
} certify_opts;

typedef struct {
    arb_t F[OUT_NUM];           /* certified enclosure of each integral */
    double gl_width[OUT_NUM];   /* width of the summed rule values (diagnostic) */
    double remainder[OUT_NUM];  /* summed remainder bounds */
    long pieces, boxes, neg_boxes, rounds, evals;
    double seconds;
} certify_result;

void certify_result_init(certify_result *r);
void certify_result_clear(certify_result *r);
/* returns 0 on success, 1 if a piece does not converge, 2 if max_active is exceeded */
int certify(certify_result *res, const params_t P, const certify_opts *o);

void C_D(arb_t r, slong prec);   /* 9 / (2 pi^2) */

/* Floating-point estimate of D for planning only (not a certificate): midpoints of the n-point
 * Gauss-Legendre rule on a fixed grid of k^3 boxes per piece, without remainders. */
double planner_D(const params_t P, int n, int k);

#endif
