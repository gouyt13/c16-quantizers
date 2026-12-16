/* Validated computation for D3-symmetric sixteen-point quantizers of N(0, I_2) in Arb. Cell masses, first moments and Hessian facet terms are integrals along the edges of
 * the Voronoi cells clipped to [-L, L]^2 (divergence theorem); the omitted parts outside the square
 * are bounded explicitly. The Voronoi topology is computed in floating point at the centre of a
 * parameter box and certified for the whole box. Edge integrals: adaptive Gauss-Legendre rule with
 * a Lagrange remainder bounded by Taylor series (FLINT), or the crude bound length x range. */
#ifndef PLANAR_H
#define PLANAR_H

#include "arbcert.h"
#include <flint/arb_mat.h>

#define PL_L 10                  /* clipping square [-L, L]^2 */
#define PL_KMAX 16
#define PL_NMAX 5

typedef struct {
    int a, b;                    /* number of triangles and of six-point orbits */
    int n;                       /* number of parameters a + 2b */
} pl_family;

pl_family pl_family_get(const char *name);       /* "T5", "T3S1", "T1S2" */

typedef struct {
    pl_family fam;
    int K;
    arb_struct cx[PL_KMAX], cy[PL_KMAX];         /* codewords (balls over the parameter box) */
    int ncons[PL_KMAX];
    int cons[PL_KMAX][PL_KMAX + 4];              /* active constraints of each cell, ccw order */
    slong prec;
} pl_box;

/* Box over the parameter balls P[0..n-1]; returns 0, or 1 if the float topology is degenerate. */
int pl_box_init(pl_box *B, pl_family fam, const arb_struct *P, slong prec);
void pl_box_clear(pl_box *B);

typedef struct {
    int n;                       /* Gauss-Legendre points */
    double tol;
    int max_depth;
    arb_struct *x, *w;
    arb_t ecoef;
    slong prec;
} pl_rule;

void pl_rule_init(pl_rule *R, int n, double tol, slong prec);
void pl_rule_clear(pl_rule *R);

/* Certified cell statistics: masses p, first moments (mx, my), and, if H != NULL, the 2K x 2K
 * Hessian of the per-dimension distortion with respect to the codewords. Returns 0, or 1 if the
 * topology is not certified on the box. */
int pl_cell_stats(arb_struct *p, arb_struct *mx, arb_struct *my, arb_mat_t H, int want_hessian,
                  const pl_box *B, const pl_rule *R);

/* per-dimension distortion D and its gradient G (length 2K) with respect to the codewords */
int pl_distortion_gradient(arb_t D, arb_struct *G, const pl_box *B, const pl_rule *R);

/* Jacobian d codewords / d params (2K x n), exact up to sqrt(3)/2 */
void pl_jacobian(arb_mat_t J, pl_family fam, slong prec);
void pl_param_gradient(arb_struct *g, const arb_mat_t J, const arb_struct *G, slong prec);
void pl_param_hessian(arb_mat_t Hp, const arb_mat_t J, const arb_mat_t H, slong prec);

/* Cholesky in Arb (arb_mat_cho) of the lower triangle of A; returns 1 if every symmetric matrix
 * in it is certainly positive definite; piv[j] = L_jj^2 (the pivots) */
int pl_cholesky(arb_struct *piv, const arb_mat_t A, slong prec);

#endif
