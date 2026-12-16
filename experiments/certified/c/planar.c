/* Validated computation for D3-symmetric sixteen-point quantizers of N(0, I_2) in Arb: see planar.h.
 *
 *   mass          p_i = sum_e d_e int_e g(|y|^2) dl,   g(u) = (1 - e^{-u/2}) / (2 pi u)
 *   first moment  m_i = - sum_e n_e int_e phi dl
 * where the edge e lies on {n_e . x = d_e} with outward unit normal n_e. The Hessian of the
 * per-dimension distortion with respect to the codewords is p_i I plus the facet terms
 *   d(p_i c_i - m_i)/dc_j = -(1/|c_j - c_i|) int_{F_ij} (c_i - y)(y - c_j)^T phi dl,
 *   d(p_i c_i - m_i)/dc_i = p_i I + sum_j (1/|c_j - c_i|) int_{F_ij} (c_i - y)(y - c_i)^T phi dl. */
#include "planar.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <flint/fmpz.h>
#include <flint/arb_hypgeom.h>

pl_family pl_family_get(const char *name)
{
    pl_family f = {0, 0, 0};
    if (!strcmp(name, "T5")) { f.a = 5; f.b = 0; }
    else if (!strcmp(name, "T3S1")) { f.a = 3; f.b = 1; }
    else if (!strcmp(name, "T1S2")) { f.a = 1; f.b = 2; }
    else { fprintf(stderr, "unknown family %s\n", name); abort(); }
    f.n = f.a + 2 * f.b;
    return f;
}

/* rotation by 2 pi k / 3: (cos, sin) */
static void rot(arb_t c, arb_t s, int k, slong prec)
{
    if (k == 0) { arb_one(c); arb_zero(s); return; }
    arb_set_si(c, -1);
    arb_mul_2exp_si(c, c, -1);
    arb_sqrt_ui(s, 3, prec);
    arb_mul_2exp_si(s, s, -1);
    if (k == 2) arb_neg(s, s);
}

/* codewords in the order of experiments/numerics/planar/family.py */
static int codewords(arb_struct *cx, arb_struct *cy, pl_family fam, const arb_struct *P, slong prec)
{
    int K = 0;
    arb_t c, s, t;
    arb_init(c); arb_init(s); arb_init(t);
    arb_zero(cx + K); arb_zero(cy + K); K++;
    for (int q = 0; q < fam.a; q++)
        for (int k = 0; k < 3; k++) {
            rot(c, s, k, prec);
            arb_mul(cx + K, P + q, c, prec);
            arb_mul(cy + K, P + q, s, prec);
            K++;
        }
    for (int j = 0; j < fam.b; j++) {
        const arb_struct *x = P + fam.a + 2 * j, *y = P + fam.a + 2 * j + 1;
        for (int k = 0; k < 3; k++) {
            rot(c, s, k, prec);
            arb_mul(cx + K, x, c, prec); arb_mul(t, y, s, prec); arb_sub(cx + K, cx + K, t, prec);
            arb_mul(cy + K, x, s, prec); arb_mul(t, y, c, prec); arb_add(cy + K, cy + K, t, prec);
            K++;
            arb_mul(cx + K, x, c, prec); arb_mul(t, y, s, prec); arb_add(cx + K, cx + K, t, prec);
            arb_mul(cy + K, x, s, prec); arb_mul(t, y, c, prec); arb_sub(cy + K, cy + K, t, prec);
            K++;
        }
    }
    arb_clear(c); arb_clear(s); arb_clear(t);
    return K;
}

/* ------------------------------------------------------------------ float topology */
typedef struct { double v[2]; int c1, c2; double ang; } fvert;

static int cmp_ang(const void *a, const void *b)
{
    double x = ((const fvert *) a)->ang, y = ((const fvert *) b)->ang;
    return (x > y) - (x < y);
}

/* For each cell of the float codebook C, the ordered list of active constraints: j >= 0 is the
 * bisector with codeword j, -1..-4 are the sides x <= L, y <= L, -x <= L, -y <= L (ccw order). */
static int topology(int ncons[], int cons[][PL_KMAX + 4], const double C[][2], int K)
{
    static const double side[4][2] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    for (int i = 0; i < K; i++) {
        double ra[PL_KMAX + 4][2], rb[PL_KMAX + 4];
        int id[PL_KMAX + 4], nr = 0;
        for (int j = 0; j < K; j++) {
            if (j == i) continue;
            ra[nr][0] = C[j][0] - C[i][0];
            ra[nr][1] = C[j][1] - C[i][1];
            rb[nr] = ((C[j][0] * C[j][0] + C[j][1] * C[j][1]) - (C[i][0] * C[i][0] + C[i][1] * C[i][1])) / 2;
            id[nr++] = j;
        }
        for (int q = 0; q < 4; q++) {
            ra[nr][0] = side[q][0]; ra[nr][1] = side[q][1]; rb[nr] = PL_L; id[nr++] = -1 - q;
        }
        fvert V[(PL_KMAX + 4) * (PL_KMAX + 4)];
        int nv = 0;
        for (int x = 0; x < nr; x++)
            for (int y = x + 1; y < nr; y++) {
                double det = ra[x][0] * ra[y][1] - ra[x][1] * ra[y][0];
                if (fabs(det) < 1e-12) continue;
                double v0 = (rb[x] * ra[y][1] - ra[x][1] * rb[y]) / det;
                double v1 = (ra[x][0] * rb[y] - rb[x] * ra[y][0]) / det;
                int ok = 1;
                for (int r = 0; r < nr && ok; r++)
                    if (!(ra[r][0] * v0 + ra[r][1] * v1 <= rb[r] + 1e-9)) ok = 0;
                if (ok) { V[nv].v[0] = v0; V[nv].v[1] = v1; V[nv].c1 = id[x]; V[nv].c2 = id[y]; nv++; }
            }
        if (nv < 3 || nv > PL_KMAX + 4) return 1;      /* no polygon, or more vertices than constraints */
        double cen[2] = {0, 0};
        for (int k = 0; k < nv; k++) { cen[0] += V[k].v[0]; cen[1] += V[k].v[1]; }
        cen[0] /= nv; cen[1] /= nv;
        for (int k = 0; k < nv; k++) V[k].ang = atan2(V[k].v[1] - cen[1], V[k].v[0] - cen[0]);
        qsort(V, nv, sizeof(fvert), cmp_ang);
        ncons[i] = nv;
        for (int k = 0; k < nv; k++) {
            const fvert *a = V + k, *b = V + (k + 1) % nv;
            int common[2], nc = 0;
            int as[2] = {a->c1, a->c2};
            for (int u = 0; u < 2; u++)
                if (as[u] == b->c1 || as[u] == b->c2) common[nc++] = as[u];
            if (nc != 1) return 1;                   /* degenerate Voronoi vertex */
            cons[i][k] = common[0];
        }
    }
    return 0;
}

int pl_box_init(pl_box *B, pl_family fam, const arb_struct *P, slong prec)
{
    B->fam = fam;
    B->prec = prec;
    for (int k = 0; k < PL_KMAX; k++) { arb_init(B->cx + k); arb_init(B->cy + k); }
    B->K = codewords(B->cx, B->cy, fam, P, prec);
    /* float codewords at the centre of the parameter box */
    arb_struct Pm[PL_NMAX], fx[PL_KMAX], fy[PL_KMAX];
    for (int k = 0; k < fam.n; k++) {
        arb_init(Pm + k);
        arb_set_d(Pm + k, arf_get_d(arb_midref(P + k), ARF_RND_NEAR));
    }
    for (int k = 0; k < PL_KMAX; k++) { arb_init(fx + k); arb_init(fy + k); }
    codewords(fx, fy, fam, Pm, prec);
    double C[PL_KMAX][2];
    for (int k = 0; k < B->K; k++) {
        C[k][0] = arf_get_d(arb_midref(fx + k), ARF_RND_NEAR);
        C[k][1] = arf_get_d(arb_midref(fy + k), ARF_RND_NEAR);
    }
    for (int k = 0; k < fam.n; k++) arb_clear(Pm + k);
    for (int k = 0; k < PL_KMAX; k++) { arb_clear(fx + k); arb_clear(fy + k); }
    return topology(B->ncons, B->cons, (const double (*)[2]) C, B->K);
}

void pl_box_clear(pl_box *B)
{
    for (int k = 0; k < PL_KMAX; k++) { arb_clear(B->cx + k); arb_clear(B->cy + k); }
}

/* half-plane a . x <= b of cell i for constraint l */
static void constraint(arb_t ax, arb_t ay, arb_t b, const pl_box *B, int i, int l)
{
    slong prec = B->prec;
    if (l >= 0) {
        arb_t t;
        arb_init(t);
        arb_sub(ax, B->cx + l, B->cx + i, prec);
        arb_sub(ay, B->cy + l, B->cy + i, prec);
        arb_sqr(b, B->cx + l, prec);
        arb_sqr(t, B->cy + l, prec); arb_add(b, b, t, prec);
        arb_sqr(t, B->cx + i, prec); arb_sub(b, b, t, prec);
        arb_sqr(t, B->cy + i, prec); arb_sub(b, b, t, prec);
        arb_mul_2exp_si(b, b, -1);
        arb_clear(t);
        return;
    }
    static const int side[4][2] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    int q = -1 - l;
    arb_set_si(ax, side[q][0]);
    arb_set_si(ay, side[q][1]);
    arb_set_si(b, PL_L);
}

/* certified vertices of cell i: vx[k], vy[k] = intersection of constraints cons[k-1], cons[k];
 * returns 0, or 1 if a determinant is not separated from 0 or a vertex is not strictly inside */
static int cell_vertices(arb_struct *vx, arb_struct *vy, const pl_box *B, int i)
{
    slong prec = B->prec;
    int n = B->ncons[i], bad = 0;
    arb_t a1x, a1y, b1, a2x, a2y, b2, det, t, ax, ay, bb;
    arb_init(a1x); arb_init(a1y); arb_init(b1); arb_init(a2x); arb_init(a2y); arb_init(b2);
    arb_init(det); arb_init(t); arb_init(ax); arb_init(ay); arb_init(bb);
    for (int k = 0; k < n && !bad; k++) {
        constraint(a1x, a1y, b1, B, i, B->cons[i][(k + n - 1) % n]);
        constraint(a2x, a2y, b2, B, i, B->cons[i][k]);
        arb_mul(det, a1x, a2y, prec);
        arb_mul(t, a1y, a2x, prec);
        arb_sub(det, det, t, prec);
        if (arb_contains_zero(det)) { bad = 1; break; }
        arb_mul(vx + k, b1, a2y, prec); arb_mul(t, b2, a1y, prec); arb_sub(vx + k, vx + k, t, prec);
        arb_div(vx + k, vx + k, det, prec);
        arb_mul(vy + k, a1x, b2, prec); arb_mul(t, a2x, b1, prec); arb_sub(vy + k, vy + k, t, prec);
        arb_div(vy + k, vy + k, det, prec);
    }
    for (int k = 0; k < n && !bad; k++) {
        int c1 = B->cons[i][(k + n - 1) % n], c2 = B->cons[i][k];
        for (int l = -4; l < B->K && !bad; l++) {
            if (l == i || l == c1 || l == c2) continue;
            constraint(ax, ay, bb, B, i, l);
            arb_mul(t, ax, vx + k, prec);
            arb_addmul(t, ay, vy + k, prec);
            arb_sub(t, t, bb, prec);
            if (!arb_is_negative(t)) bad = 1;
        }
    }
    arb_clear(a1x); arb_clear(a1y); arb_clear(b1); arb_clear(a2x); arb_clear(a2y); arb_clear(b2);
    arb_clear(det); arb_clear(t); arb_clear(ax); arb_clear(ay); arb_clear(bb);
    return bad;
}

/* ------------------------------------------------------------------ edge rule */
void pl_rule_init(pl_rule *R, int n, double tol, slong prec)
{
    if (!(tol > 0) || !isfinite(tol)) { fprintf(stderr, "pl_rule_init: the tolerance must be positive and finite\n"); abort(); }
    R->n = n; R->tol = tol; R->max_depth = 24; R->prec = prec;
    R->x = _arb_vec_init(n);
    R->w = _arb_vec_init(n);
    for (int k = 0; k < n; k++)
        arb_hypgeom_legendre_p_ui_root(R->x + k, R->w + k, n, k, prec);
    fmpz_t f, num, den;
    fmpz_init(f); fmpz_init(num); fmpz_init(den);
    fmpz_fac_ui(f, n);
    fmpz_pow_ui(num, f, 4);
    fmpz_fac_ui(f, 2 * n);
    fmpz_mul(den, f, f);
    fmpz_mul_ui(den, den, 2 * n + 1);
    arb_init(R->ecoef);
    arb_fmpz_div_fmpz(R->ecoef, num, den, prec);
    fmpz_clear(f); fmpz_clear(num); fmpz_clear(den);
}

void pl_rule_clear(pl_rule *R)
{
    _arb_vec_clear(R->x, R->n);
    _arb_vec_clear(R->w, R->n);
    arb_clear(R->ecoef);
}

#define NCOMP_MAX 8
typedef void (*edge_fn)(ts_struct *out, const ts_t yx, const ts_t yy, const tsctx_t ctx, const void *data);

/* phi(y) = exp(-|y|^2 / 2) / (2 pi) */
static void ts_phi(ts_t r, const ts_t yx, const ts_t yy, const tsctx_t ctx)
{
    ts_t u;
    arb_t tp;
    ts_init(u); arb_init(tp);
    ts_sqr(u, yx, ctx);
    ts_sqr(r, yy, ctx);
    ts_add(u, u, r, ctx);
    ts_mul_d(u, u, -0.5, ctx);
    ts_exp(r, u, ctx);
    arb_const_pi(tp, ctx->prec);
    arb_mul_2exp_si(tp, tp, 1);
    ts_div_arb(r, r, tp, ctx);
    ts_clear(u); arb_clear(tp);
}

/* g(y) = (1 - exp(-|y|^2 / 2)) / (2 pi |y|^2) */
static void ts_g(ts_t r, const ts_t yx, const ts_t yy, const tsctx_t ctx)
{
    ts_t u, e;
    arb_t tp;
    ts_init(u); ts_init(e); arb_init(tp);
    ts_sqr(u, yx, ctx);
    ts_sqr(e, yy, ctx);
    ts_add(u, u, e, ctx);
    ts_mul_d(e, u, -0.5, ctx);
    ts_exp(e, e, ctx);
    ts_si_sub(e, 1, e, ctx);
    arb_const_pi(tp, ctx->prec);
    arb_mul_2exp_si(tp, tp, 1);
    ts_mul_arb(u, u, tp, ctx);
    ts_div(r, e, u, ctx);
    ts_clear(u); ts_clear(e); arb_clear(tp);
}

static void fn_phi(ts_struct *out, const ts_t yx, const ts_t yy, const tsctx_t ctx, const void *data)
{
    (void) data;
    ts_phi(out, yx, yy, ctx);
}

static void fn_phi_g(ts_struct *out, const ts_t yx, const ts_t yy, const tsctx_t ctx, const void *data)
{
    (void) data;
    ts_phi(out, yx, yy, ctx);
    ts_g(out + 1, yx, yy, ctx);
}

typedef struct { const arb_struct *cix, *ciy, *cjx, *cjy; } quad_data;

/* phi times u_a v_b and u_a w_b with u = -(y - c_i), v = y - c_i, w = y - c_j */
static void fn_quad(ts_struct *out, const ts_t yx, const ts_t yy, const tsctx_t ctx, const void *data)
{
    const quad_data *q = data;
    ts_t f, ux, uy, vx, vy, wx, wy, t;
    ts_init(f); ts_init(ux); ts_init(uy); ts_init(vx); ts_init(vy); ts_init(wx); ts_init(wy); ts_init(t);
    ts_phi(f, yx, yy, ctx);
    arb_t c;
    arb_init(c);
    arb_neg(c, q->cix); ts_add_arb(vx, yx, c, ctx);
    arb_neg(c, q->ciy); ts_add_arb(vy, yy, c, ctx);
    ts_neg(ux, vx); ts_neg(uy, vy);
    arb_neg(c, q->cjx); ts_add_arb(wx, yx, c, ctx);
    arb_neg(c, q->cjy); ts_add_arb(wy, yy, c, ctx);
    const ts_struct *U[2] = {ux, uy}, *V[2] = {vx, vy}, *W[2] = {wx, wy};
    int k = 0;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) { ts_mul(t, U[a], V[b], ctx); ts_mul(out + k++, t, f, ctx); }
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) { ts_mul(t, U[a], W[b], ctx); ts_mul(out + k++, t, f, ctx); }
    arb_clear(c);
    ts_clear(f); ts_clear(ux); ts_clear(uy); ts_clear(vx); ts_clear(vy); ts_clear(wx); ts_clear(wy); ts_clear(t);
}

/* y(t) = A + t (B - A) for t in the ball T (as series of the context) */
static void edge_point(ts_t yx, ts_t yy, const ts_t T, const arb_t Ax, const arb_t Ay,
                       const arb_t Bx, const arb_t By, const tsctx_t ctx)
{
    arb_t d;
    arb_init(d);
    arb_sub(d, Bx, Ax, ctx->prec);
    ts_mul_arb(yx, T, d, ctx);
    ts_add_arb(yx, yx, Ax, ctx);
    arb_sub(d, By, Ay, ctx->prec);
    ts_mul_arb(yy, T, d, ctx);
    ts_add_arb(yy, yy, Ay, ctx);
    arb_clear(d);
}

static double width(const arb_t x)
{
    return arb_is_finite(x) ? arb_hi_d(x) - arb_lo_d(x) : INFINITY;
}

/* enclosures of int_{t0}^{t1} f(y(t)) dt: the narrower of (t1 - t0) x range and the n-point rule
 * with its remainder ecoef (t1 - t0)^(2n+1) sup |f^(2n)/(2n)!| */
static void piece(arb_struct *out, int m, const pl_rule *R, edge_fn fn, const void *data,
                  const arb_t Ax, const arb_t Ay, const arb_t Bx, const arb_t By, double t0, double t1)
{
    slong prec = R->prec;
    int n = R->n;
    tsctx_t one, ser;
    one->n = 1; one->prec = prec;
    ser->n = 2 * n + 1; ser->prec = prec;
    ts_t T, yx, yy, vals[NCOMP_MAX];
    arb_t h, Tb, g, e, t;
    arf_t lo, hi;
    ts_init(T); ts_init(yx); ts_init(yy);
    for (int q = 0; q < m; q++) ts_init(vals[q]);
    arb_init(h); arb_init(Tb); arb_init(g); arb_init(e); arb_init(t);
    arf_init(lo); arf_init(hi);
    arb_set_d(h, t1 - t0);                          /* exact: dyadic pieces */
    arf_set_d(lo, t0);
    arf_set_d(hi, t1);
    arb_set_interval_arf(Tb, lo, hi, prec);
    /* crude */
    arb_struct crude[NCOMP_MAX], sums[NCOMP_MAX];
    for (int q = 0; q < m; q++) { arb_init(crude + q); arb_init(sums + q); }
    ts_set_arb(T, Tb);
    edge_point(yx, yy, T, Ax, Ay, Bx, By, one);
    cert_fail_reset();
    fn((ts_struct *) vals, yx, yy, one, data);
    int fail_crude = cert_fail_seen();              /* an operation could not be certified on the piece */
    for (int q = 0; q < m; q++) {
        ts_coeff(crude + q, vals[q], 0);
        arb_mul(crude + q, crude + q, h, prec);
        if (fail_crude) arb_indeterminate(crude + q);
    }
    cert_fail_reset();
    /* rule */
    for (int k = 0; k < n; k++) {
        arb_add_ui(t, R->x + k, 1, prec);
        arb_mul(t, t, h, prec);
        arb_mul_2exp_si(t, t, -1);
        { arb_t u0; arb_init(u0); arb_set_d(u0, t0); arb_add(t, t, u0, prec); arb_clear(u0); }
        ts_set_arb(T, t);
        edge_point(yx, yy, T, Ax, Ay, Bx, By, one);
        fn((ts_struct *) vals, yx, yy, one, data);
        for (int q = 0; q < m; q++) {
            ts_coeff(g, vals[q], 0);
            arb_addmul(sums + q, g, R->w + k, prec);
        }
    }
    /* remainder */
    ts_var(T, Tb, ser);
    edge_point(yx, yy, T, Ax, Ay, Bx, By, ser);
    fn((ts_struct *) vals, yx, yy, ser, data);
    int fail_rule = cert_fail_seen();               /* at a node or in the series of the remainder */
    arb_pow_ui(t, h, 2 * n + 1, prec);
    arb_mul(t, t, R->ecoef, prec);
    for (int q = 0; q < m; q++) {
        arb_mul(g, sums + q, h, prec);
        arb_mul_2exp_si(g, g, -1);
        ts_coeff(e, vals[q], 2 * n);
        arb_get_abs_ubound_arf(hi, e, prec);
        arb_set_arf(e, hi);
        arb_mul(e, e, t, prec);
        arb_add_error(g, e);
        if (fail_rule) arb_indeterminate(g);
        if (width(g) <= width(crude + q)) arb_set(out + q, g);
        else arb_set(out + q, crude + q);
    }
    for (int q = 0; q < m; q++) { arb_clear(crude + q); arb_clear(sums + q); ts_clear(vals[q]); }
    ts_clear(T); ts_clear(yx); ts_clear(yy);
    arb_clear(h); arb_clear(Tb); arb_clear(g); arb_clear(e); arb_clear(t);
    arf_clear(lo); arf_clear(hi);
}

typedef struct { double t0, t1; int depth; arb_struct v[NCOMP_MAX]; } stack_item;

/* int_0^1 f(y(t)) dt for the m components. A piece is bisected while its enclosure is wider than
 * tol (t1 - t0) / scale and bisection narrows it (the children's widths sum to less than 0.9 of the
 * parent's) or the parent has no enclosure, down to the depth limit. Returns 1 if a piece at the depth
 * limit has a component without a finite enclosure: the caller then discards tot. A finite enclosure
 * wider than the tolerance is not a failure. */
static int integrate(arb_struct *tot, int m, const pl_rule *R, edge_fn fn, const void *data,
                      const arb_t Ax, const arb_t Ay, const arb_t Bx, const arb_t By, double scale)
{
    slong prec = R->prec;
    int cap = 64, top = 0;
    stack_item *S = malloc(cap * sizeof(stack_item));
    for (int q = 0; q < m; q++) arb_zero(tot + q);
    S[top].t0 = 0.0; S[top].t1 = 1.0; S[top].depth = 0;
    for (int q = 0; q < m; q++) arb_init(S[top].v + q);
    piece(S[top].v, m, R, fn, data, Ax, Ay, Bx, By, 0.0, 1.0);
    top++;
    arb_struct left[NCOMP_MAX], right[NCOMP_MAX];
    for (int q = 0; q < m; q++) { arb_init(left + q); arb_init(right + q); }
    int dead = 0;
    while (top) {
        stack_item it = S[--top];
        double lim = R->tol * (it.t1 - it.t0) / fmax(scale, 1e-300);
        double wid[NCOMP_MAX];
        int over = 0;
        for (int q = 0; q < m; q++) { wid[q] = width(it.v + q); if (wid[q] > lim) over = 1; }
        if (!dead && it.depth < R->max_depth && over) {
            double tm = 0.5 * (it.t0 + it.t1);
            piece(left, m, R, fn, data, Ax, Ay, Bx, By, it.t0, tm);
            piece(right, m, R, fn, data, Ax, Ay, Bx, By, tm, it.t1);
            int narrows = 0;
            for (int q = 0; q < m; q++) {
                double cw = width(left + q) + width(right + q);
                if (wid[q] > lim && (cw < 0.9 * wid[q] || !isfinite(wid[q]))) narrows = 1;   /* a piece without an enclosure is always bisected */
            }
            if (narrows) {
                if (top + 2 > cap) { cap *= 2; S = realloc(S, cap * sizeof(stack_item)); if (!S) abort(); }
                stack_item *L = S + top++, *Rr = S + top++;
                L->t0 = it.t0; L->t1 = tm; L->depth = it.depth + 1;
                Rr->t0 = tm; Rr->t1 = it.t1; Rr->depth = it.depth + 1;
                for (int q = 0; q < m; q++) {
                    arb_init(L->v + q); arb_set(L->v + q, left + q);
                    arb_init(Rr->v + q); arb_set(Rr->v + q, right + q);
                }
                for (int q = 0; q < m; q++) arb_clear(it.v + q);
                continue;
            }
        }
        for (int q = 0; q < m; q++) {
            if (!arb_is_finite(it.v + q)) dead = 1;
            arb_add(tot + q, tot + q, it.v + q, prec);
            arb_clear(it.v + q);
        }
    }
    for (int q = 0; q < m; q++) { arb_clear(left + q); arb_clear(right + q); }
    free(S);
    return dead;
}

/* ------------------------------------------------------------------ cell statistics */
static void arb_interval_d(arb_t r, double lo, double hi, slong prec)
{
    arf_t a, b;
    arf_init(a); arf_init(b);
    arf_set_d(a, lo); arf_set_d(b, hi);
    arb_set_interval_arf(r, a, b, prec);
    arf_clear(a); arf_clear(b);
}

int pl_cell_stats(arb_struct *p, arb_struct *mx, arb_struct *my, arb_mat_t H, int want_hessian,
                  const pl_box *B, const pl_rule *R)
{
    slong prec = B->prec;
    int K = B->K;
    arb_struct vx[PL_KMAX + 4], vy[PL_KMAX + 4], dsum[PL_KMAX];
    for (int k = 0; k < PL_KMAX + 4; k++) { arb_init(vx + k); arb_init(vy + k); }
    for (int i = 0; i < K; i++) { arb_zero(p + i); arb_zero(mx + i); arb_zero(my + i); arb_init(dsum + i); }
    if (want_hessian) arb_mat_zero(H);
    arb_t ax, ay, b, na, nx, ny, d, len, t, Iphi, Ig, tp;
    arb_struct v[NCOMP_MAX];
    arb_init(ax); arb_init(ay); arb_init(b); arb_init(na); arb_init(nx); arb_init(ny); arb_init(d);
    arb_init(len); arb_init(t); arb_init(Iphi); arb_init(Ig); arb_init(tp);
    for (int q = 0; q < NCOMP_MAX; q++) arb_init(v + q);
    arb_const_pi(tp, prec);
    arb_mul_2exp_si(tp, tp, 1);                     /* 2 pi */
    int bad = 0;
    for (int i = 0; i < K && !bad; i++) {
        if (cell_vertices(vx, vy, B, i)) { bad = 1; break; }
        int n = B->ncons[i];
        for (int k = 0; k < n; k++) {
            int l = B->cons[i][k];
            const arb_struct *Ax = vx + k, *Ay = vy + k, *Bx = vx + (k + 1) % n, *By = vy + (k + 1) % n;
            constraint(ax, ay, b, B, i, l);
            arb_sqr(na, ax, prec); arb_sqr(t, ay, prec); arb_add(na, na, t, prec); arb_sqrt(na, na, prec);
            arb_div(nx, ax, na, prec); arb_div(ny, ay, na, prec); arb_div(d, b, na, prec);
            arb_sub(len, Bx, Ax, prec); arb_sqr(len, len, prec);
            arb_sub(t, By, Ay, prec); arb_sqr(t, t, prec); arb_add(len, len, t, prec); arb_sqrt(len, len, prec);
            if (!arb_is_finite(na) || !arb_is_positive(na) || !arb_is_finite(len)) { bad = 1; break; }   /* the normal and the length */
            double scale = arb_hi_d(len);
            if (l >= 0 && arb_contains_zero(d) && arb_abs_ub_d(d) < 1e-12) {
                if (integrate(v, 1, R, fn_phi, NULL, Ax, Ay, Bx, By, scale)) { bad = 1; break; }
                arb_mul(Iphi, v, len, prec);
                arb_interval_d(Ig, 0.0, 1.0, prec);  /* 0 <= g <= 1/(4 pi) */
                arb_div(Ig, Ig, tp, prec);
                arb_mul_2exp_si(Ig, Ig, -1);
                arb_mul(Ig, Ig, len, prec);
            } else {
                if (integrate(v, 2, R, fn_phi_g, NULL, Ax, Ay, Bx, By, scale)) { bad = 1; break; }
                arb_mul(Iphi, v, len, prec);
                arb_mul(Ig, v + 1, len, prec);
            }
            arb_addmul(p + i, d, Ig, prec);
            arb_submul(mx + i, nx, Iphi, prec);
            arb_submul(my + i, ny, Iphi, prec);
            arb_addmul(dsum + i, d, Iphi, prec);
            if (want_hessian && l >= 0) {
                quad_data qd = {B->cx + i, B->cy + i, B->cx + l, B->cy + l};
                if (integrate(v, 8, R, fn_quad, &qd, Ax, Ay, Bx, By, scale)) { bad = 1; break; }
                for (int q = 0; q < 8; q++) { arb_mul(v + q, v + q, len, prec); arb_div(v + q, v + q, na, prec); }
                for (int r = 0; r < 2; r++)
                    for (int c = 0; c < 2; c++) {
                        arb_add(arb_mat_entry(H, 2 * i + r, 2 * i + c), arb_mat_entry(H, 2 * i + r, 2 * i + c), v + 2 * r + c, prec);
                        arb_sub(arb_mat_entry(H, 2 * i + r, 2 * l + c), arb_mat_entry(H, 2 * i + r, 2 * l + c), v + 4 + 2 * r + c, prec);
                    }
            }
        }
    }
    if (!bad && want_hessian) {
        /* Facet integrals outside the square (including facets that do not meet it): on a line at
         * distance d from the origin, with |y|^2 = d^2 + s^2 >= L^2 there,
         *   |u_a v_b| phi <= (2|y|^2 + 2R^2) e^{-L^2/4} e^{-(d^2 + s^2)/4} / (2 pi),
         * and int (2 d^2 + 2 s^2 + 2R^2) e^{-(d^2+s^2)/4} ds <= (16/e + 4R^2) sqrt(pi) + 8 sqrt(pi),
         * using 2 d^2 e^{-d^2/4} <= 8/e. Divided by |c_j - c_i| as in the facet terms. */
        double R2 = 0;
        for (int k = 0; k < K; k++) {
            arb_sqr(t, B->cx + k, prec); arb_addmul(t, B->cy + k, B->cy + k, prec);
            R2 = fmax(R2, arb_hi_d(t));
        }
        arb_t num, e1;
        arb_init(num); arb_init(e1);
        arb_set_si(num, -PL_L * PL_L);
        arb_mul_2exp_si(num, num, -2);
        arb_exp(num, num, prec);
        arb_div(num, num, tp, prec);
        arb_const_sqrt_pi(t, prec);
        arb_mul(num, num, t, prec);
        arb_one(e1); arb_exp(e1, e1, prec);
        arb_set_ui(t, 16); arb_div(t, t, e1, prec);
        arb_set_d(e1, R2); arb_mul_ui(e1, e1, 4, prec); arb_add(t, t, e1, prec);
        arb_add_ui(t, t, 8, prec);
        arb_mul(num, num, t, prec);
        for (int i = 0; i < K; i++)
            for (int l = 0; l < K; l++) {
                if (l == i) continue;
                constraint(ax, ay, b, B, i, l);
                arb_sqr(na, ax, prec); arb_sqr(t, ay, prec); arb_add(na, na, t, prec); arb_sqrt(na, na, prec);
                double nlo = arb_lo_d(na);
                if (!arb_is_finite(na) || !(nlo > 0)) { bad = 1; continue; }   /* the bound divides by a positive lower end */
                arb_set_d(t, nlo);
                arb_div(t, num, t, prec);
                mag_t eps;
                mag_init(eps);
                arb_get_mag(eps, t);
                for (int r = 0; r < 2; r++)
                    for (int c = 0; c < 2; c++) {
                        arb_add_error_mag(arb_mat_entry(H, 2 * i + r, 2 * i + c), eps);
                        arb_add_error_mag(arb_mat_entry(H, 2 * i + r, 2 * l + c), eps);
                    }
                mag_clear(eps);
            }
        arb_clear(num); arb_clear(e1);
    }
    if (!bad) {
        /* mass (TP) and E|X|^2 (T2) outside the square: TP = 4 phi1 / L, T2 = 4 phi1 (L + 2/L),
         * phi1 the standard normal density at L */
        arb_t phi1, TP, T2;
        arb_init(phi1); arb_init(TP); arb_init(T2);
        arb_set_si(phi1, -PL_L * PL_L);
        arb_mul_2exp_si(phi1, phi1, -1);
        arb_exp(phi1, phi1, prec);
        arb_const_pi(t, prec); arb_mul_2exp_si(t, t, 1); arb_sqrt(t, t, prec);
        arb_div(phi1, phi1, t, prec);
        arb_mul_ui(TP, phi1, 4, prec); arb_div_ui(TP, TP, PL_L, prec);
        arb_set_ui(T2, 2); arb_div_ui(T2, T2, PL_L, prec); arb_add_ui(T2, T2, PL_L, prec);
        arb_mul(T2, T2, phi1, prec); arb_mul_ui(T2, T2, 4, prec);
        double tpu = arb_hi_d(TP), t2u = arb_hi_d(T2);
        for (int i = 0; i < K; i++) {
            arb_interval_d(t, 0.0, tpu, prec); arb_add(p + i, p + i, t, prec);
            arb_interval_d(t, -t2u, t2u, prec);
            arb_add(mx + i, mx + i, t, prec);
            arb_add(my + i, my + i, t, prec);
        }
        if (want_hessian)
            for (int i = 0; i < K; i++)
                for (int r = 0; r < 2; r++)
                    arb_add(arb_mat_entry(H, 2 * i + r, 2 * i + r), arb_mat_entry(H, 2 * i + r, 2 * i + r), p + i, prec);
        arb_clear(phi1); arb_clear(TP); arb_clear(T2);
    }
    for (int k = 0; k < PL_KMAX + 4; k++) { arb_clear(vx + k); arb_clear(vy + k); }
    for (int i = 0; i < K; i++) arb_clear(dsum + i);
    arb_clear(ax); arb_clear(ay); arb_clear(b); arb_clear(na); arb_clear(nx); arb_clear(ny); arb_clear(d);
    arb_clear(len); arb_clear(t); arb_clear(Iphi); arb_clear(Ig); arb_clear(tp);
    for (int q = 0; q < NCOMP_MAX; q++) arb_clear(v + q);
    return bad;
}

int pl_distortion_gradient(arb_t D, arb_struct *G, const pl_box *B, const pl_rule *R)
{
    slong prec = B->prec;
    int K = B->K;
    arb_struct p[PL_KMAX], mx[PL_KMAX], my[PL_KMAX];
    for (int i = 0; i < K; i++) { arb_init(p + i); arb_init(mx + i); arb_init(my + i); }
    arb_mat_t dummy;
    arb_mat_init(dummy, 1, 1);
    int bad = pl_cell_stats(p, mx, my, dummy, 0, B, R);
    arb_t t, u;
    arb_init(t); arb_init(u);
    arb_one(D);
    for (int i = 0; i < K && !bad; i++) {
        const arb_struct *cx = B->cx + i, *cy = B->cy + i;
        arb_mul(t, cx, mx + i, prec); arb_addmul(t, cy, my + i, prec);
        arb_sub(D, D, t, prec);
        arb_sqr(t, cx, prec); arb_sqr(u, cy, prec); arb_add(t, t, u, prec);
        arb_mul(t, t, p + i, prec); arb_mul_2exp_si(t, t, -1);
        arb_add(D, D, t, prec);
        arb_mul(G + 2 * i, p + i, cx, prec); arb_sub(G + 2 * i, G + 2 * i, mx + i, prec);
        arb_mul(G + 2 * i + 1, p + i, cy, prec); arb_sub(G + 2 * i + 1, G + 2 * i + 1, my + i, prec);
    }
    arb_clear(t); arb_clear(u);
    arb_mat_clear(dummy);
    for (int i = 0; i < K; i++) { arb_clear(p + i); arb_clear(mx + i); arb_clear(my + i); }
    return bad;
}

void pl_jacobian(arb_mat_t J, pl_family fam, slong prec)
{
    arb_struct e[PL_NMAX], cx[PL_KMAX], cy[PL_KMAX];
    for (int k = 0; k < PL_NMAX; k++) arb_init(e + k);
    for (int k = 0; k < PL_KMAX; k++) { arb_init(cx + k); arb_init(cy + k); }
    for (int k = 0; k < fam.n; k++) {
        for (int q = 0; q < fam.n; q++) arb_set_si(e + q, q == k);
        int K = codewords(cx, cy, fam, e, prec);
        for (int i = 0; i < K; i++) {
            arb_set(arb_mat_entry(J, 2 * i, k), cx + i);
            arb_set(arb_mat_entry(J, 2 * i + 1, k), cy + i);
        }
    }
    for (int k = 0; k < PL_NMAX; k++) arb_clear(e + k);
    for (int k = 0; k < PL_KMAX; k++) { arb_clear(cx + k); arb_clear(cy + k); }
}

void pl_param_gradient(arb_struct *g, const arb_mat_t J, const arb_struct *G, slong prec)
{
    for (slong k = 0; k < arb_mat_ncols(J); k++) {
        arb_zero(g + k);
        for (slong r = 0; r < arb_mat_nrows(J); r++)
            arb_addmul(g + k, arb_mat_entry(J, r, k), G + r, prec);
    }
}

void pl_param_hessian(arb_mat_t Hp, const arb_mat_t J, const arb_mat_t H, slong prec)
{
    slong n = arb_mat_ncols(J), m = arb_mat_nrows(J);
    arb_t t;
    arb_init(t);
    arb_mat_zero(Hp);
    for (slong r = 0; r < m; r++)
        for (slong c = 0; c < m; c++) {
            const arb_struct *v = arb_mat_entry(H, r, c);
            if (arb_is_zero(v)) continue;
            for (slong a = 0; a < n; a++) {
                if (arb_is_zero(arb_mat_entry(J, r, a))) continue;
                for (slong b = 0; b < n; b++) {
                    if (arb_is_zero(arb_mat_entry(J, c, b))) continue;
                    arb_mul(t, arb_mat_entry(J, r, a), v, prec);
                    arb_addmul(arb_mat_entry(Hp, a, b), t, arb_mat_entry(J, c, b), prec);
                }
            }
        }
    arb_clear(t);
}

int pl_cholesky(arb_struct *piv, const arb_mat_t A, slong prec)
{
    slong n = arb_mat_nrows(A);
    arb_mat_t L;
    arb_mat_init(L, n, n);
    int ok = arb_mat_cho(L, A, prec);
    for (slong j = 0; j < n; j++) {
        if (ok) arb_sqr(piv + j, arb_mat_entry(L, j, j), prec);
        else arb_indeterminate(piv + j);
    }
    arb_mat_clear(L);
    return ok;
}
