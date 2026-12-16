/* Floating-point planner of the global quadtree for Theorem thm:cert-global (not part of the proof).
 *
 * It chooses the boxes of the quadtree in (a, b) on the far-field window, outside the image of the inner box, and a
 * cubature tolerance for each corner, from floating-point values of D. The program family_global_outer then certifies
 * the corner values in Arb and accepts a box only if the semiconcavity bound of its certified corner values exceeds U.
 *
 * Floating-point D: for 0.72 < b/a < 1.40, the Gauss-Legendre rule with 24 nodes per coordinate on the eight pieces
 * of the boundary-aligned coordinates (sigma, k_2, kappa) of Appendix sec:reduction;
 * elsewhere planner_D of c16fam.c (midpoints of the 8-point rule on 2^3 boxes per piece), with b moved off the
 * structure values of b/a.
 * A box is planned if the bound of its floating-point corner values (as in the certificate: bilinear part on an
 * 8 x 8 grid of sub-squares, minus the semiconcavity term) exceeds U by (safety - 1) pen + 1e-12, where
 * pen = (r_a^2 + r_b^2) / 4; otherwise it is cut into four. The tolerance of a corner is the smallest of
 * max(1e-11, 2 gap) over its boxes, at most 1e-3.
 *
 * Usage: family_global_plan --farfield F --inner F --out plan.json [--n0 8] [--min-width 1e-6] [--safety 1.25] */
#include "c16fam.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define KSUB 8
#define NGL 24
static const double TOL_MAX = 1e-3, TOL_MIN = 1e-11, SEP = 1e-7;
static double GLX[NGL], GLW[NGL];          /* Gauss-Legendre nodes and weights on [0, 1] */

static void gauss_legendre(void)
{
    for (int i = 0; i < NGL; i++) {
        double x = cos(M_PI * (i + 0.75) / (NGL + 0.5)), dp = 1;
        for (int it = 0; it < 100; it++) {
            double p0 = 1, p1 = x;
            for (int k = 2; k <= NGL; k++) { double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
            dp = NGL * (x * p1 - p0) / (x * x - 1);
            double dx = p1 / dp; x -= dx;
            if (fabs(dx) < 1e-16) break;
        }
        GLX[i] = (x + 1) / 2; GLW[i] = 1 / ((1 - x * x) * dp * dp);
    }
}

static double Psi(double t) { return 0.75 * sqrt(2 * M_PI) * erfc(t / M_SQRT2) + 0.5 * t * exp(-t * t / 2); }
static void theta_q(double k, double *c, double *J)
{
    double T = (M_SQRT2 / k - 1) / sqrt(3.0), cs = 1 / sqrt(1 + T * T);
    *c = cs / (M_SQRT2 * k); *J = M_SQRT2 / (sqrt(3.0) * k * k * (1 + T * T));
}
/* D by the rule of the boundary-aligned coordinates; needs 1/(2 sqrt2) < min(a/b, b/a) - 1/(2 sqrt2) and a != b */
static double reference_D(double a, double b)
{
    const double m = 1 / (2 * M_SQRT2), M = M_SQRT2;
    double klo = fmin(a / b, b / a), khi = fmax(a / b, b / a), s1 = klo - m, s2 = khi - m, tot = 0;
    /* regime (0 A, 1 B, 2 P), sigma range, lower end of k_2 (0: m, 1: sigma), kappa ends as constant c or sigma + c */
    struct { int reg; double sa, sb; int low; int ka_s; double ka; int kb_s; double kb; } pc[8] = {
        {0, 0, m, 0, 1, m, 0, klo}, {0, m, s1, 1, 1, m, 0, klo}, {1, 0, m, 0, 0, klo, 0, khi}, {1, m, s1, 1, 0, klo, 0, khi},
        {1, s1, s2, 1, 1, m, 0, khi}, {2, 0, m, 0, 0, khi, 1, M}, {2, m, s2, 1, 0, khi, 1, M}, {2, s2, M, 1, 1, m, 1, M}};
    for (int p = 0; p < 8; p++) for (int i = 0; i < NGL; i++) for (int j = 0; j < NGL; j++) for (int l = 0; l < NGL; l++) {
        double sig = pc[p].sa + GLX[i] * (pc[p].sb - pc[p].sa), k2lo = pc[p].low ? sig : m, k2 = k2lo + GLX[j] * (M - k2lo);
        double kA = pc[p].ka_s ? sig + pc[p].ka : pc[p].ka, kB = pc[p].kb_s ? sig + pc[p].kb : pc[p].kb, kap = kA + GLX[l] * (kB - kA);
        double jac = (pc[p].sb - pc[p].sa) * (M - k2lo) * (kB - kA), k1 = kap - sig, c1, J1, c2, J2;
        theta_q(k1, &c1, &J1); theta_q(k2, &c2, &J2);
        double r12 = c1 / c2, t = r12 * sig / k2, hA = c1 / sqrt(1 + t * t);
        double wt = 2 * t / ((1 + t * t) * (1 + t * t)) * (r12 / k2) * J1 * J2 * jac * GLW[i] * GLW[j] * GLW[l], G;
        double GA = 2 * a * hA * Psi(a / (2 * hA)), GP = 2 * b * kap * hA * Psi(b / (2 * kap * hA));
        if (pc[p].reg == 0) G = GA;
        else if (pc[p].reg == 2) G = GP;
        else if (b > a) { double ds = 2 * hA * (b * kap - a), r = (b * b - a * a) / ds; G = GA + ds * Psi(r); }
        else { double ds = 2 * hA * (a - b * kap), r = (a * a - b * b) / ds; G = GP + ds * Psi(r); }
        tot += G * wt;
    }
    return 1 - 9 / (2 * M_PI * M_PI) * tot;
}
static double off_structure(double a, double b)
{
    const double root = (0.75 * M_SQRT2 + sqrt(41.0 / 8)) / 2, base[4] = {M_SQRT2, root, 1.25 * M_SQRT2, 2 * M_SQRT2};
    double bt = b / a;
    for (int i = 0; i < 8; i++) {
        double s = i < 4 ? base[i] : 1 / base[i - 4];
        if (fabs(bt / s - 1) < SEP) return a * s * (bt >= s ? 1 + 2 * SEP : 1 - 2 * SEP);
    }
    return b;
}
static double float_D(double a, double b)
{
    double bt = b / a, v = NAN;
    if (0.72 < bt && bt < 1.40) return reference_D(a, fabs(bt - 1) > 1e-12 ? b : b * (1 + 1e-11));
    double b0 = off_structure(a, b);
    arb_t A, B, beta; arb_init(A); arb_init(B); arb_init(beta);
    for (int k = 0; k < 8; k++) {
        double bb = b0 * (1 + k * ldexp(1.0, -30));
        arb_set_d(A, a); arb_set_d(B, bb);
        if (a == bb) arb_one(beta); else arb_div(beta, B, A, 128);
        params_t P;
        int amb = params_init_family(P, A, beta, FAM_C16, 128);
        if (!amb) v = planner_D(P, 8, 2);
        params_clear(P);
        if (!amb) break;
    }
    arb_clear(A); arb_clear(B); arb_clear(beta);
    return v;
}

/* corner values with a cache; a corner also carries the tolerance that its boxes need */
typedef struct { double a, b, D, tol; } vert_t;
static vert_t *VT; static long NV, CAPV;
static long vertex(double a, double b)
{
    for (long i = NV - 1; i >= 0; i--) if (VT[i].a == a && VT[i].b == b) return i;
    if (NV == CAPV) { CAPV = CAPV ? 2 * CAPV : 4096; VT = realloc(VT, CAPV * sizeof(vert_t)); }
    VT[NV].a = a; VT[NV].b = b; VT[NV].D = float_D(a, b); VT[NV].tol = INFINITY;
    return NV++;
}
static int cmp_vert(const void *x, const void *y)
{
    const vert_t *p = x, *q = y;
    return p->a < q->a ? -1 : p->a > q->a ? 1 : p->b < q->b ? -1 : p->b > q->b;
}
/* bound of a box from its corner values (a0,b0), (a1,b0), (a0,b1), (a1,b1): as box_lower of the certificate */
static double box_lower(const double *bx, const double *v)
{
    static const int EA[4] = {-1, 1, -1, 1}, EB[4] = {-1, -1, 1, 1};
    double ra2 = (bx[1] - bx[0]) / 2, rb2 = (bx[3] - bx[2]) / 2, g[KSUB + 1], smin2[KSUB], q[KSUB + 1][KSUB + 1], best = INFINITY;
    ra2 *= ra2; rb2 *= rb2;
    for (int i = 0; i <= KSUB; i++) g[i] = -1.0 + 2.0 * i / KSUB;
    for (int i = 0; i < KSUB; i++) smin2[i] = (g[i] <= 0 && g[i + 1] >= 0) ? 0.0 : fmin(g[i] * g[i], g[i + 1] * g[i + 1]);
    for (int i = 0; i <= KSUB; i++) for (int j = 0; j <= KSUB; j++) {
        q[i][j] = 0;
        for (int c = 0; c < 4; c++) q[i][j] += (1 + EA[c] * g[i]) * (1 + EB[c] * g[j]) / 4 * v[c];
    }
    for (int i = 0; i < KSUB; i++) for (int j = 0; j < KSUB; j++) {
        double qm = fmin(fmin(q[i][j], q[i + 1][j]), fmin(q[i][j + 1], q[i + 1][j + 1]));
        double pen = (ra2 * (1 - smin2[i]) + rb2 * (1 - smin2[j])) / 4;
        if (qm - pen < best) best = qm - pen;
    }
    return best;
}

static char *read_file(const char *path)
{
    FILE *f = fopen(path, "r"); if (!f) { perror(path); exit(1); }
    static char buf[2][1 << 20]; static int which = 0; char *b = buf[which++ & 1];
    size_t n = fread(b, 1, (1 << 20) - 1, f); b[n] = '\0'; fclose(f);
    return b;
}
static double num_after(const char *buf, const char *key)
{
    const char *p = strstr(buf, key);
    if (!p || !(p = strchr(p, ':'))) { fprintf(stderr, "missing %s\n", key); exit(1); }
    p++; while (*p == ' ' || *p == '[') p++;
    return strtod(p, NULL);
}
typedef struct { double b[4]; } box_t;
static void put_boxes(FILE *f, const char *key, const box_t *x, long n)
{
    fprintf(f, "\"%s\": [", key);
    for (long i = 0; i < n; i++) fprintf(f, "%s[%.17g, %.17g, %.17g, %.17g]", i ? ", " : "", x[i].b[0], x[i].b[1], x[i].b[2], x[i].b[3]);
    fprintf(f, "],\n");
}

int main(int argc, char **argv)
{
    const char *ffp = NULL, *inp = NULL, *out = NULL; int n0 = 8; double min_w = 1e-6, safety = 1.25;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--farfield") && i + 1 < argc) ffp = argv[++i];
        else if (!strcmp(argv[i], "--inner") && i + 1 < argc) inp = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--n0") && i + 1 < argc) n0 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--min-width") && i + 1 < argc) min_w = atof(argv[++i]);
        else if (!strcmp(argv[i], "--safety") && i + 1 < argc) safety = atof(argv[++i]);
        else { fprintf(stderr, "usage: family_global_plan --farfield F --inner F --out F\n"); return 2; }
    }
    if (!ffp || !inp || !out) { fprintf(stderr, "usage: family_global_plan --farfield F --inner F --out F\n"); return 2; }
    gauss_legendre();
    const char *ff = read_file(ffp), *in = read_file(inp);
    double U = num_after(ff, "\"U\""), win[4] = {num_after(ff, "\"a_min\""), num_after(ff, "\"a_max\""), num_after(ff, "\"b_min\""), num_after(ff, "\"b_max\"")}, inner[4];
    { const char *p = strstr(in, "\"box_a_beta\""); if (!p) { fprintf(stderr, "missing box_a_beta\n"); return 1; } p = strchr(p, '[') + 1;
      for (int k = 0; k < 4; k++) { char *e; inner[k] = strtod(p, &e); p = e; while (*p == ',' || *p == ' ') p++; } }
    long nw = (long)n0 * n0, capw = 4 * nw + 64, nl = 0, ni = 0, nf = 0, nr = nw, cap = 1024;
    box_t *work = malloc(capw * sizeof(box_t)), *next = malloc(capw * sizeof(box_t)), *roots = malloc(nw * sizeof(box_t));
    box_t *leaves = malloc(cap * sizeof(box_t)), *inn = malloc(cap * sizeof(box_t)), *failed = malloc(cap * sizeof(box_t));
    for (int i = 0; i < n0; i++) for (int j = 0; j < n0; j++) {      /* edges as numpy.linspace */
        double sa = (win[1] - win[0]) / n0, sb = (win[3] - win[2]) / n0; box_t *r = work + i * n0 + j;
        r->b[0] = win[0] + i * sa; r->b[1] = i + 1 == n0 ? win[1] : win[0] + (i + 1) * sa;
        r->b[2] = win[2] + j * sb; r->b[3] = j + 1 == n0 ? win[3] : win[2] + (j + 1) * sb;
        roots[i * n0 + j] = *r;
    }
    while (nw) {
        long nn = 0;
        for (long w = 0; w < nw; w++) {
            const double *bx = work[w].b;
            if (nl + 1 >= cap || ni + 1 >= cap || nf + 1 >= cap) { cap *= 2; leaves = realloc(leaves, cap * sizeof(box_t)); inn = realloc(inn, cap * sizeof(box_t)); failed = realloc(failed, cap * sizeof(box_t)); }
            if (inner[0] <= bx[0] && bx[1] <= inner[1] && nextafter(bx[2] / bx[1], -INFINITY) >= inner[2] && nextafter(bx[3] / bx[0], INFINITY) <= inner[3]) { inn[ni++] = work[w]; continue; }
            long vi[4] = {vertex(bx[0], bx[2]), vertex(bx[1], bx[2]), vertex(bx[0], bx[3]), vertex(bx[1], bx[3])};
            double v[4] = {VT[vi[0]].D, VT[vi[1]].D, VT[vi[2]].D, VT[vi[3]].D};
            double ra = (bx[1] - bx[0]) / 2, rb = (bx[3] - bx[2]) / 2, pen = (ra * ra + rb * rb) / 4, gap = box_lower(bx, v) - U;
            if (gap > (safety - 1) * pen + 1e-12) {
                leaves[nl++] = work[w];
                for (int c = 0; c < 4; c++) { double t = fmax(TOL_MIN, 2 * gap); if (t > TOL_MAX) t = TOL_MAX; if (t < VT[vi[c]].tol) VT[vi[c]].tol = t; }
            } else if (fmax(bx[1] - bx[0], bx[3] - bx[2]) < min_w) failed[nf++] = work[w];
            else {
                double am = 0.5 * (bx[0] + bx[1]), bm = 0.5 * (bx[2] + bx[3]);
                if (nn + 4 > capw) { capw *= 2; work = realloc(work, capw * sizeof(box_t)); next = realloc(next, capw * sizeof(box_t)); bx = work[w].b; }
                next[nn++] = (box_t){{bx[0], am, bx[2], bm}}; next[nn++] = (box_t){{am, bx[1], bx[2], bm}};
                next[nn++] = (box_t){{bx[0], am, bm, bx[3]}}; next[nn++] = (box_t){{am, bx[1], bm, bx[3]}};
            }
        }
        box_t *s = work; work = next; next = s; nw = nn;
    }
    long nneed = 0; vert_t *need = malloc((NV + 1) * sizeof(vert_t));
    for (long i = 0; i < NV; i++) if (isfinite(VT[i].tol)) need[nneed++] = VT[i];
    qsort(need, nneed, sizeof(vert_t), cmp_vert);
    FILE *f = fopen(out, "w"); if (!f) { perror(out); return 1; }
    fprintf(f, "{\n\"window_a_b\": [%.17g, %.17g, %.17g, %.17g],\n\"U\": %.17g,\n\"inner_box_a_beta\": [%.17g, %.17g, %.17g, %.17g],\n",
            win[0], win[1], win[2], win[3], U, inner[0], inner[1], inner[2], inner[3]);
    fprintf(f, "\"root_grid\": %d,\n\"ksub\": %d,\n\"safety\": %.17g,\n\"min_width\": %.17g,\n", n0, KSUB, safety, min_w);
    put_boxes(f, "roots", roots, nr); put_boxes(f, "leaves", leaves, nl); put_boxes(f, "inner_boxes", inn, ni); put_boxes(f, "unresolved", failed, nf);
    fprintf(f, "\"vertices\": [");
    for (long i = 0; i < nneed; i++) fprintf(f, "%s[%.17g, %.17g, %.17g]", i ? ", " : "", need[i].a, need[i].b, need[i].tol);
    fprintf(f, "]\n}\n");
    fclose(f);
    printf("planned %ld boxes, %ld inner, %ld unresolved, %ld vertices\n", nl, ni, nf, nneed);
    flint_cleanup_master();
    return nf != 0;
}
