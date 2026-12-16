/* Certified enclosures for the floating-point cross-checks of Appendix D-A (test_fam_c.py; the
 * comparison itself is not a proof). Input lines:
 *     point FAMILY a b tol        D, dD/da, dD/db at the point (a, b)
 *     box FAMILY a0 a1 beta0 beta1 tol    D over the box a in [a0, a1], beta = b / a in [beta0, beta1]
 * FAMILY is c16 or aligned. Output: one line per input with the enclosures as pairs of doubles.
 *
 * Usage: fam_enclosures [--init 16] [--prec 128] < cases > enclosures */
#include "c16fam.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    slong prec = 128;
    int init = 16;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--init") && i + 1 < argc) init = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) prec = atol(argv[++i]);
        else { fprintf(stderr, "usage: fam_enclosures [--init I] [--prec P]\n"); return 2; }
    }
    char kind[16], fam[16];
    arb_t A, B, beta, cd, D, ga, gb;
    arb_init(A); arb_init(B); arb_init(beta); arb_init(cd); arb_init(D); arb_init(ga); arb_init(gb);
    C_D(cd, prec);
    while (scanf("%15s %15s", kind, fam) == 2) {
        int family = strcmp(fam, "aligned") ? FAM_C16 : FAM_ALIGNED;
        double tol;
        params_t P;
        int point = !strcmp(kind, "point"), amb;
        double t0 = wall_seconds();
        if (point) {
            double a, b;
            if (scanf("%lf %lf %lf", &a, &b, &tol) != 3) return 2;
            arb_set_d(A, a); arb_set_d(B, b);
            if (a == b) arb_one(beta); else arb_div(beta, B, A, prec);
            amb = params_init_family(P, A, beta, family, prec);
        } else {
            double a0, a1, b0, b1;
            if (scanf("%lf %lf %lf %lf %lf", &a0, &a1, &b0, &b1, &tol) != 5) return 2;
            arf_t l, h;
            arf_init(l); arf_init(h);
            arf_set_d(l, a0); arf_set_d(h, a1); arb_set_interval_arf(A, l, h, prec);
            if (b0 >= 1 || b1 <= 1) {   /* box touching beta = 1: arb_set_interval_arf rounds the radius
                                           up past 1, so the ball gets the exact radius w = m 2^(e-30),
                                           m <= 2^30, the half-width rounded up (the box grows by less
                                           than 2^-29 of its width at the end away from 1) */
                int e;
                double f = frexp(0.5 * (b1 - b0), &e);
                ulong m = (ulong) ceil(ldexp(f, 30));
                arf_set_ui_2exp_si(h, m, e - 30);
                arf_set_d(l, b0 >= 1 ? b0 : b1);
                if (b0 >= 1) arf_add(arb_midref(beta), l, h, ARF_PREC_EXACT, ARF_RND_DOWN);
                else arf_sub(arb_midref(beta), l, h, ARF_PREC_EXACT, ARF_RND_DOWN);
                mag_set_ui_2exp_si(arb_radref(beta), m, e - 30);
            } else {
                arf_set_d(l, b0); arf_set_d(h, b1); arb_set_interval_arf(beta, l, h, prec);
            }
            arf_clear(l); arf_clear(h);
            amb = params_init_family(P, A, beta, family, prec);
        }
        if (amb) { printf("ambiguous\n"); fflush(stdout); params_clear(P); continue; }
        certify_opts o3 = {3, {OUT_D, OUT_DA, OUT_DB}, tol, 6, init, 60, 0, 0}, o1 = {1, {OUT_D}, tol, 6, init, 60, 0, 0};
        certify_result r;
        certify_result_init(&r);
        if (certify(&r, P, point ? &o3 : &o1)) { printf("failed\n"); fflush(stdout); continue; }
        arb_mul(D, cd, r.F[0], prec); arb_sub_ui(D, D, 1, prec); arb_neg(D, D);
        printf("pieces %d D %.17g %.17g", P->npieces, arb_lo_d(D), arb_hi_d(D));
        if (point) {
            arb_mul(ga, cd, r.F[1], prec); arb_neg(ga, ga);
            arb_mul(gb, cd, r.F[2], prec); arb_neg(gb, gb);
            printf(" da %.17g %.17g db %.17g %.17g", arb_lo_d(ga), arb_hi_d(ga), arb_lo_d(gb), arb_hi_d(gb));
        }
        printf(" seconds %.1f\n", wall_seconds() - t0);
        fflush(stdout);
        certify_result_clear(&r);
        params_clear(P);
    }
    flint_cleanup_master();
    return 0;
}
