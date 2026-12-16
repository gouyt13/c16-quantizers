/* Certified enclosure of D(rho, gamma) and its shell-radius gradient at given decimal radii
 * (C16 family), in Arb.
 *
 * Usage: certify_point RHO GAMMA [--tol 1e-10] [--n 6] [--init 16] [--prec 128] [--out path.json] [--quiet]
 * RHO and GAMMA are decimal strings, enclosed exactly; a = RHO, b = sqrt2 * GAMMA. */
#include "c16fam.h"

#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    const char *rho_s = NULL, *gamma_s = NULL, *out = NULL;
    double tol = 1e-10;
    int n = 6, init = 16, verbose = 1;
    slong prec = 128;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--tol") && i + 1 < argc) tol = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--init") && i + 1 < argc) init = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) prec = atol(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--quiet")) verbose = 0;
        else if (!rho_s) rho_s = argv[i];
        else if (!gamma_s) gamma_s = argv[i];
        else { fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!rho_s || !gamma_s) {
        fprintf(stderr, "usage: certify_point RHO GAMMA [--tol T] [--n N] [--init I] [--prec P] [--out F] [--quiet]\n");
        return 2;
    }
    double w0 = wall_seconds();
    arb_t rho, gam, a, b, beta, s2, D, ga, gb, gg, cd;
    arb_init(rho); arb_init(gam); arb_init(a); arb_init(b); arb_init(beta); arb_init(s2);
    arb_init(D); arb_init(ga); arb_init(gb); arb_init(gg); arb_init(cd);
    if (arb_set_str(rho, rho_s, prec) || arb_set_str(gam, gamma_s, prec)) {
        fprintf(stderr, "cannot parse the radii\n");
        return 2;
    }
    arb_sqrt_ui(s2, 2, prec);
    arb_set(a, rho);
    arb_mul(b, s2, gam, prec);
    arb_div(beta, b, a, prec);

    params_t P;
    if (params_init(P, a, beta, prec)) {
        fprintf(stderr, "piece structure not decided at this point\n");
        return 1;
    }
    certify_opts o = {3, {OUT_D, OUT_DA, OUT_DB}, tol, n, init, 60, verbose, 0};
    certify_result r;
    certify_result_init(&r);
    if (certify(&r, P, &o))
        return 1;

    C_D(cd, prec);
    arb_mul(D, cd, r.F[0], prec);
    arb_sub_ui(D, D, 1, prec);
    arb_neg(D, D);                                  /* D = 1 - C_D F */
    arb_mul(ga, cd, r.F[1], prec);
    arb_neg(ga, ga);                                /* dD/da = -C_D F_a */
    arb_mul(gb, cd, r.F[2], prec);
    arb_neg(gb, gb);                                /* dD/db = -C_D F_b */
    arb_mul(gg, s2, gb, prec);                      /* dD/dgamma = sqrt2 dD/db */
    double wall = wall_seconds() - w0, cpu = cpu_seconds();

    FILE *f = out ? fopen(out, "w") : stdout;
    if (!f) { perror(out); return 1; }
    static const char *ON[3] = {"D", "Da", "Db"};
    fprintf(f, "{\n\"rho\": "); json_string(f, rho_s);
    fprintf(f, ",\n\"gamma\": "); json_string(f, gamma_s);
    fprintf(f, ",\n\"a\": "); json_interval(f, a);
    fprintf(f, ",\n\"b\": "); json_interval(f, b);
    fprintf(f, ",\n\"D\": "); json_interval(f, D);
    fprintf(f, ",\n\"D_width\": %.17g", arb_hi_d(D) - arb_lo_d(D));
    fprintf(f, ",\n\"dD_da\": "); json_interval(f, ga);
    fprintf(f, ",\n\"dD_db\": "); json_interval(f, gb);
    fprintf(f, ",\n\"dD_drho\": "); json_interval(f, ga);
    fprintf(f, ",\n\"dD_dgamma\": "); json_interval(f, gg);
    fprintf(f, ",\n\"F\": {");
    for (int q = 0; q < 3; q++) {
        fprintf(f, "%s\n  \"%s\": {\"F\": ", q ? "," : "", ON[q]);
        json_interval(f, r.F[q]);
        fprintf(f, ", \"gl_width\": %.17g, \"remainder\": %.17g}", r.gl_width[q], r.remainder[q]);
    }
    fprintf(f, "\n},\n\"balls\": {\"D\": "); json_ball(f, D);
    fprintf(f, ", \"dD_da\": "); json_ball(f, ga);
    fprintf(f, ", \"dD_db\": "); json_ball(f, gb);
    fprintf(f, ", \"dD_dgamma\": "); json_ball(f, gg);
    fprintf(f, "},\n\"tol_F\": %.17g,\n\"gl_order\": %d,\n\"init_grid\": %d,\n\"arb_precision_bits\": %ld", tol, n, init, (long) prec);
    fprintf(f, ",\n\"stats\": {\"pieces\": %ld, \"boxes\": %ld, \"neg_boxes\": %ld, \"rounds\": %ld, "
               "\"evals\": %ld, \"seconds\": %.3f}", r.pieces, r.boxes, r.neg_boxes, r.rounds, r.evals, r.seconds);
    fprintf(f, ",\n");
    json_environment(f, argc, argv, prec, 1, wall, cpu);
    fprintf(f, "\n}\n");
    if (out) fclose(f);
    if (verbose) {
        fprintf(stderr, "D = "); arb_fprintd(stderr, D, 20);
        fprintf(stderr, "\ndD/da = "); arb_fprintd(stderr, ga, 12);
        fprintf(stderr, "\ndD/db = "); arb_fprintd(stderr, gb, 12);
        fprintf(stderr, "\nboxes %ld, evals %ld, %.1f s wall\n", r.boxes, r.evals, wall);
    }
    certify_result_clear(&r);
    params_clear(P);
    arb_clear(rho); arb_clear(gam); arb_clear(a); arb_clear(b); arb_clear(beta); arb_clear(s2);
    arb_clear(D); arb_clear(ga); arb_clear(gb); arb_clear(gg); arb_clear(cd);
    flint_cleanup_master();
    return 0;
}
