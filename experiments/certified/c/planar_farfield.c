/* Far field of the planar families (paper, Lemmas lem:planar-far and lem:planar-window), in Arb.
 * A codebook that contains the origin and has m codewords of norm at least T >= 2 has distortion at least
 *   L_{16-m} - (m/2) f(T),  f(t) = E (2 t Z - t^2)_+ = 2 t (phi(t/2) - (t/2) Phibar(t/2)),
 *   L_K = (E lambda(R) - K sup W) / 2,
 * with the certified numbers E lambda(R) >= mean_lambda (lower end) and sup W <= sup_W_certified_upper of the planar
 * case of the shell-wise relaxation (certified_cap_dual.json, "c16_2d"). The program checks that this is larger than
 * U + 0.009, U = 0.1075984, for T = 6 and m = 3, 6, 9, 12, 15. The values for T = 5 are printed for the record.
 *
 * Usage: planar_farfield --dual certified_cap_dual.json [--prec 128] --out F */
#include "arbcert.h"

#include <stdlib.h>
#include <string.h>
#include <flint/arb_hypgeom.h>
#include "certread.h"

static slong PREC = 128;

static void f_of(arb_t r, int T)
{
    arb_t s, phi, pb, t; arb_init(s); arb_init(phi); arb_init(pb); arb_init(t);
    arb_set_si(s, T); arb_mul_2exp_si(s, s, -1);
    arb_sqr(phi, s, PREC); arb_mul_2exp_si(phi, phi, -1); arb_neg(phi, phi); arb_exp(phi, phi, PREC);
    arb_const_pi(t, PREC); arb_mul_2exp_si(t, t, 1); arb_sqrt(t, t, PREC); arb_div(phi, phi, t, PREC);
    arb_sqrt_ui(t, 2, PREC); arb_div(t, s, t, PREC); arb_hypgeom_erfc(pb, t, PREC); arb_mul_2exp_si(pb, pb, -1);
    arb_mul(t, s, pb, PREC); arb_sub(r, phi, t, PREC); arb_mul_si(r, r, 2 * T, PREC);
    arb_clear(s); arb_clear(phi); arb_clear(pb); arb_clear(t);
}

int main(int argc, char **argv)
{
    const char *dual = NULL, *out = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dual") && i + 1 < argc) dual = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) PREC = atol(argv[++i]);
        else { fprintf(stderr, "usage: planar_farfield --dual F --out F\n"); return 2; }
    }
    if (!dual || !out) { fprintf(stderr, "usage: planar_farfield --dual F --out F\n"); return 2; }
    double w0 = wall_seconds(), el, sw;
    /* the planar case of the certificate of the lower bounds: it must have passed ("ok"), with p = 2 and K = 16 */
    double ml[2], pk[2]; const char *root = cr_root(cr_file(dual)), *cs = cr_object(root, "c16_2d");
    if (!cs || !cr_true(root, "all_checks_pass") || !cr_true(cs, "ok") || cr_scalar(cs, "p", pk) || cr_scalar(cs, "K", pk + 1)
        || pk[0] != 2 || pk[1] != 16 || cr_vector(cs, "mean_lambda", ml, 2) || !(ml[0] <= ml[1]) || cr_scalar(cs, "sup_W_certified_upper", &sw)) {
        fprintf(stderr, "%s is not a passed certificate of the planar lower bound\n", dual); return 1;
    }
    el = ml[0];
    arb_t El, S, U, f, t, mar, thr;
    arb_init(El); arb_init(S); arb_init(U); arb_init(f); arb_init(t); arb_init(mar); arb_init(thr);
    arb_set_d(El, el); arb_set_d(S, sw); arb_set_str(U, "0.1075984", PREC); arb_set_str(thr, "0.009", PREC);
    double margin[2][5], fv[2]; int ok = el > 0 && sw > 0;
    for (int c = 0; c < 2; c++) {
        int T = c ? 5 : 6;
        f_of(f, T); fv[c] = arb_hi_d(f);
        for (int k = 0; k < 5; k++) {
            int m = 3 * (k + 1);
            arb_mul_si(t, S, 16 - m, PREC); arb_sub(mar, El, t, PREC); arb_mul_2exp_si(mar, mar, -1);     /* L_{16-m} */
            arb_mul_si(t, f, m, PREC); arb_mul_2exp_si(t, t, -1); arb_sub(mar, mar, t, PREC); arb_sub(mar, mar, U, PREC);
            margin[c][k] = c ? arb_hi_d(mar) : arb_lo_d(mar);
            if (!c) ok &= arb_gt(mar, thr);
        }
    }
    double wall = wall_seconds() - w0;
    FILE *fo = fopen(out, "w");
    if (!fo) { perror(out); return 1; }
    fprintf(fo, "{\n\"statement\": \"If all_checks_pass: a planar codebook of sixteen points that contains the origin and whose codewords of norm at "
                "least 6 number 3, 6, 9, 12 or 15 has distortion larger than U + 0.009, U = 0.1075984.\",\n");
    fprintf(fo, "\"mean_lambda_lower\": %.17g, \"sup_W_upper\": %.17g, \"dual_file\": ", el, sw); json_string(fo, dual);
    fprintf(fo, ",\n\"f_6_upper\": %.17g, \"margins_T6_lower\": [%.17g, %.17g, %.17g, %.17g, %.17g],\n", fv[0], margin[0][0], margin[0][1], margin[0][2], margin[0][3], margin[0][4]);
    fprintf(fo, "\"for_the_record\": {\"f_5_upper\": %.17g, \"margins_T5_upper\": [%.17g, %.17g, %.17g, %.17g, %.17g]},\n", fv[1], margin[1][0], margin[1][1], margin[1][2], margin[1][3], margin[1][4]);
    fprintf(fo, "\"all_checks_pass\": %s,\n\"arb_precision_bits\": %ld,\n\"seconds\": %.3f,\n", ok ? "true" : "false", (long) PREC, wall);
    json_environment(fo, argc, argv, PREC, 1, wall, cpu_seconds());
    fprintf(fo, "\n}\n");
    fclose(fo);
    fprintf(stderr, "far field: f(6) <= %.6g, margins for T = 6: %.5f %.5f %.5f %.5f %.5f: %s\n", fv[0], margin[0][0], margin[0][1], margin[0][2], margin[0][3], margin[0][4],
            ok ? "all checks pass" : "NOT SHOWN");
    return ok ? 0 : 1;
}
