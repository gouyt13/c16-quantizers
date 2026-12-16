/* Cover of the box B0 = C0 +- 1/20 of the family T3S1 outside the small box B1 = C0 +- 1/1280, C0 = (-2.003005,
 * -0.956348, 0.891481, 1.745572, 0.660397) (paper, Appendix sec:planar-class-cert, computation (a)): every point
 * of B0 outside B1 has distortion above U' = 0.1075983028. In Arb, with exact rational arithmetic for the leaves.
 *
 * Input: a bisection tree of B0 with all its leaves, written by planar_cover_plan inner (floating point, not part of
 * the proof), and the certificate of the critical point of the planar family. The program checks:
 *  1. the root box is B0, the threshold is U', and D(six-decimal parameters) <= its certified upper end < U' < U;
 *  2. the leaves tile the root box (exact, on the integer lattice of the tree);
 *  3. every I leaf lies in B1 (exact, on the lattice), and there is no other kind than P and I;
 *  4. for every P leaf, the smallest corner value minus sum r_i^2 / 2 exceeds U' (Lemma lem:semiconcave). A corner value is a double
 *     below the certified enclosure of the distortion by planar.c at the exact rational corner; the comparison is in
 *     exact rationals.
 *
 * Usage: planar_inner_cover PLAN --optimum certified_planar_optimum.json [--threads 24] [--inner-div 64] --out F
 *        (--inner-div other than 64 is for tests, B1 = C0 +- 1/(20 DIV): all_checks_pass is then false) */
#include "planar.h"

#include <omp.h>
#include "planar_tree.h"
#include "certread.h"

static slong PREC = 128;

int main(int argc, char **argv)
{
    const char *plan = NULL, *out = NULL, *opt = NULL; int threads = 24, div = 64;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--optimum") && i + 1 < argc) opt = argv[++i];
        else if (!strcmp(argv[i], "--inner-div") && i + 1 < argc) div = atoi(argv[++i]);
        else if (!plan) plan = argv[i];
        else { fprintf(stderr, "usage: planar_inner_cover PLAN --optimum F [--threads 24] --out F\n"); return 2; }
    }
    if (!plan || !out || !opt) { fprintf(stderr, "usage: planar_inner_cover PLAN --optimum F [--threads 24] --out F\n"); return 2; }
    double w0 = wall_seconds();
    char fam[16], mode[16], us[64]; long cnt[3];
    if (read_plan(plan, fam, mode, us, cnt)) { fprintf(stderr, "cannot read the plan\n"); return 1; }
    /* the certificate of the critical point: it must have passed, and gives the two upper ends */
    double d6[2], dc[2], d6hi, dchi; const char *ob = cr_root(cr_file(opt));
    if (!ob || !cr_string_is(ob, "family", "T3S1") || !cr_true(ob, "all_checks_pass") || !cr_true(ob, "krawczyk") || !cr_true(ob, "refined") || !cr_true(ob, "hessian_positive_definite")
        || !cr_true(ob, "enclosure_rounds_to_them") || cr_vector(ob, "D_at_six_decimal_parameters", d6, 2) || cr_vector(ob, "D_critical_point", dc, 2)
        || !(d6[0] <= d6[1]) || !(dc[0] <= dc[1])) { fprintf(stderr, "%s is not a passed certificate of the critical point\n", opt); return 1; }
    d6hi = d6[1]; dchi = dc[1];

    /* 1. root box, thresholds */
    static const char *C0[5] = {"-2.003005", "-0.956348", "0.891481", "1.745572", "0.660397"};
    int ok_root = !strcmp(fam, "T3S1") && !strcmp(mode, "inner") && LMAXV >= 8 && LMAXV <= 40, ok_thr;
    fmpq_t q, h, uq; fmpq_init(q); fmpq_init(h); fmpq_init(uq);
    for (int j = 0; j < 5; j++) {
        fmpq_set_dec(q, C0[j]); fmpq_set_si(h, 1, 20); fmpq_sub(q, q, h); ok_root &= fmpq_equal(q, RLO + j);
        fmpq_set_si(h, 1, 10); ok_root &= fmpq_equal(h, SPAN + j);
    }
    fmpq_set_dec(q, "0.1075983028"); ok_root &= fmpq_equal(q, UQ);
    fmpq_set_dec(uq, "0.1075984"); ok_thr = fmpq_cmp(UQ, uq) < 0;
    fmpq_set_double(q, d6hi); ok_thr &= fmpq_cmp(q, UQ) < 0;
    fmpq_set_double(q, dchi); ok_thr &= fmpq_cmp(q, UQ) < 0;
    if (!ok_root) { fprintf(stderr, "the root box or the threshold is not the one of the proof\n"); return 1; }
    /* 2. tiling */
    int ok_tile = leaves_tile_root();
    if (!ok_tile) { fprintf(stderr, "the leaves do not tile the root box\n"); return 1; }
    /* 3. kinds: B1 = lattice box [(div - 1), (div + 1)] 2^LMAX / (2 div) */
    /* every leaf is P or I (read_plan admits only P, O, I); the box of the proof is DIV = 64 */
    int64_t one = (int64_t)1 << LMAXV; long bad_i = 0, bad_kind = cnt[1];
    if (div < 2 || div > 4096 || one % (2 * (int64_t)div) != 0) { fprintf(stderr, "bad --inner-div\n"); return 2; }
    int ok_div = div == 64;
    int64_t ilo = one / (2 * div) * (div - 1), ihi = one / (2 * div) * (div + 1);
    if (cnt[0] + cnt[2] != NL) bad_kind = NL - cnt[0] - cnt[2];
    for (long i = 0; i < NL; i++) if (LF[i].kind == 'I') { for (int j = 0; j < 5; j++) if (LF[i].lo[j] < ilo || LF[i].hi[j] > ihi) { bad_i++; break; } }
    /* 4. passed leaves */
    TSZ = 64; while (TSZ < (size_t)cnt[0] * 64) TSZ <<= 1;         /* at most 32 corners per leaf: load at most 1/2 */
    TAB = calloc(TSZ, sizeof(slot_t));
    slot_t **cs = malloc((size_t)(cnt[0] + 1) * 32 * sizeof(slot_t *)); long *pl = malloc((cnt[0] + 1) * sizeof(long)); long np = 0;
    if (!TAB || !cs || !pl) { fprintf(stderr, "out of memory\n"); return 1; }
    for (long i = 0; i < NL; i++) if (LF[i].kind == 'P') {
        for (int m = 0; m < 32; m++) { ckey_t k; for (int j = 0; j < 5; j++) k.k[j] = (m >> j & 1) ? LF[i].hi[j] : LF[i].lo[j]; cs[np * 32 + m] = slot(&k); }
        pl[np++] = i;
    }
    size_t ncorner = 0; slot_t **list = malloc(TSZ * sizeof(slot_t *));
    if (!list) { fprintf(stderr, "out of memory\n"); return 1; }
    for (size_t i = 0; i < TSZ; i++) if (TAB[i].used) list[ncorner++] = TAB + i;
    pl_family pf = pl_family_get("T3S1"); pl_rule R; pl_rule_init(&R, 8, 1e-13, PREC);
    long novalue = 0;
    #pragma omp parallel num_threads(threads) reduction(+:novalue)
    {
        arb_struct P[PL_NMAX], G[2 * PL_KMAX]; arb_t D; fmpq_t c;
        for (int i = 0; i < PL_NMAX; i++) arb_init(P + i);
        for (int i = 0; i < 2 * PL_KMAX; i++) arb_init(G + i);
        arb_init(D); fmpq_init(c);
        #pragma omp for schedule(dynamic, 16)
        for (size_t i = 0; i < ncorner; i++) {
            slot_t *s = list[i]; pl_box B; double v = -INFINITY;
            for (int j = 0; j < 5; j++) { coordq(c, j, s->key.k[j]); arb_set_fmpq(P + j, c, PREC); }
            if (!pl_box_init(&B, pf, P, PREC)) {
                if (!pl_distortion_gradient(D, G, &B, &R) && arb_is_finite(D)) v = arb_lo_d(D);
                pl_box_clear(&B);
            }
            if (v == -INFINITY) novalue++;
            s->val = v;
        }
        for (int i = 0; i < PL_NMAX; i++) arb_clear(P + i);
        for (int i = 0; i < 2 * PL_KMAX; i++) arb_clear(G + i);
        arb_clear(D); fmpq_clear(c); flint_cleanup();
    }
    long nfail = 0; double worst = INFINITY; fmpq_t v, loss; fmpq_init(v); fmpq_init(loss);
    for (long p = 0; p < np; p++) {
        double mn = INFINITY; int pass = 0;
        for (int m = 0; m < 32; m++) { double cv = cs[p * 32 + m]->val; if (!isfinite(cv)) { mn = -INFINITY; break; } if (cv < mn) mn = cv; }
        if (isfinite(mn)) {
            leaf_loss(loss, LF + pl[p]); fmpq_set_double(v, mn); fmpq_sub(v, v, loss); fmpq_sub(v, v, UQ);
            pass = fmpq_sgn(v) > 0; double sl = fmpq_get_d(v); if (sl < worst) worst = sl;
        }
        nfail += !pass;
    }
    char sha[80] = "", cmd[1024]; snprintf(cmd, sizeof cmd, "sha256sum '%s'", plan);
    { FILE *ph = popen(cmd, "r"); if (ph) { if (fscanf(ph, "%64s", sha) != 1) sha[0] = '\0'; pclose(ph); } }
    /* all_checks_pass needs the box of the proof (DIV = 64), a value at every corner, and only P and I leaves */
    int ok = ok_root && ok_thr && ok_tile && ok_div && !bad_i && !bad_kind && !nfail && !novalue && np > 0 && strlen(sha) == 64;
    double wall = wall_seconds() - w0;
    FILE *fo = fopen(out, "w");
    if (!fo) { perror(out); return 1; }
    fprintf(fo, "{\n\"statement\": \"If all_checks_pass: every member of T3S1 in the box B0 = C0 +- 1/20 outside the box B1 = C0 +- 1/%d has distortion "
                "above U' = 0.1075983028, C0 = (-2.003005, -0.956348, 0.891481, 1.745572, 0.660397).\",\n", 20 * div);
    fprintf(fo, "\"U_prime\": \"%s\", \"inner_div\": %d, \"lattice_bits\": %d,\n", us, div, LMAXV);
    fprintf(fo, "\"root_box_is_B0\": %s, \"thresholds_ordered\": %s, \"D_six_decimal_upper\": %.17g, \"D_critical_point_upper\": %.17g,\n",
            ok_root ? "true" : "false", ok_thr ? "true" : "false", d6hi, dchi);
    fprintf(fo, "\"leaves_tile_root\": %s,\n\"leaves\": {\"total\": %ld, \"passed\": %ld, \"inner\": %ld, \"other\": %ld},\n", ok_tile ? "true" : "false", NL, cnt[0], cnt[2], cnt[1]);
    fprintf(fo, "\"inner_leaves_not_in_B1\": %ld,\n\"corners\": %zu, \"corners_without_value\": %ld,\n", bad_i, ncorner, novalue);
    fprintf(fo, "\"passed_leaves_that_fail\": %ld, \"smallest_slack\": %.17g,\n", nfail, worst);
    fprintf(fo, "\"edge_rule\": {\"n\": 8, \"tol\": 1e-13},\n\"plan_file\": "); json_string(fo, plan); fprintf(fo, ", \"plan_sha256\": \"%s\",\n\"optimum_file\": ", sha); json_string(fo, opt);
    fprintf(fo, ",\n\"all_checks_pass\": %s,\n\"arb_precision_bits\": %ld,\n\"seconds\": %.3f,\n", ok ? "true" : "false", (long) PREC, wall);
    json_environment(fo, argc, argv, PREC, threads, wall, cpu_seconds());
    fprintf(fo, "\n}\n");
    fclose(fo);
    fprintf(stderr, "inner cover: root %d, thresholds %d, tiling %d, leaves %ld (P %ld, I %ld), bad I %ld, corners %zu (no value %ld), failing %ld, slack %.3e, %.0f s: %s\n",
            ok_root, ok_thr, ok_tile, NL, cnt[0], cnt[2], bad_i, ncorner, novalue, nfail, worst, wall, ok ? "all checks pass" : "NOT SHOWN");
    return ok ? 0 : 1;
}
