/* Regression tests of the two places where a failure mark could be lost, by fault
 * injection. The source of the cubature is included with three calls renamed.
 *
 * Test 1, the bound of the dropped band term. For every band piece alone, the cubature runs one round
 * on the same initial boxes, without and with the injection. The injection sets the mark inside the
 * H/T branch of neg_bound: neg_bound calls cf_psi, cf_pt, cf_mt in its common part and then, in the H/T
 * branch only, omega_series, which calls cf_psi again; the mark is set at this second cf_psi (the first
 * one after cf_pt). c16fam.c has no other call of cf_pt or cf_psi. The test has the one output OUT_H.
 * Required: without the injection some boxes are accepted with the band term dropped; with it the
 * injection is reached and no box is accepted with the term dropped. (A source that does not read the
 * mark of neg_bound accepts the same boxes as without the injection.)
 *
 * Test 2, the last coefficient of the nested remainder. The cubature runs the same number of rounds
 * without and with a mark set after every ns_coeff. Required: without the injection some boxes are
 * accepted; with it the injection is reached, no box is accepted and the run does not end with success.
 *
 * The parameters are two doubles next to the critical point of the family, not the six-decimal point.
 * Exit code 1 if a requirement fails. Arguments: tol, initial grid, rounds of test 2. */
#define cf_pt test_cf_pt
#define cf_psi test_cf_psi
#define ns_coeff test_ns_coeff
#include "c16fam.c"
#undef cf_pt
#undef cf_psi
#undef ns_coeff
void cf_pt(arb_t r, const arb_t t, slong prec);
void cf_psi(arb_t r, const arb_t t, slong prec);
void ns_coeff(arb_poly_t r, const ns_t x, slong k, nsctx_t c);
static int inj_nb = 0, inj_coeff = 0, after_pt = 0;
static long nb_hits = 0, nb_calls = 0, coeff_hits = 0;
void test_cf_pt(arb_t r, const arb_t t, slong prec)
{
    cf_pt(r, t, prec);
    after_pt = 1;                                   /* in neg_bound, after its common part has called cf_psi */
    nb_calls++;
}
void test_cf_psi(arb_t r, const arb_t t, slong prec)
{
    cf_psi(r, t, prec);
    if (after_pt) {                                 /* the call in omega_series: the H/T branch of neg_bound */
        after_pt = 0;
        if (inj_nb) { cert_fail_mark(); nb_hits++; }
    }
}
void test_ns_coeff(arb_poly_t r, const ns_t x, slong k, nsctx_t c)
{
    ns_coeff(r, x, k, c);
    if (inj_coeff) { cert_fail_mark(); coeff_hits++; }
}

static int bad = 0;
static void expect(const char *what, int holds) { printf("%-92s %s\n", what, holds ? "holds" : "FAILS"); if (!holds) bad = 1; }

/* parameters with series of length 3 along (1, 0): the task of the second Taylor coefficient */
static void params(params_t P)
{
    slong prec = 128;
    arb_t A, B;
    arb_init(A); arb_init(B);
    arb_set_d(A, 1.6978502326220211); arb_set_d(B, 1.0062039661557041);
    arb_poly_t a, b;
    arb_poly_init(a); arb_poly_init(b);
    arb_poly_set_arb(a, A); arb_poly_set_coeff_si(a, 1, 1);
    arb_poly_set_arb(b, B); arb_poly_set_coeff_si(b, 1, 0);
    if (params_init_series(P, a, b, 3, FAM_C16, prec)) { fprintf(stderr, "pieces not decided\n"); exit(2); }
    arb_poly_clear(a); arb_poly_clear(b); arb_clear(A); arb_clear(B);
}

static int run(certify_result *r, const params_t P, double tol, int init, int rounds)
{
    certify_opts o = {1, {OUT_H}, tol, 6, init, rounds, 0, 0};
    certify_result_init(r);
    double t0 = wall_seconds();
    int rc = certify(r, P, &o);
    r->seconds = wall_seconds() - t0;               /* also when the run ends without success */
    return rc;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    double tol = argc > 1 ? atof(argv[1]) : 1e-2;
    int init = argc > 2 ? atoi(argv[2]) : 8, rounds2 = argc > 3 ? atoi(argv[3]) : 3;
    params_t P;
    params(P);
    certify_result r;

    /* ---- test 1: each band piece alone, one round on the same boxes */
    long dropped0 = 0, dropped1 = 0, hits = 0;
    int nband = 0;
    for (int k = 0; k < P->npieces; k++) {
        if (P->pieces[k].reg != 'B') continue;
        nband++;
        params_struct Q = *P;                       /* the same constants, the one piece */
        Q.npieces = 1;
        Q.pieces[0] = P->pieces[k];
        char name[512];
        piece_name(name, sizeof name, P->pieces + k);
        after_pt = 0; nb_calls = 0;
        int rc0 = run(&r, &Q, tol, init, 1);
        long b0 = r.boxes, n0 = r.neg_boxes, c0 = nb_calls;
        double s0 = r.seconds;
        inj_nb = 1; nb_hits = 0; after_pt = 0; nb_calls = 0;
        int rc1 = run(&r, &Q, tol, init, 1);
        inj_nb = 0;
        printf("band piece %d %s\n  no injection: return %d, boxes %ld, with the term dropped %ld, calls of neg_bound %ld, %.1f s\n"
               "  mark in the H/T branch of neg_bound (%ld times of %ld calls): return %d, boxes %ld, with the term dropped %ld, %.1f s\n",
               k, name, rc0, b0, n0, c0, s0, nb_hits, nb_calls, rc1, r.boxes, r.neg_boxes, r.seconds);
        dropped0 += n0; dropped1 += r.neg_boxes; hits += nb_hits;
        if (nb_hits != nb_calls) { printf("  the injection did not follow every call of neg_bound\n"); bad = 1; }
    }
    printf("band pieces: %d\n", nband);
    expect("test 1, no injection: some boxes are accepted with the band term dropped", dropped0 > 0);
    expect("test 1, mark in neg_bound: the injection was reached", hits > 0);
    expect("test 1, mark in neg_bound: no box is accepted with the band term dropped", dropped1 == 0);

    /* ---- test 2: the whole task, the same rounds without and with the injection */
    int rc = run(&r, P, tol, init, rounds2);
    long base_boxes = r.boxes;
    printf("%d rounds, no injection: return %d, boxes %ld, %.1f s\n", rounds2, rc, r.boxes, r.seconds);
    inj_coeff = 1; coeff_hits = 0;
    rc = run(&r, P, tol, init, rounds2);
    inj_coeff = 0;
    printf("%d rounds, mark after every ns_coeff (%ld times): return %d, boxes %ld, %.1f s\n", rounds2, coeff_hits, rc, r.boxes, r.seconds);
    expect("test 2, no injection: some boxes are accepted in the same rounds", base_boxes > 0);
    expect("test 2, mark in ns_coeff: the injection was reached", coeff_hits > 0);
    expect("test 2, mark in ns_coeff: no box is accepted", r.boxes == 0);
    expect("test 2, mark in ns_coeff: the run does not end with success", rc != 0);
    printf(bad ? "FAILED\n" : "all requirements hold\n");
    return bad;
}
