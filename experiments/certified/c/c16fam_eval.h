/* Geometry and integrand of the C16-family cubature (_geom, _weight, _geom_aligned and the
 * integrand), written once for a generic truncated-series type and included twice by c16fam.c:
 * for one-level series (arbcert ts, arb_poly) and for nested series (nseries ns). The including
 * file defines NT (the element type), NTS (its struct type), FN(name) (the instance name), EV (the context type) and the
 * N_* operations; P is the parameter point and C the context in every function below.
 * N_CONST(r, K) promotes the parameter constant K; N_ADDC, N_MULC, N_DIVC, N_CSUB combine an element
 * with it (x + c, x c, x / c, c - x). */

typedef struct {
    NT sig, k2, k1m, k2m, kap, zeta, jac, h, wj;
    int has_zeta;
} FN(geom_t);

static void FN(geom_init)(FN(geom_t) *g, EV *C)
{
    N_INIT(g->sig); N_INIT(g->k2); N_INIT(g->k1m); N_INIT(g->k2m); N_INIT(g->kap);
    N_INIT(g->zeta); N_INIT(g->jac); N_INIT(g->h); N_INIT(g->wj);
    (void) C;
}

static void FN(geom_clear)(FN(geom_t) *g, EV *C)
{
    N_CLEAR(g->sig); N_CLEAR(g->k2); N_CLEAR(g->k1m); N_CLEAR(g->k2m); N_CLEAR(g->kap);
    N_CLEAR(g->zeta); N_CLEAR(g->jac); N_CLEAR(g->h); N_CLEAR(g->wj);
    (void) C;
}

/* _geom_aligned: (h, w * jac, kappa, zeta) for the aligned family; coordinates T_i = x_i / sqrt3,
 * c_i = (3 - x_i^2)/(3 + x_i^2), t = (sqrt2 kappa - 1) c1 / c2 */
static void FN(geom_aligned)(FN(geom_t) *g, const piece_t *pz, const NT x, const NT y, const NT z,
                             const params_struct *P, EV *C)
{
    NT x2, y2, c1, c2, tau, span, zs, s2k, t, u, t1, t2, cc;
    N_INIT(x2); N_INIT(y2); N_INIT(c1); N_INIT(c2); N_INIT(tau); N_INIT(span); N_INIT(zs);
    N_INIT(s2k); N_INIT(t); N_INIT(u); N_INIT(t1); N_INIT(t2); N_INIT(cc);
    int kA = pz->kA, kB = pz->kB;
    N_SQR(x2, x);
    N_SQR(y2, y);
    N_SI_SUB(t1, 3, x2); N_ADD_SI(t2, x2, 3); N_DIV(c1, t1, t2);
    N_SI_SUB(t1, 3, y2); N_ADD_SI(t2, y2, 3); N_DIV(c2, t1, t2);
    N_DIV(tau, c1, c2);
    if (kA == K_klo && kB == K_khi)
        N_CONST(span, K_dk);
    else {
        N_CONST(t1, kB);
        N_CONST(t2, kA);
        N_SUB(span, t1, t2);
    }
    N_MUL(zs, z, span);
    N_ADDC(g->kap, zs, kA);
    if (kA == K_r2i)
        N_MULC(s2k, zs, K_M);                       /* M = sqrt 2 */
    else {
        N_CONST(t1, kA);
        N_CONST(t2, K_r2i);
        N_SUB(cc, t1, t2);
        N_MULC(cc, cc, K_M);
        N_MULC(s2k, zs, K_M);
        N_ADD(s2k, s2k, cc);
    }
    N_MUL(t, s2k, tau);
    N_SQR(u, t);
    N_ADD_SI(u, u, 1);
    N_SQRT(t1, u);
    N_DIV(g->h, c1, t1);                            /* h = c1 / sqrt(u) */
    N_MUL(t1, t, tau);
    N_MUL(t1, t1, span);
    N_CONST(cc, K_M);
    N_MUL_SI(cc, cc, 24);
    N_MUL(t1, t1, cc);
    N_SQR(t2, u);
    N_ADD_SI(x2, x2, 3);
    N_MUL(t2, t2, x2);
    N_ADD_SI(y2, y2, 3);
    N_MUL(t2, t2, y2);
    N_DIV(g->wj, t1, t2);                           /* w * jac */
    g->has_zeta = (pz->reg == 'B');
    if (g->has_zeta) {
        if (P->orient > 0) {
            if (kA == K_klo) {
                if (kB == K_khi) N_SET(g->zeta, z);
                else N_DIVC(g->zeta, zs, K_dk);
            } else {
                N_CONST(t1, K_r2i);
                N_CONST(t2, K_klo);
                N_SUB(cc, t1, t2);
                N_ADD(t1, zs, cc);
                N_DIVC(g->zeta, t1, K_dk);
            }
        } else {
            N_SI_SUB(t1, 1, z);
            if (kB == K_khi) {
                if (kA == K_klo) N_SET(g->zeta, t1);
                else {
                    N_MUL(t1, t1, span);
                    N_DIVC(g->zeta, t1, K_dk);
                }
            } else {
                N_MUL(t1, t1, span);
                N_CONST(t2, K_khi);
                N_CONST(cc, K_M);
                N_SUB(cc, t2, cc);
                N_ADD(t1, t1, cc);
                N_DIVC(g->zeta, t1, K_dk);
            }
        }
    }
    N_CLEAR(x2); N_CLEAR(y2); N_CLEAR(c1); N_CLEAR(c2); N_CLEAR(tau); N_CLEAR(span); N_CLEAR(zs);
    N_CLEAR(s2k); N_CLEAR(t); N_CLEAR(u); N_CLEAR(t1); N_CLEAR(t2); N_CLEAR(cc);
}

/* _geom and _weight: sigma, k2, k1 - m, k2 - m, kappa, zeta, Jacobian; then h and w * jac */
static void FN(geom)(FN(geom_t) *g, const piece_t *pz, const NT x, const NT y, const NT z,
                     const params_struct *P, EV *C)
{
    if (P->family == FAM_ALIGNED) {
        FN(geom_aligned)(g, pz, x, y, z, P, C);
        return;
    }
    NT Ls, t1, t2, span, jk2, u, cc;
    N_INIT(Ls); N_INIT(t1); N_INIT(t2); N_INIT(span); N_INIT(jk2); N_INIT(u); N_INIT(cc);
    int sa = pz->sa, sb = pz->sb;

    /* sigma */
    if (sa == K_ZERO) {
        N_CONST(Ls, sb);
        N_MUL(g->sig, x, Ls);
    } else {
        if ((sa == K_klo_m && sb == K_khi_m) || (sa == K_klo_M && sb == K_khi_M))
            N_CONST(Ls, K_dk);
        else {
            N_CONST(u, sb);
            N_CONST(cc, sa);
            N_SUB(Ls, u, cc);
        }
        N_MUL(t1, x, Ls);
        N_ADDC(g->sig, t1, sa);
    }
    /* k2 */
    if (pz->low_m) {
        N_CONST(u, K_M);
        N_CONST(cc, K_m);
        N_SUB(jk2, u, cc);
        N_MUL(g->k2m, y, jk2);
        N_ADDC(g->k2, g->k2m, K_m);
    } else {
        N_CSUB(jk2, K_M, g->sig);
        N_MUL(t1, y, jk2);
        N_ADD(g->k2, g->sig, t1);
        if (sa == K_m)
            N_MUL(t2, x, Ls);
        else {
            N_NEG(t2, g->sig);
            N_ADDC(t2, t2, K_m);
            N_NEG(t2, t2);                          /* sigma - m */
        }
        N_ADD(g->k2m, t2, t1);
    }
    /* kappa range */
    if (!pz->kA_c) {                                /* kA = ('s', 'm') */
        if (!pz->kB_c) {
            N_CONST(u, K_M);
            N_CONST(cc, K_m);
            N_SUB(span, u, cc);
        } else {
            int Ck = pz->kB;
            if (sb == minus_m(Ck)) {
                N_SI_SUB(t1, 1, x);
                N_MUL(span, Ls, t1);                /* Ls (1 - x) */
            } else {
                N_MUL(t1, x, Ls);
                N_CONST(u, Ck);
                N_CONST(cc, K_m);
                N_SUB(u, u, cc);
                if (sa != K_ZERO) {
                    N_CONST(cc, sa);
                    N_SUB(u, u, cc);
                }
                N_SUB(span, u, t1);
            }
        }
        N_MUL(g->k1m, z, span);
        N_ADDC(t1, g->sig, K_m);
        N_ADD(g->kap, t1, g->k1m);
    } else {
        int Ck = pz->kA;
        if (!pz->kB_c) {
            if (sa == minus_M(Ck))
                N_MUL(span, x, Ls);
            else {
                N_MUL(t1, x, Ls);
                N_CONST(u, K_M);
                if (sa == K_ZERO) {
                    N_CONST(cc, Ck);
                    N_SUB(u, u, cc);
                } else {
                    N_CONST(cc, sa);
                    N_ADD(u, u, cc);
                    N_CONST(cc, Ck);
                    N_SUB(u, u, cc);
                }
                N_ADD(span, t1, u);
            }
        } else
            N_CONST(span, K_dk);
        N_MUL(t1, z, span);
        N_ADDC(g->kap, t1, Ck);
        N_SUB(t1, g->kap, g->sig);
        N_NEG(t1, t1);
        N_ADDC(t1, t1, K_m);
        N_NEG(g->k1m, t1);                          /* kappa - sigma - m */
    }
    N_MUL(t1, Ls, jk2);
    N_MUL(g->jac, t1, span);

    /* zeta (band pieces) */
    g->has_zeta = (pz->reg == 'B');
    if (g->has_zeta) {
        int kAklo = pz->kA_c && pz->kA == K_klo, kBkhi = pz->kB_c && pz->kB == K_khi;
        if (P->orient > 0) {
            if (kAklo) {
                if (kBkhi)
                    N_SET(g->zeta, z);
                else {
                    N_MUL(t1, z, span);
                    N_DIVC(g->zeta, t1, K_dk);
                }
            } else if (sa == K_klo_m && sb == K_khi_m && kBkhi) {
                N_SI_SUB(t1, 1, x);
                N_MUL(t1, z, t1);
                N_ADD(g->zeta, x, t1);              /* x + z (1 - x) */
            } else {
                N_MUL(t1, x, Ls);                   /* d0 */
                if (sa == K_klo_m)
                    ;
                else if (sa == K_ZERO) {
                    N_CONST(u, K_m);
                    N_CONST(cc, K_klo);
                    N_SUB(u, u, cc);
                    N_ADD(t1, t1, u);
                } else {
                    N_CONST(u, K_m);
                    N_CONST(cc, sa);
                    N_ADD(u, u, cc);
                    N_CONST(cc, K_klo);
                    N_SUB(u, u, cc);
                    N_ADD(t1, t1, u);
                }
                N_MUL(t2, z, span);
                N_ADD(t1, t1, t2);
                N_DIVC(g->zeta, t1, K_dk);
            }
        } else {
            int kAsm = !pz->kA_c;
            if (kBkhi && kAsm && sa == K_klo_m && sb == K_khi_m) {
                N_SI_SUB(t1, 1, z);
                N_SI_SUB(t2, 1, x);
                N_MUL(g->zeta, t1, t2);             /* (1 - z)(1 - x) */
            } else if (kBkhi) {
                N_SI_SUB(t1, 1, z);
                if (kAklo)
                    N_SET(g->zeta, t1);
                else {
                    N_MUL(t1, t1, span);
                    N_DIVC(g->zeta, t1, K_dk);
                }
            } else {
                N_SI_SUB(t2, 1, x);
                N_MUL(t1, t2, Ls);                  /* (1 - x) Ls */
                if (sb != K_khi_M) {
                    N_CONST(u, K_khi);
                    N_CONST(cc, K_M);
                    N_SUB(u, u, cc);
                    N_CONST(cc, sb);
                    N_SUB(u, u, cc);
                    N_ADD(t1, t1, u);
                }
                N_SI_SUB(t2, 1, z);
                N_MUL(t2, t2, span);
                N_ADD(t1, t1, t2);
                N_DIVC(g->zeta, t1, K_dk);
            }
        }
    }

    /* _weight: Q1 = 4 k1m^2 + 3/2, Q2 = 4 k2m^2 + 3/2, t^2 = Q2 sig^2 / (Q1 k2^2), u = 1 + t^2,
     * w = 12 sig / (k2^2 Q1^2 u^2), h = sqrt(3 / (2 Q1 u)) */
    {
        NT Q1, Q2, k2s, uu, w;
        N_INIT(Q1); N_INIT(Q2); N_INIT(k2s); N_INIT(uu); N_INIT(w);
        N_SQR(Q1, g->k1m); N_MUL_SI(Q1, Q1, 4); N_ADD_D(Q1, Q1, 1.5);
        N_SQR(Q2, g->k2m); N_MUL_SI(Q2, Q2, 4); N_ADD_D(Q2, Q2, 1.5);
        N_SQR(k2s, g->k2);
        N_SQR(t1, g->sig);
        N_MUL(t1, Q2, t1);
        N_MUL(t2, Q1, k2s);
        N_DIV(t1, t1, t2);
        N_ADD_SI(uu, t1, 1);
        N_MUL_SI(t1, g->sig, 12);
        N_SQR(t2, Q1);
        N_MUL(t2, k2s, t2);
        N_SQR(w, uu);
        N_MUL(t2, t2, w);
        N_DIV(w, t1, t2);                           /* w */
        N_MUL(t1, Q1, uu);
        N_SET_D(t2, 1.5);
        N_DIV(t1, t2, t1);
        N_SQRT(g->h, t1);                           /* h */
        N_MUL(g->wj, w, g->jac);
        N_CLEAR(Q1); N_CLEAR(Q2); N_CLEAR(k2s); N_CLEAR(uu); N_CLEAR(w);
    }
    N_CLEAR(Ls); N_CLEAR(t1); N_CLEAR(t2); N_CLEAR(span); N_CLEAR(jk2); N_CLEAR(u); N_CLEAR(cc);
}

/* integrand: values of the requested outputs (times w * jac); have[q] = 0 marks an identically
 * zero output. full = 0 omits the band term (bounded separately). D, H and Tk share the value. */
static void FN(integrand)(NTS *res, int *have, const piece_t *pz, const NT x, const NT y, const NT z,
                          const params_struct *P, const int *outs, int nouts, int full, EV *C)
{
    FN(geom_t) g;
    NT RA, ps, val, ga, gb, t1, t2, r, mr, pr;
    int grads = 0, hga = 0, hgb = 0;
    for (int q = 0; q < nouts; q++)
        if (outs[q] == OUT_DA || outs[q] == OUT_DB)
            grads = 1;
    FN(geom_init)(&g, C);
    N_INIT(RA); N_INIT(ps); N_INIT(val); N_INIT(ga); N_INIT(gb); N_INIT(t1); N_INIT(t2);
    N_INIT(r); N_INIT(mr); N_INIT(pr);
    FN(geom)(&g, pz, x, y, z, P, C);

    N_MUL_SI(t1, g.h, 2);
    N_CONST(RA, K_a);
    N_DIV(RA, RA, t1);                              /* R_A = a / (2 h) */
    if (pz->reg == 'A' || (pz->reg == 'B' && P->orient > 0)) {
        N_PSI(ps, RA);
        N_MULC(val, g.h, K_a);
        N_MUL(val, val, ps);
        N_MUL_SI(val, val, 2);                      /* 2 a h Psi(R_A) */
        if (grads) {
            N_MUL(ga, g.h, ps);
            N_MUL_SI(ga, ga, 2);
            N_PT(t1, RA);
            N_MULC(t1, t1, K_a);
            N_SUB(ga, ga, t1);                      /* 2 h Psi(R_A) - a P(R_A) */
            hga = 1;
        }
    } else {
        NT hk, RP;
        N_INIT(hk); N_INIT(RP);
        N_MUL(hk, g.h, g.kap);
        N_MUL_SI(t1, hk, 2);
        N_CONST(RP, K_b);
        N_DIV(RP, RP, t1);                          /* R_P = b / (2 h kappa) */
        N_PSI(ps, RP);
        N_MULC(val, hk, K_b);
        N_MUL(val, val, ps);
        N_MUL_SI(val, val, 2);                      /* 2 b h kappa Psi(R_P) */
        if (grads) {
            N_MUL(gb, hk, ps);
            N_MUL_SI(gb, gb, 2);
            N_PT(t1, RP);
            N_MULC(t1, t1, K_b);
            N_SUB(gb, gb, t1);
            hgb = 1;
        }
        N_CLEAR(hk); N_CLEAR(RP);
    }
    if (pz->reg == 'B' && full) {
        N_DIV(r, RA, g.zeta);                       /* r = R_A / zeta */
        N_PSI(t1, r);
        N_MULC(t2, g.h, K_b2a2);
        N_MUL(t2, t2, g.zeta);
        N_MUL(t2, t2, t1);
        N_MUL_SI(t2, t2, 2);
        N_DIVC(t2, t2, K_a);
        N_ADD(val, val, t2);                        /* + 2 h (b^2 - a^2) zeta Psi(r) / a */
        if (grads) {
            N_MT(mr, r);
            N_PT(pr, r);
            N_MULC(t1, pr, K_a);
            N_MUL(t2, g.h, mr);
            N_SUB(t1, t1, t2);
            N_MUL_SI(t1, t1, 2 * P->orient);        /* (a P(r) - h M(r)) 2 orient */
            if (hga) N_ADD(ga, ga, t1); else { N_SET(ga, t1); hga = 1; }
            N_MUL(t1, g.h, g.kap);
            N_MUL(t1, t1, mr);
            N_MULC(t2, pr, K_b);
            N_SUB(t1, t1, t2);
            N_MUL_SI(t1, t1, 2 * P->orient);        /* (h kappa M(r) - b P(r)) 2 orient */
            if (hgb) N_ADD(gb, gb, t1); else { N_SET(gb, t1); hgb = 1; }
        }
    }
    for (int q = 0; q < nouts; q++) {
        int out = outs[q];
        if (out == OUT_DA) { have[q] = hga; if (hga) N_MUL(res + q, ga, g.wj); }
        else if (out == OUT_DB) { have[q] = hgb; if (hgb) N_MUL(res + q, gb, g.wj); }
        else { N_MUL(res + q, val, g.wj); have[q] = 1; }
    }
    FN(geom_clear)(&g, C);
    N_CLEAR(RA); N_CLEAR(ps); N_CLEAR(val); N_CLEAR(ga); N_CLEAR(gb); N_CLEAR(t1);
    N_CLEAR(t2); N_CLEAR(r); N_CLEAR(mr); N_CLEAR(pr);
}
