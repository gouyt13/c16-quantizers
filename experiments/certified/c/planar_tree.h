/* Shared by planar_cover and planar_inner_cover: the leaves of a bisection tree written by planar_cover_plan, their
 * lattice coordinates as exact rationals, the exact check that the leaves tile the root box, and the table of corners. */
#ifndef PLANAR_TREE_H
#define PLANAR_TREE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <flint/fmpq.h>

typedef struct { char kind; int64_t lo[5], hi[5]; double flb; } leaf_t;
static leaf_t *LF; static long NL; static int LMAXV;
static fmpq RLO[5], SPAN[5]; static fmpq_t UQ;

static void coordq(fmpq_t r, int j, int64_t k)       /* lo_j + k span_j / 2^LMAX */
{
    fmpq_set_si(r, k, 1); fmpq_div_2exp(r, r, LMAXV); fmpq_mul(r, r, SPAN + j); fmpq_add(r, r, RLO + j);
}

/* the leaves idx[0..n-1] tile the lattice box [lo, hi]: a single leaf equal to the box, or a midplane that no leaf
 * crosses, with both halves tiled */
static int tile(long *idx, long n, const int64_t *lo, const int64_t *hi)
{
    if (n < 1) return 0;
    if (n == 1) {
        for (int j = 0; j < 5; j++) if (LF[idx[0]].lo[j] != lo[j] || LF[idx[0]].hi[j] != hi[j]) return 0;
        return 1;
    }
    for (int j = 0; j < 5; j++) {
        int64_t w = hi[j] - lo[j];
        if (w < 2 || (w & 1)) continue;
        int64_t mid = lo[j] + w / 2; long nl = 0; int cross = 0;
        for (long i = 0; i < n && !cross; i++) {
            const leaf_t *l = LF + idx[i];
            if (l->hi[j] <= mid) nl++; else if (l->lo[j] < mid) cross = 1;
        }
        if (cross || nl == 0 || nl == n) continue;
        long a = 0, b = n - 1;
        while (a <= b) { if (LF[idx[a]].hi[j] <= mid) a++; else { long s = idx[a]; idx[a] = idx[b]; idx[b] = s; b--; } }
        int64_t l2[5], h2[5];
        memcpy(l2, lo, sizeof l2); memcpy(h2, hi, sizeof h2); h2[j] = mid; l2[j] = mid;
        return tile(idx, nl, lo, h2) && tile(idx + nl, n - nl, l2, hi);
    }
    return 0;
}


/* reads the plan: family, mode, threshold (as a string and in UQ), root box, leaves; cnt = numbers of P, O, I leaves.
 * Refused (nonzero): a malformed header, a lattice exponent outside 1..40, a kind other than the single letters
 * P, O, I, a leaf that is not 0 <= lo < hi <= 2^LMAX in every coordinate, missing or extra data. */
static int read_plan(const char *path, char *fam, char *mode, char *us, long *cnt)
{
    FILE *fp = fopen(path, "r"); char tok[5][64];
    if (!fp || fscanf(fp, "%15s %15s %d %ld %63s", fam, mode, &LMAXV, &NL, us) != 5) return 1;
    if (LMAXV < 1 || LMAXV > 40 || NL < 1 || NL > 100000000L) return 1;
    fmpq_init(UQ); if (fmpq_set_str(UQ, us, 10)) return 1;
    for (int r = 0; r < 2; r++) {
        if (fscanf(fp, "%63s %63s %63s %63s %63s", tok[0], tok[1], tok[2], tok[3], tok[4]) != 5) return 1;
        for (int j = 0; j < 5; j++) { fmpq *q = (r ? SPAN : RLO) + j; fmpq_init(q); if (fmpq_set_str(q, tok[j], 10)) return 1; }
    }
    LF = malloc((size_t) NL * sizeof(leaf_t));
    if (!LF) { fprintf(stderr, "out of memory\n"); exit(1); }
    if (!LF) return 1;
    cnt[0] = cnt[1] = cnt[2] = 0;
    const int64_t one = (int64_t) 1 << LMAXV;
    for (long i = 0; i < NL; i++) {
        char kd[4]; long long x;
        if (fscanf(fp, "%3s", kd) != 1 || kd[1] != '\0' || (kd[0] != 'P' && kd[0] != 'O' && kd[0] != 'I')) return 1;
        LF[i].kind = kd[0];
        for (int j = 0; j < 5; j++) { if (fscanf(fp, "%lld", &x) != 1 || x < 0 || x > one) return 1; LF[i].lo[j] = x; }
        for (int j = 0; j < 5; j++) { if (fscanf(fp, "%lld", &x) != 1 || x <= LF[i].lo[j] || x > one) return 1; LF[i].hi[j] = x; }
        if (fscanf(fp, "%lf", &LF[i].flb) != 1) return 1;
        cnt[kd[0] == 'P' ? 0 : kd[0] == 'O' ? 1 : 2]++;
    }
    { char extra; if (fscanf(fp, " %c", &extra) == 1) return 1; }
    fclose(fp);
    return 0;
}
/* the leaves tile the root box [0, 2^LMAX]^5 */
static int leaves_tile_root(void)
{
    long *idx = malloc(NL * sizeof(long));
    if (!idx) { fprintf(stderr, "out of memory\n"); exit(1); }
    for (long i = 0; i < NL; i++) idx[i] = i;
    int64_t zl[5] = {0, 0, 0, 0, 0}, zh[5]; for (int j = 0; j < 5; j++) zh[j] = (int64_t)1 << LMAXV;
    int ok = tile(idx, NL, zl, zh);
    free(idx);
    return ok;
}
/* sum r_j^2 / 2 of a leaf, r_j = span_j (hi_j - lo_j) / 2^(LMAX + 1) */
static void leaf_loss(fmpq_t loss, const leaf_t *l)
{
    fmpq_t r, t; fmpq_init(r); fmpq_init(t); fmpq_zero(loss);
    for (int j = 0; j < 5; j++) {
        fmpq_set_si(r, l->hi[j] - l->lo[j], 1); fmpq_div_2exp(r, r, LMAXV + 1); fmpq_mul(r, r, SPAN + j);
        fmpq_mul(t, r, r); fmpq_add(loss, loss, t);
    }
    fmpq_div_2exp(loss, loss, 1);
    fmpq_clear(r); fmpq_clear(t);
}

typedef struct { int64_t k[5]; } ckey_t;
typedef struct { ckey_t key; double need, val; int N, used; } slot_t;
static slot_t *TAB; static size_t TSZ;
static size_t hash5(const ckey_t *k)
{
    uint64_t h = 0;
    for (int i = 0; i < 5; i++) {                      /* splitmix64 finalizer: the keys have many trailing zero bits */
        uint64_t x = (uint64_t)k->k[i] + 0x9e3779b97f4a7c15ULL * (uint64_t)(i + 1) + h;
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; x ^= x >> 31; h = x;
    }
    return (size_t)h;
}
static slot_t *slot(const ckey_t *k)
{
    size_t i = hash5(k) & (TSZ - 1), probes = 0;
    while (TAB[i].used && memcmp(&TAB[i].key, k, sizeof(ckey_t))) {
        i = (i + 1) & (TSZ - 1);
        if (++probes > TSZ) { fprintf(stderr, "corner table full\n"); exit(1); }
    }
    if (!TAB[i].used) { TAB[i].used = 1; TAB[i].key = *k; TAB[i].need = INFINITY; TAB[i].N = 0; TAB[i].val = -INFINITY; }
    return TAB + i;
}

#endif
