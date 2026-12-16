/* Reading numbers and flags from the JSON output of another certificate, by the path of keys and not by a search for a
 * key anywhere in the file: a key is looked up at depth 1 of a given object and must occur there once; a value must
 * end where its token ends; numbers must be finite decimal numbers, and their count and the shape of their array
 * are fixed. The outputs write interval ends as doubles with 17
 * significant digits, so reading them back with strtod gives the same doubles. */
#ifndef CERTREAD_H
#define CERTREAD_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CR_FN __attribute__((unused)) static

/* the whole file, NUL-terminated, or NULL */
CR_FN char *cr_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *b = NULL; long n = -1;
    if (!fseek(f, 0, SEEK_END) && (n = ftell(f)) >= 0 && !fseek(f, 0, SEEK_SET) && (b = malloc((size_t) n + 1)) != NULL
        && fread(b, 1, (size_t) n, f) == (size_t) n) b[n] = '\0';
    else { free(b); b = NULL; }
    fclose(f);
    if (b && strlen(b) != (size_t) n) { free(b); b = NULL; }     /* a NUL inside the file */
    return b;
}
CR_FN const char *cr_skip(const char *p) { while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') p++; return p; }
/* the top-level object, if the whole text is well formed as far as this reader goes: every string is closed, the
 * brackets match in kind, and only white space follows the object */
CR_FN const char *cr_root(const char *buf)
{
    const char *p0 = buf ? cr_skip(buf) : NULL;
    if (!p0 || *p0 != '{') return NULL;
    char st[64]; int d = 0;
    for (const char *p = p0; *p; p++) {
        if (*p == '"') {
            for (p++; *p && *p != '"'; p++) if (*p == '\\' && p[1]) p++;
            if (!*p) return NULL;
        } else if (*p == '{' || *p == '[') { if (d == 64) return NULL; st[d++] = *p; }
        else if (*p == '}' || *p == ']') {
            if (d == 0 || st[d - 1] != (*p == '}' ? '{' : '[')) return NULL;
            if (--d == 0) return *cr_skip(p + 1) ? NULL : p0;
        }
    }
    return NULL;
}
/* the value of key at depth 1 of the object at obj ('{'); NULL if the key is absent or occurs twice there, or if
 * the object is not closed. Keys are compared as written (the outputs of the certificates use no escapes). */
CR_FN const char *cr_value(const char *obj, const char *key)
{
    if (!obj || *obj != '{') return NULL;
    size_t kl = strlen(key); int depth = 0, closed = 0; const char *found = NULL;
    for (const char *p = obj; *p; p++) {
        if (*p == '"') {
            const char *q = p + 1;
            while (*q && *q != '"') { if (*q == '\\' && q[1]) q++; q++; }
            if (!*q) return NULL;
            if (depth == 1 && (size_t) (q - p - 1) == kl && !strncmp(p + 1, key, kl)) {
                const char *r = cr_skip(q + 1);
                if (*r == ':') { if (found) return NULL; found = cr_skip(r + 1); }
            }
            p = q;
        } else if (*p == '{' || *p == '[') depth++;
        else if (*p == '}' || *p == ']') { if (--depth == 0) { closed = 1; break; } }
    }
    return closed ? found : NULL;
}
/* a value ends at a comma or at the end of its object or array */
CR_FN int cr_ends(const char *p) { p = cr_skip(p); return *p == ',' || *p == '}' || *p == ']'; }
CR_FN const char *cr_object(const char *obj, const char *key) { const char *v = cr_value(obj, key); return v && *v == '{' ? v : NULL; }
CR_FN int cr_true(const char *obj, const char *key) { const char *v = cr_value(obj, key); return v && !strncmp(v, "true", 4) && cr_ends(v + 4); }
CR_FN int cr_string_is(const char *obj, const char *key, const char *s)
{
    const char *v = cr_value(obj, key); size_t n = strlen(s);
    return v && *v == '"' && !strncmp(v + 1, s, n) && v[1 + n] == '"' && cr_ends(v + 2 + n);
}
/* one finite decimal number at *pp, advanced past it; 0 on success */
CR_FN int cr_num(const char **pp, double *x)
{
    const char *p = cr_skip(*pp), *q = p; char *e;
    /* the JSON grammar: -? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)? */
    if (*q == '-') q++;
    if (*q == '0') q++;
    else if (*q >= '1' && *q <= '9') { while (*q >= '0' && *q <= '9') q++; }
    else return 1;
    if (*q == '.') { q++; if (!(*q >= '0' && *q <= '9')) return 1; while (*q >= '0' && *q <= '9') q++; }
    if (*q == 'e' || *q == 'E') { q++; if (*q == '+' || *q == '-') q++; if (!(*q >= '0' && *q <= '9')) return 1; while (*q >= '0' && *q <= '9') q++; }
    *x = strtod(p, &e);
    if (e != q || !isfinite(*x)) return 1;
    *pp = e;
    return 0;
}
/* an array of exactly n numbers at *pp, advanced past it; 0 on success */
CR_FN int cr_arr(const char **pp, double *out, int n)
{
    const char *p = cr_skip(*pp);
    if (*p++ != '[') return 1;
    for (int k = 0; k < n; k++) {
        if (cr_num(&p, out + k)) return 1;
        p = cr_skip(p);
        if (*p++ != (k + 1 < n ? ',' : ']')) return 1;
    }
    *pp = p;
    return 0;
}
/* the value of key is an array of exactly n values true */
CR_FN int cr_all_true(const char *obj, const char *key, int n)
{
    const char *p = cr_value(obj, key);
    if (!p || *p++ != '[') return 0;
    for (int k = 0; k < n; k++) {
        p = cr_skip(p);
        if (strncmp(p, "true", 4)) return 0;
        p = cr_skip(p + 4);
        if (*p++ != (k + 1 < n ? ',' : ']')) return 0;
    }
    return cr_ends(p);
}
/* the value of key as one number, as an array of n numbers, as an array of r arrays of c numbers; 0 on success */
CR_FN int cr_scalar(const char *obj, const char *key, double *x)
{
    const char *p = cr_value(obj, key);
    return !p || cr_num(&p, x) || !cr_ends(p);
}
CR_FN int cr_vector(const char *obj, const char *key, double *out, int n)
{
    const char *p = cr_value(obj, key);
    return !p || cr_arr(&p, out, n) || !cr_ends(p);
}
CR_FN int cr_matrix(const char *obj, const char *key, double *out, int r, int c)
{
    const char *p = cr_value(obj, key);
    if (!p || *p++ != '[') return 1;
    for (int k = 0; k < r; k++) {
        if (cr_arr(&p, out + k * c, c)) return 1;
        p = cr_skip(p);
        if (*p++ != (k + 1 < r ? ',' : ']')) return 1;
    }
    return !cr_ends(p);
}

#endif
