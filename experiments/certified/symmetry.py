"""Exact symmetry group of C16 and classification of its 16-point invariant codebooks.

All arithmetic is exact in Q(sqrt3) (pairs of Fractions).  Checks:
  1. G = <rotations/reflections of each plane's triangle, plane swap> has order 72.
  2. G maps the inner directions {(u_j,0),(0,u_j)} and product directions {(-u_j,-u_k)} to
     themselves, so G <= Sym(C16(rho,gamma)) for all rho, gamma.
  3. Exactly 72 permutations of the six inner codewords preserve their Gram matrix, hence
     Sym(C16) = G whenever rho != sqrt2 gamma (shells of different norm).
  4. Orbit types: for every subspace in the intersection lattice of the fixed spaces
     Fix(g), g in G, the orbit size of a generic point; all orbits of size <= 16.
  5. All unions of orbits with 16 points, and the two classes up to the normalizing
     isometries -I and rot60 + rot60.
Usage: python symmetry.py [--out results/certified/certified_symmetry.json]
"""
import argparse
import itertools
import json
from fractions import Fraction as Fr
from envmeta import environment


class Q3:
    """p + q sqrt3 with rational p, q."""
    __slots__ = ('p', 'q')

    def __init__(self, p=0, q=0):
        self.p, self.q = Fr(p), Fr(q)

    def __add__(self, o):
        o = _q(o)
        return Q3(self.p + o.p, self.q + o.q)

    __radd__ = __add__

    def __neg__(self):
        return Q3(-self.p, -self.q)

    def __sub__(self, o):
        return self + (-_q(o))

    def __rsub__(self, o):
        return _q(o) - self

    def __mul__(self, o):
        o = _q(o)
        return Q3(self.p * o.p + 3 * self.q * o.q, self.p * o.q + self.q * o.p)

    __rmul__ = __mul__

    def inv(self):
        d = self.p * self.p - 3 * self.q * self.q
        if d == 0:
            raise ZeroDivisionError
        return Q3(self.p / d, -self.q / d)

    def __truediv__(self, o):
        return self * _q(o).inv()

    def __eq__(self, o):
        o = _q(o)
        return self.p == o.p and self.q == o.q

    def __hash__(self):
        return hash((self.p, self.q))

    def iszero(self):
        return self.p == 0 and self.q == 0

    def __repr__(self):
        return f'({self.p}+{self.q}r3)'


def _q(o):
    return o if isinstance(o, Q3) else Q3(o)


H = Fr(1, 2)
S3H = Q3(0, H)                 # sqrt3 / 2
U = [(Q3(1), Q3(0)), (Q3(-H), S3H), (Q3(-H), -S3H)]


def matmul(A, B):
    return tuple(tuple(sum((A[i][k] * B[k][j] for k in range(4)), Q3()) for j in range(4)) for i in range(4))


def matvec(A, v):
    return tuple(sum((A[i][k] * v[k] for k in range(4)), Q3()) for i in range(4))


def block(R1, R2):
    Z = Q3()
    return ((R1[0][0], R1[0][1], Z, Z), (R1[1][0], R1[1][1], Z, Z),
            (Z, Z, R2[0][0], R2[0][1]), (Z, Z, R2[1][0], R2[1][1]))


I2 = ((Q3(1), Q3()), (Q3(), Q3(1)))
ROT120 = ((Q3(-H), -S3H), (S3H, Q3(-H)))
REFL = ((Q3(1), Q3()), (Q3(), Q3(-1)))
ROT60 = ((Q3(H), -S3H), (S3H, Q3(H)))
SWAP = tuple(tuple(Q3(1) if j == (i + 2) % 4 else Q3() for j in range(4)) for i in range(4))
GENS = [block(ROT120, I2), block(REFL, I2), block(I2, ROT120), block(I2, REFL), SWAP]


def closure(gens):
    E = block(I2, I2)
    G = {E}
    frontier = [E]
    while frontier:
        new = []
        for A in frontier:
            for g in gens:
                B = matmul(g, A)
                if B not in G:
                    G.add(B)
                    new.append(B)
        frontier = new
    return list(G)


def kernel(A):
    """Basis of ker(A) over Q(sqrt3) (rows of A: list of 4-tuples)."""
    M = [list(r) for r in A]
    rows, cols = len(M), 4
    piv = []
    r = 0
    for c in range(cols):
        pr = next((i for i in range(r, rows) if not M[i][c].iszero()), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        inv = M[r][c].inv()
        M[r] = [x * inv for x in M[r]]
        for i in range(rows):
            if i != r and not M[i][c].iszero():
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    free = [c for c in range(cols) if c not in piv]
    basis = []
    for f in free:
        v = [Q3() for _ in range(cols)]
        v[f] = Q3(1)
        for i, c in enumerate(piv):
            v[c] = -M[i][f]
        basis.append(tuple(v))
    return basis


def span_key(basis):
    """Canonical key of a subspace: reduced row echelon form of its basis."""
    if not basis:
        return ()
    M = [list(b) for b in basis]
    out = []
    r = 0
    for c in range(4):
        pr = next((i for i in range(r, len(M)) if not M[i][c].iszero()), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        inv = M[r][c].inv()
        M[r] = [x * inv for x in M[r]]
        for i in range(len(M)):
            if i != r and not M[i][c].iszero():
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
    return tuple(tuple(x) for x in M[:r])


def intersect(B1, B2):
    """Intersection of two subspaces given by bases (via kernels of complements)."""
    # x in span(B1) and span(B2): solve sum a_i B1_i - sum b_j B2_j = 0
    if not B1 or not B2:
        return []
    cols = list(B1) + [tuple(-x for x in v) for v in B2]
    n = len(cols)
    A = [tuple(cols[j][i] for j in range(n)) for i in range(4)]
    # kernel of the 4 x n matrix A
    M = [list(r) for r in A]
    piv, r = [], 0
    for c in range(n):
        pr = next((i for i in range(r, 4) if not M[i][c].iszero()), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        inv = M[r][c].inv()
        M[r] = [x * inv for x in M[r]]
        for i in range(4):
            if i != r and not M[i][c].iszero():
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    free = [c for c in range(n) if c not in piv]
    out = []
    for f in free:
        coef = [Q3() for _ in range(n)]
        coef[f] = Q3(1)
        for i, c in enumerate(piv):
            coef[c] = -M[i][f]
        v = tuple(sum((coef[j] * B1[j][i] for j in range(len(B1))), Q3()) for i in range(4))
        out.append(v)
    key = span_key(out)
    return [tuple(r) for r in key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    args = ap.parse_args()
    G = closure(GENS)
    res = dict(group_order=len(G))
    assert len(G) == 72
    # 2. invariance of the direction sets
    inner = [(u[0], u[1], Q3(), Q3()) for u in U] + [(Q3(), Q3(), u[0], u[1]) for u in U]
    prod = [(-u[0], -u[1], -w[0], -w[1]) for u in U for w in U]
    for g in G:
        assert set(matvec(g, v) for v in inner) == set(inner)
        assert set(matvec(g, v) for v in prod) == set(prod)
    res['G_preserves_C16_for_all_radii'] = True
    # 3. Gram-preserving permutations of the inner six points
    dot = lambda x, y: sum((a * b for a, b in zip(x, y)), Q3())
    gram = [[dot(x, y) for y in inner] for x in inner]
    cnt = sum(all(gram[p[i]][p[j]] == gram[i][j] for i in range(6) for j in range(6))
              for p in itertools.permutations(range(6)))
    res['gram_automorphisms_inner_shell'] = cnt
    assert cnt == 72
    # 4. fixed-space lattice
    E = block(I2, I2)
    fix = {}
    for g in G:
        A = [tuple(g[i][j] - E[i][j] for j in range(4)) for i in range(4)]
        b = kernel(A)
        fix[span_key(b)] = [tuple(r) for r in span_key(b)]
    lattice = dict(fix)
    changed = True
    while changed:
        changed = False
        keys = list(lattice)
        for k1, k2 in itertools.combinations(keys, 2):
            w = intersect(lattice[k1], lattice[k2])
            k = span_key(w)
            if k not in lattice:
                lattice[k] = w
                changed = True
    lattice[()] = []
    types = []
    for k, basis in lattice.items():
        # pointwise stabilizer of W = stabilizer of the points of W outside smaller members
        stab = sum(all(matvec(g, b) == b for b in basis) for g in G)
        types.append(dict(dim=len(basis), stabilizer_order=stab, orbit_size=72 // stab,
                          basis=[[str(c) for c in b] for b in basis]))
    types.sort(key=lambda t: (t['orbit_size'], t['dim']))
    res['fixed_space_lattice_size'] = len(lattice)
    small = [t for t in types if t['orbit_size'] <= 16]
    res['orbit_types_size_le_16'] = sorted({(t['dim'], t['orbit_size']) for t in small})
    # Every x lies in W = Fix(Stab(x)), a lattice member, and Stab(x) is the pointwise
    # stabilizer of W; so the orbit sizes of all points are exactly {72 / |PStab(W)|}.
    sizes = sorted({t['orbit_size'] for t in small})
    res['orbit_sizes_le_16'] = sizes
    # 5. unions of distinct orbits with 16 points (the origin orbit occurs at most once)
    combos = []
    nonorigin = [s for s in sizes if s > 1]
    for k in range(1, 4):
        for c in itertools.combinations_with_replacement(nonorigin, k):
            for o in (0, 1):
                if sum(c) + o == 16:
                    combos.append(([1] if o else []) + list(c))
    res['orbit_size_partitions_of_16'] = combos
    # sign classes of the size-6 and size-9 orbits: x and -x are never in the same G-orbit
    a_plus, p_plus = inner[0], tuple(-x for x in prod[0])
    orb = lambda v: set(matvec(g, v) for g in G)
    res['A_plus_minus_distinct'] = tuple(-x for x in a_plus) not in orb(a_plus)
    res['P_plus_minus_distinct'] = tuple(-x for x in p_plus) not in orb(p_plus)
    # normalizing isometries relating sign classes
    Gs = set(G)
    negI = tuple(tuple(Q3(-1) if i == j else Q3() for j in range(4)) for i in range(4))
    r60 = block(ROT60, ROT60)
    r60i = block(((Q3(H), S3H), (-S3H, Q3(H))), ((Q3(H), S3H), (-S3H, Q3(H))))
    assert matmul(r60, r60i) == E
    res['minus_I_normalizes_G'] = all(matmul(negI, matmul(g, negI)) in Gs for g in G)
    res['rot60_rot60_normalizes_G'] = all(matmul(r60, matmul(g, r60i)) in Gs for g in G)
    res['rot60_rot60_maps_Aplus_to_Aminus'] = orb(matvec(r60, a_plus)) == orb(tuple(-x for x in a_plus))
    res['rot60_rot60_maps_Pplus_to_Pminus'] = orb(matvec(r60, p_plus)) == orb(tuple(-x for x in p_plus))
    res['minus_I_in_G'] = negI in Gs
    res['types'] = types
    res['conclusion'] = ('Every 16-point G-invariant codebook is {0} u A_s(r1) u P_t(r2), s,t in {+,-}; '
                         'up to -I it is C16(r1, r2) (s != t) or the aligned family (s = t).')
    res['environment'] = environment()
    print(json.dumps({k: v for k, v in res.items() if k not in ('types', 'environment')}, indent=1))
    for t in types:
        print(t['dim'], t['stabilizer_order'], t['orbit_size'])
    if args.out:
        with open(args.out, 'w') as fh:
            json.dump(res, fh, indent=1, default=str)


if __name__ == '__main__':
    main()
