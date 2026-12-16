"""Independent Monte Carlo check (explicit 16-codeword enumeration, no folding) of the
certified enclosures for both families.  Statistical evidence only.
Usage: python mc_check.py [--out results/certified/certified_mc_check.json]"""
import argparse
import json
import float_aligned as fa
from envmeta import environment

CASES = [('c16', 1.69785, 1.7083841254823229), ('aligned', 1.96879, 1.48814),
         ('aligned', 1.7, 1.71), ('c16', 1.2, 2.5), ('aligned', 0.6, 2.9)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    ap.add_argument('--n', type=int, default=2 ** 22)
    ap.add_argument('--reps', type=int, default=16)
    args = ap.parse_args()
    rows = []
    for fam, a, b in CASES:
        m, se = fa.D_mc(a, b, fam, n=args.n, reps=args.reps, seed=20261107)
        rows.append(dict(family=fam, a=a, b=b, mc_mean=float(m), mc_stderr=float(se),
                         n_per_rep=args.n, reps=args.reps))
        print(rows[-1], flush=True)
    out = dict(rows=rows, seed=20261107, environment=environment(),
               note='Monte Carlo with explicit nearest-codeword search; compare with certified enclosures.')
    if args.out:
        json.dump(out, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
