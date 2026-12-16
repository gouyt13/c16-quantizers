"""Size of the quadrature error of the floating-point reference derivatives (not a proof).

test_fam_c.py compares the certified enclosures of the C16 family with the reference quadrature
Population(256) of experiments/numerics/radii/population.py. At two pairs of radii the reference
derivatives lie just outside their enclosures. This script evaluates the reference at these two
pairs with four rules: the rule of the comparison (256 nodes, one panel for each theta), the
second rule of the paper (128 nodes, two panels) and two finer ones (256 nodes, two panels; 512
nodes, eight panels). The differences between the rules show the size of the error of the
reference derivatives. With --workers W the chunks of angles of Population.__call__ are evaluated
by W processes and summed in the same order, so the values do not depend on W.

Usage: python ref_rule_check.py ../numerics/radii/population.py [--workers W] --out ../../results/certified/certified_ref_rule_check.json
"""
import argparse
import json
import multiprocessing as mp

import numpy as np

from envmeta import environment
from test_fam_c import load_population

PAIRS = [(1.69785, 1.7083841254823229), (1.7, 1.7)]     # the two pairs of test_fam_c.py in question
RULES = [(256, 1), (128, 2), (256, 2), (512, 8)]         # (nodes, panels for each theta); first = reference
CHUNK = 4096                                             # chunk of angles, as in Population.__call__
POP = None


def chunk(args):
    start, ab = args
    sl = slice(start, start + CHUNK)
    return POP._chunk(ab, POP.c1[sl], POP.c2[sl], POP.d1[sl], POP.d2[sl], POP.weights[sl])


def evaluate(pop, ab, workers):
    """Population.__call__ with the chunks spread over processes; partial sums in chunk order."""
    global POP
    POP = pop
    tasks = [(start, ab) for start in range(0, len(pop.c1), CHUNK)]
    if workers > 1:
        with mp.get_context('fork').Pool(workers) as pool:
            parts = pool.map(chunk, tasks, chunksize=1)
    else:
        parts = map(chunk, tasks)
    total, gradient = 0., np.zeros(2)
    for value, g in parts:
        total += value
        gradient += g
    return 1 - total / 4, gradient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('population')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out')
    args = ap.parse_args()
    mod = load_population(args.population)
    rows = []
    for n, panels in RULES:
        pop = mod.Population(n, panels)
        for a, b in PAIRS:
            D, g = evaluate(pop, np.array([a, b]), args.workers)
            rows.append(dict(a=a, b=b, nodes=n, panels=panels, D=float(D), da=float(g[0]), db=float(g[1])))
            print(rows[-1], flush=True)
    out = dict(rows=rows, reference_rule=list(RULES[0]), environment=environment(),
               note='Floating-point reference quadrature with four rules; compare with the enclosures in '
                    'logs/certified_test_fam.log.')
    if args.out:
        json.dump(out, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
