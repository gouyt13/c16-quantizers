"""Cross-checks of the certified C16-family enclosures (C program c/fam_enclosures) against
independent floating-point quadrature (not a proof; Appendix D-A).

C16 family: population.py from c16_population_radii_20261106.zip (path argv[1]); aligned family:
float_aligned.DG_quad (tensor GL, psi split at the axis switch and at the radial-regime boundaries,
analytic gradient). Values are printed to full precision.
Includes a > b, far-apart radii, and parameter boxes touching the diagonal a = b.

Usage: python test_fam_c.py POPULATION_PY FAM_ENCLOSURES_BIN
"""
import importlib.util
import subprocess
import sys

import numpy as np

import float_aligned as fa


def load_population(path):
    spec = importlib.util.spec_from_file_location('population', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    pop = load_population(sys.argv[1]).Population(256)
    proc = subprocess.Popen([sys.argv[2]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(line):
        proc.stdin.write(line + '\n')
        proc.stdin.flush()
        return proc.stdout.readline().split()

    ref_c16 = lambda a, b: pop(np.array([a, b]))
    ref_al = lambda a, b: fa.DG_quad(a, b, n=80)
    c16_cases = [(1.69785, 1.7083841254823229), (1.2, 2.5), (2.5, 1.2), (1.0, 1.05),
                 (1.75, 1.69), (0.5, 3.0), (3.0, 0.5), (1.3, 0.7), (0.3, 0.45),
                 (2.0, 1.25), (2.25, 1.5), (1.7, 1.7)]      # b/a in (0.60, 0.71): wedge-tip face
    al_cases = [(1.96879, 1.48814), (1.2, 2.0), (2.0, 1.2), (1.7, 1.71), (0.6, 2.9)]
    for fam, cases, ref in (('c16', c16_cases, ref_c16), ('aligned', al_cases, ref_al)):
        for a0, b0 in cases:
            w = ask(f'point {fam} {a0!r} {b0!r} 1e-8')
            pieces, Dl, Dh, al, ah, bl, bh, sec = w[1], w[3], w[4], w[6], w[7], w[9], w[10], w[12]
            Dr, g = ref(a0, b0)
            print(f'{fam} a={a0} b={b0} pieces={pieces}: D [{float(Dl)!r},{float(Dh)!r}]'
                  f' ref {float(Dr)!r}; da [{float(al)!r},{float(ah)!r}] ref {float(g[0])!r};'
                  f' db [{float(bl)!r},{float(bh)!r}] ref {float(g[1])!r}; {float(sec):.0f}s', flush=True)
            assert abs(Dr - 0.5 * (float(Dl) + float(Dh))) < 2e-8 + float(Dh) - float(Dl)
    for fam, ref in (('c16', ref_c16), ('aligned', ref_al)):
        for lo_b, hi_b in ((1.0, 1.0025), (0.9975, 1.0)):
            w = ask(f'box {fam} 1.70 1.71 {lo_b!r} {hi_b!r} 1e-6')
            Dl, Dh = float(w[3]), float(w[4])
            samples = [ref(a, a * bt)[0] for a in (1.70, 1.705, 1.71) for bt in (lo_b, 0.5 * (lo_b + hi_b), hi_b)]
            print(f'{fam} box a in [1.70,1.71], beta in [{lo_b},{hi_b}]: D in [{Dl:.8f},{Dh:.8f}];'
                  f' samples in [{min(samples):.8f},{max(samples):.8f}]', flush=True)
            assert Dl <= min(samples) and max(samples) <= Dh
    proc.stdin.close()
    proc.wait()


if __name__ == '__main__':
    main()
