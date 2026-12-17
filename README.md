# C16: sixteen-point quantizers of the standard Gaussian, symmetric codes and certified bounds

Code and results for the paper: the sixteen-point codes
C16-2D, C16-4D, C16-8D and C16-16D (2, 1, 0.5 and 0.25 bits per dimension), their optimality
analysis (proofs, validated computation, numerics), and the distortion comparisons. Every number in the paper comes from a script in this repository and
a file in `results/`, from the Pages-Printems grids that `experiments/bounds/fetch_pp_grid.sh` downloads,
or, for published values of other work, from the cited paper.

All numbering is that of the arXiv build, arXiv:2612.26563v1; the TIT build has Appendixes A and B only and cites the
others from the extended version.

## Layout

| Path | Contents | Paper |
|---|---|---|
| `c16/` | Python reference: codebooks (C16, RSLM tables), Lloyd iterations with exhaustive assignment, sources, alignment | all |
| `experiments/certified/` | Validated computations in Arb ball arithmetic (C programs with FLINT in `c/`) for the C16-4D families and the Hessian of C16-4D, the C16-2D optimum and its symmetry class, the lower bounds and the 8D/16D Hessians; cross-checks in Python | Section VI; Appendixes B, D |
| `experiments/numerics/` | Exact quadrature of the full objective (Hessian, multistart search, finite D); `planar/` for C16-2D; `radii/` for the family at finite D; codebook figures | Sections V, VI; Appendixes C, D, F, G |
| `experiments/bounds/` | Cap-relaxation lower bound, Pages-Printems grid comparison | Sections V-C, VI-A; Appendix A |
| `experiments/population/` | Population distortion of the C16 codes, the RSLM tables, Lloyd codebooks and scalar quantizers | Section V-C; Appendixes F, G |
| `experiments/make_paper.py` | Writes the numbers and tables of the paper (`paper/generated/`) from `results/`, and checks that the stored certificates fit together | |
| `results/` | One subdirectory per category above, with its logs (see `results/README.md`) | |
| `tests/` | `pytest` checks of the codebooks and the sources | |

Not tracked: `data/` (Pages-Printems grids, fetched by `experiments/bounds/fetch_pp_grid.sh`) and `build/`.

## Requirements

- The environment `c16` of `environment.yml`: Python 3.12 with numpy, scipy, matplotlib and pytest,
  and FLINT 3.5.0 with the GCC that compiles the C programs of `experiments/certified/c/` (they need
  FLINT 3 or later).
- For the C programs, a platform where `long` has 64 bits (LP64, for example 64-bit Linux);
  `experiments/certified/c/arbcert.h` asserts this at compile time.
- For `experiments/numerics/gpu_search/lloyd_gpu.py` only, CUDA PyTorch, which the environment does
  not include.
- The Pages-Printems grids: `experiments/bounds/fetch_pp_grid.sh` downloads them into `data/` and checks
  their SHA-256 hashes. `experiments/bounds/run.py`, `experiments/numerics/planar/optimum.py` and
  `experiments/make_paper.py` read them.

## Quick check

These steps recompute no certificate. They run the tests, and the regression tests of the failure mark
of the certificate programs (a unit test of the series arithmetic and two tests of the cubature by fault
injection). They re-check the stored certificates of Theorems 15 and 16 from their data alone, in exact
rational arithmetic, and check the hashes of the stored certificate outputs. Last, they write the
numbers and tables of the paper again from `results/` and compare them with the stored copy. The
commands start at the repository root.

```bash
micromamba create -f environment.yml && micromamba activate c16
python -m pytest tests
experiments/bounds/fetch_pp_grid.sh                 # Pages-Printems grids into data/
cd experiments/certified
R=../../results/certified B=../../build/certified
make -C c ENV=$CONDA_PREFIX                         # the C programs, into build/certified/
make -C c/test ENV=$CONDA_PREFIX run                # regression tests, about half a minute on one core
$B/lipschitz_bnb --recheck $R/certified_aligned_bound.json            # Theorem 16
$B/family_global_outer --recheck --inner $R/certified_global_inner.json --outer $R/certified_global_outer.json \
    --farfield $R/certified_farfield.json                              # Theorem 15
(cd $R && sha256sum -c SHA256SUMS)
cd ../..
python experiments/make_paper.py --out build/generated     # with the checks that the certificates fit together
diff -r build/generated paper/generated
```

## Map from the paper to programs and results

Programs are under `experiments/` and results under `results/`; `results/README.md` lists the hashes
of the certificate outputs.

| Paper | Program | Result files |
|---|---|---|
| Theorem 3, $p=2,4$ | `certified/c/cap_dual_certified.c` | `certified/certified_cap_dual.json` |
| Theorem 3, $p=8,15,16$ | `certified/c/cap_dual_certified.c` | `certified/certified_cap_dual_k16.json` |
| Dual functions of Theorem 3 (floating point, Lemma 1) | `bounds/run.py` ($p=4$), `bounds/capdual_planar.py` ($p=2$), `numerics/k16_family/dual_bound.py` ($p=8,15$) | `bounds/bounds_cap_dual_lambda.txt`; `bounds/bounds_cap_dual_lambda_2d.txt`, `bounds_planar_dual.json`; `numerics/k16_family/dual_bound/dual_p8_K16_lambda.txt`, `dual_p15_K16_lambda.txt` |
| Theorems 7, 8: exact check of the orbits (the proofs need no computer) | `certified/symmetry.py` | `certified/certified_symmetry.json` |
| Theorem 10 | `certified/c/planar_optimum.c` | `certified/certified_planar_optimum.json` |
| Theorem 11 | `certified/c/certify_point.c`, `family_optimum.c` | `certified/certified_point_v1.json`, `certified_family_optimum.json` |
| Theorems 13 (T3S1) and 14 (T5, T1S2), outer covers | `certified/c/planar_cover_plan.c` (floating-point plan), `planar_cover.c` | `certified/certified_planar_cover_T3S1.json`, `certified_planar_cover_T5.json`, `certified_planar_cover_T1S2.json` |
| Theorem 13 near the minimizer: the Hessian of the family and the cover of the inner box | `certified/c/planar_inner_hessian.c`; `planar_cover_plan.c` (floating-point plan), `planar_inner_cover.c` | `certified/certified_planar_inner_hessian.json`, `certified_planar_inner_cover.json` |
| Lemma 28 | `certified/c/planar_farfield.c` | `certified/certified_planar_farfield.json` |
| Theorem 15 | `certified/c/family_global_inner.c`, `family_global_plan.c` (floating-point plan), `family_global_outer.c` | `certified/certified_global_inner.json`, `certified_global_outer.json` |
| Lemma 33 | `certified/c/run_farfield.c` | `certified/certified_farfield.json` |
| Theorem 16 | `certified/c/lipschitz_bnb.c` | `certified/certified_aligned_bound.json` |
| Theorem 18, $p=2$ | `certified/c/planar_full_hessian.c` | `certified/certified_planar_full_hessian.json` |
| Theorem 18, $p=4$ (Appendix B-N) | `certified/c/c16_4d_full_hessian.c` | `certified/certified_c16_4d_full_hessian.json` |
| Theorem 18, $p=8,16$ (Appendix B-O) | `certified/c/k16_hessian_certified.c` | `certified/certified_k16_hessian.json` |
| Appendix B-O: the floating-point eigenvalues compared with those of the enclosed Hessian | `numerics/k16_family/hessian_check.py` | `numerics/k16_family/hessian.json` |
| Theorem 23, Section V-C (Pages-Printems grid) | `bounds/run.py` | `bounds/bounds.json`, `bounds_pp_alignment.json` |
| Section V-A, Table VII, Observation 1 | `numerics/planar/` | `numerics/planar_optimum.json`, `planar_search.json`, `planar_next_hessians.json` |
| Figure 1 | `numerics/planar/figure.py`, `numerics/figure_c16_4d.py` | written to `paper/figures/` |
| Section V-C: alignment with the RSLM tables | `population/alignment.py` | `population/alignment_rslm1.json`, `alignment_rslm2.json` |
| Table II (Section V-D) | `numerics/k16_family/rates.py` | `numerics/k16_family/rates.json` |
| Section VI-F (floating-point Hessian), Observation 2, Table III, Appendix G-B | `numerics/` | `numerics/numerics_*.json` |
| Observation 3, Appendix D-E | `numerics/gpu_search/lloyd_gpu.py` | `numerics/gpu_search/p8_K16/` |
| Table V | `population/codebooks.py`; `population/codebooks_dimension_specific.py` (rows "parameters for D") | `population/codebooks.json`, `codebooks_holdout.csv`; `population/codebooks_dimension_specific.csv` |
| Table VI, Appendix C | `numerics/radii/` | `numerics/radii_finite_dim.json`, `radii_rqmc_D16.json` |
| Appendix D-A: cross-checks (not proofs) | `certified/mc_check.py`, `test_fam_c.py`, `ref_rule_check.py` | `certified/certified_mc_check.json`, `certified/logs/certified_test_fam.log`, `certified/certified_ref_rule_check.json` |

## Full reproduction

All commands run from the repository root in the `c16` environment, in the order given, after the quick
check, which builds the C programs and fetches the grids.

### Validated computation (Section VI, Appendix B)

C programs in Arb ball arithmetic, run inside `experiments/certified/`; Python scripts only for exact
checks without floating point (`symmetry.py`), for floating-point inputs and for the floating-point
cross-checks. Every output of the C programs records its threads and wall time. In the stored run, the
aligned cover took 71 minutes on 14 threads, the outer cover of Theorem 15 took 55 minutes on 24
threads, the family optimum 52 minutes on one core, and the planar covers about 30 minutes on 24 cores
in all.

```bash
cd experiments/certified
R=../../results/certified B=../../build/certified
python symmetry.py --out $R/certified_symmetry.json
make -C c ENV=$CONDA_PREFIX
$B/certify_point 1.697850 1.208010 --tol 1e-10 --n 6 --init 16 --prec 128 --out $R/certified_point_v1.json
$B/family_optimum --r 1e-6 --r-refine 5e-8 --init 16 --prec 128 --out $R/certified_family_optimum.json
$B/run_farfield 0.3415635450912317 --tol 1e-4 --init 16 --prec 128 --workers 14 --out $R/certified_farfield.json
$B/lipschitz_bnb aligned --farfield $R/certified_farfield.json --workers 14 --tol 1e-3 --min-width 1e-3 \
    --init 16 --prec 128 --out $R/certified_aligned_bound.json
$B/lipschitz_bnb --recheck $R/certified_aligned_bound.json            # exact rationals, stored data only
$B/family_global_inner --optimum $R/certified_family_optimum.json --R 4e-4 --h-tol 1e-5 --t-tol 1e-2 \
    --workers 7 --init 16 --prec 128 --out $R/certified_global_inner.json
$B/family_global_plan --farfield $R/certified_farfield.json --inner $R/certified_global_inner.json \
    --out $B/global_plan.json                                          # floating-point plan of the boxes
$B/family_global_outer --plan $B/global_plan.json --workers 24 --init 16 --prec 128 \
    --out $R/certified_global_outer.json
$B/family_global_outer --recheck --inner $R/certified_global_inner.json --outer $R/certified_global_outer.json \
    --farfield $R/certified_farfield.json
$B/planar_optimum --r 1e-6 --n 8 --tol 1e-14 --prec 128 \
    --out $R/certified_planar_optimum.json
$B/planar_full_hessian --opt $R/certified_planar_optimum.json --n 8 --tol 1e-14 --prec 128 \
    --out $R/certified_planar_full_hessian.json
$B/c16_4d_full_hessian --optimum $R/certified_family_optimum.json --prec 128 \
    --out $R/certified_c16_4d_full_hessian.json
$B/cap_dual_certified c16_4d c16_2d --root ../.. --prec 96 --out $R/certified_cap_dual.json
mkdir -p $B/planar_plans
$B/planar_farfield --dual $R/certified_cap_dual.json --out $R/certified_planar_farfield.json
for f in T5 T1S2 T3S1; do
    $B/planar_cover_plan outer $f --threads 24 --out $B/planar_plans/plan_outer_$f.txt
    $B/planar_cover $B/planar_plans/plan_outer_$f.txt --threads 24 --out $R/certified_planar_cover_$f.json
done
$B/planar_inner_hessian --optimum $R/certified_planar_optimum.json --threads 24 \
    --out $R/certified_planar_inner_hessian.json
$B/planar_cover_plan inner --threads 24 --out $B/planar_plans/plan_inner.txt
$B/planar_inner_cover $B/planar_plans/plan_inner.txt --optimum $R/certified_planar_optimum.json --threads 24 \
    --out $R/certified_planar_inner_cover.json
$B/cap_dual_certified k16_p8 k16_p15 --root ../.. --prec 96 --out $R/certified_cap_dual_k16.json
$B/k16_hessian_certified --prec 128 --out $R/certified_k16_hessian.json
cd ../..
```

### Cross-checks (Appendix D-A)

Floating-point cross-checks, not proofs: enclosures against references (`test_fam_c.py`, about 100
minutes on one core) and the size of the quadrature error of the reference derivatives
(`ref_rule_check.py`, about 40 minutes with 16 workers).

```bash
cd experiments/certified
R=../../results/certified B=../../build/certified
python mc_check.py --out $R/certified_mc_check.json
python test_fam_c.py ../numerics/radii/population.py $B/fam_enclosures > $R/logs/certified_test_fam.log
python ref_rule_check.py ../numerics/radii/population.py --workers 16 --out $R/certified_ref_rule_check.json
cd ../..
```

### Family at finite D, C16-2D and Figure 1 (Sections V-A, VI; Tables VI, VII)

```bash
python experiments/numerics/radii/finite_dim.py 8
python experiments/numerics/radii/crosscheck_rqmc_dim.py 16 64 24 8
python -m experiments.numerics.planar.optimum --workers 18
python -m experiments.numerics.planar.search --workers 20
python -m experiments.numerics.planar.next_hessians    # the three next planar end points (Observation 1)
python -m experiments.numerics.planar.figure
python -m experiments.numerics.figure_c16_4d
```

### Population distortion (Section V-C; Appendixes F, G)

`alignment.py` first; the dimension-specific codes after `finite_dim.py` and `planar.optimum`.

```bash
python experiments/population/alignment.py
python experiments/population/codebooks.py --dim 200
python experiments/population/codebooks_dimension_specific.py
```

### Numerics beyond the symmetry class (Sections VI-F, VI-G; Appendixes D, G)

After `codebooks.py`.

```bash
python -m experiments.numerics.hessian_c16
python -m experiments.numerics.hessian_multiplicities --out results/numerics/numerics_hessian_multiplicities.json
for D in 16 64 200 768; do python -m experiments.numerics.finite_d --dims $D; done
python -m experiments.numerics.search --reps 12 --rand-reps 400 --hop-k 12 --hop-m 48 --polish 80 \
    --cl-df 2e-5 --cl-fp 0.06 --fresh-chunks 32768 --workers 20
python -m experiments.numerics.followup --tag gauss --workers 24
sh experiments/numerics/run_finite_d_searches.sh
python -m experiments.numerics.polish_competitors --workers 8
python -m experiments.numerics.slim gauss D16 D64 D200 D768
```

### Eight and sixteen dimensions (Table II, Observation 3; Appendixes B-O, D-E)

`rates.py` reads the certificates; `dual_bound.py` writes the dual functions that
`cap_dual_certified k16_p8 k16_p15` reads.

```bash
python experiments/numerics/k16_family/rates.py
python experiments/numerics/k16_family/hessian_check.py              # a few minutes on 16 cores
python experiments/numerics/k16_family/dual_bound.py --p 8 --rmax 9 --out results/numerics/k16_family/dual_bound
python experiments/numerics/k16_family/dual_bound.py --p 15 --rmax 10 --out results/numerics/k16_family/dual_bound
python experiments/numerics/k16_family/dual_bound.py --p 16 --rmax 10 --out results/numerics/k16_family/dual_bound
python experiments/numerics/gpu_search/lloyd_gpu.py --p 8 --K 16 --restarts 256 --batch 32 --n-train 16777216 \
    --keep 16 --iters 1000 --out results/numerics/gpu_search/p8_K16
```

### Cap-relaxation lower bound and the Pages-Printems grids (Theorem 23, Section V-C)

```bash
python experiments/bounds/run.py
python experiments/bounds/capdual_planar.py  # dual function of the relaxation in the plane
```

### Numbers of the paper

`make_paper.py` writes the numbers and tables of the paper into `paper/generated/`, the stored copy, and
checks that the certificates fit together; `--out DIR` writes them elsewhere, as in the quick check.

```bash
python experiments/make_paper.py
```

## Notes on the computations

- **The threshold U.** U = 0.3415635450912317 is a floating-point value of the family distortion at
  the six-decimal radii, rounded up. The proofs need only that U lies above the certified upper bound
  on that distortion (in `certified_point_v1.json`); `make_paper.py` asserts this.
- **The plans of the planar covers** are floating point and large. They stay in
  `build/certified/planar_plans/`, and each certificate records the SHA-256 of its plan.
- **The dual functions** of the lower bounds: `cap_dual_certified` reads
  `results/bounds/bounds_cap_dual_lambda.txt` and `bounds_cap_dual_lambda_2d.txt` (written by
  `experiments/bounds/`) and `dual_p8_K16_lambda.txt` and `dual_p15_K16_lambda.txt` in
  `results/numerics/k16_family/dual_bound/` (written by `dual_bound.py`); the far field of C16-2D reads
  its output. At $p=16$ the bound comes from $p=15$ by projection, and `make_paper.py` reads
  `dual_p16_K16.json` to check that the projection gives the sharper bound; the other files of
  `dual_bound/` are not used. The files of `dual_bound.py` say "zero beyond the last knot", which is the
  floating-point model of `dual_bound.py`; the certificate takes lambda constant beyond the last knot.
- **The three-point theorem.** Its validated computations (the scalar inequality and the square) are
  not in this repository: see `gaussian-three-point` (`triangle3_scalar.py`, `square_dual.py`;
  python-flint). The paper cites the three-point theorem and prints no number from them.

## How to cite

Yutong Gou and Cheng Long, "Sixteen-Point Quantizers of the Standard Gaussian: Symmetric Codes and
Certified Bounds," arXiv:2612.26563, 2026. https://arxiv.org/abs/2612.26563

## Sources and licence

The code and the stored results are under the MIT licence (`LICENSE`), with one exception: the
material taken from the RSLM reference notebook of google-research (commit
40b1135c9eb083dee0edb513c2723ca65e289e8f, `rslm/rslm.ipynb`), which is under the Apache License 2.0
(`LICENSE.Apache-2.0`): the RSLM1 and RSLM2 tables in `c16/codebooks.py`, copied verbatim.

The Pages-Printems grids are not redistributed: `experiments/bounds/fetch_pp_grid.sh` fetches them from
the site of their authors. The validated computations link FLINT (LGPL), which is not part of this
repository.
