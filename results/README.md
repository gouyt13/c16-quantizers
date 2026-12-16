# Results

Every file here is produced by a script in `experiments/`, run by the commands of the top-level
`README.md`, which also maps the paper to these files. The subdirectories mirror `experiments/`, and each
holds the logs of its runs in `logs/`.

## Formats

- **CSV with a `.meta.json` sidecar** for repeated measurements: one row per observation
  (codebook, replicate, seed or timing round), floats in round-trip precision. The sidecar
  holds the environment block (UTC time, versions, arguments, git revision) and the
  protocol. Means, intervals and paired differences are computed from the rows by
  `experiments/make_paper.py`.
- **JSON** for certificates, search clusters and other structured results (codebooks,
  alignments, Hessian spectra, family optima). These files embed the environment block,
  except where noted below.

Intervals are 95 % Student-t intervals over independent replicates. Monte Carlo replicates
are independent draws from a `numpy.random.SeedSequence` tree with the stated root seed.
Rows of one replicate that belong to different codebooks quantize the same points, so
paired differences are formed per replicate.

## Status

The certificate outputs in `certified/` and their logs are from one run of all certificates in the public
repository (see "Certificates"). The other results were produced while the paper was written, in a
development repository that is not public: their environment blocks record its revisions, and in the public
repository the paths of the machine in them are replaced by relative paths or by `<local path>`. The
outputs of `experiments/bounds/` are from a run in the public repository as well, at its revision b384fbf
(2026-12-07).

## Certificates

The stored outputs in `certified/` and the first sixteen hexadecimal digits of their SHA-256 hashes
are in the table at the end of this section; `certified/SHA256SUMS` has the full hashes
(`sha256sum -c SHA256SUMS` in that folder). The top-level `README.md` gives the statement and the
program of each output.

All outputs of this table and their logs are from one run on 2026-12-07 and 08 in the public repository
`c16-quantizers`, at its revision b384fbf with a clean working tree, which every output records; two of
them, `certified_cap_dual.json` and `certified_planar_farfield.json`, were run again on 2026-12-08 at
revision 3ab968d, which has the same programs, with the dual functions described below. The
programs (Arb, C with FLINT 3.5.0) were built from that revision, and the regression tests of `c/test/`
passed before the first certificate. The commands are those of the top-level `README.md`; the run used the
cores of one socket of a 64-bit Linux machine with at most 24 processes or threads, and the logs hold the
run times. Every program ended with status 0, and the re-check of the aligned cover and the re-check of the
outer cover with the far-field certificate passed. The revisions that hold these outputs have the same
programs as b384fbf.
The revisions b384fbf and 3ab968d belong to an earlier history of this repository, which was replaced
on 2026-12-08 by a single commit; that history is not public. No file under `experiments/certified/` or
`experiments/bounds/` has changed since b384fbf, so the outputs are those that the present programs give.

The plans of the planar covers are floating point and are not stored (320 MB); each output records the
SHA-256 of its plan. They were generated in this run by `c/planar_cover_plan.c` and are identical, byte for
byte, to the plans generated on 2026-12-06.

The dual functions that the lower bounds use (`bounds/bounds_cap_dual_lambda.txt` and
`bounds_cap_dual_lambda_2d.txt`, `numerics/k16_family/dual_bound/dual_p8_K16_lambda.txt` and
`dual_p15_K16_lambda.txt`) come from floating-point optimizations, which another run does not reproduce
bit for bit. The two functions of `bounds/` are those of the run of `bounds/run.py` and
`bounds/capdual_planar.py` at b384fbf; their knot values differ by up to 0.017 (four dimensions) and 0.037
(the plane) from those of the run of 2026-11-10, which the repository held before, and the certified lower
bounds per dimension are 0.3347411199190 and 0.1062875080 where they were 0.3347411199641 and
0.1062875393. The certified lower bounds are those of the stored functions; by weak duality any such
function gives a lower bound.

| Output | SHA-256 |
|---|---|
| `certified_cap_dual.json` | `bac85fa040658287` |
| `certified_cap_dual_k16.json` | `5ccae726cfccf4b1` |
| `certified_symmetry.json` | `fa246820a82a67fb` |
| `certified_planar_optimum.json` | `ed03cfb0584d8f65` |
| `certified_point_v1.json` | `297d53585a79b5a7` |
| `certified_family_optimum.json` | `197b359ce7bf4242` |
| `certified_planar_cover_T3S1.json` | `819a20e9143b95ac` |
| `certified_planar_cover_T5.json` | `37892528830eef8e` |
| `certified_planar_cover_T1S2.json` | `a1ccdd3a43f24894` |
| `certified_planar_inner_hessian.json` | `8c26fb82d7f6c1b2` |
| `certified_planar_inner_cover.json` | `54d976373236fecc` |
| `certified_planar_farfield.json` | `49ec8dbaa1b4bfd7` |
| `certified_global_inner.json` | `a2e2cf92cc0634b5` |
| `certified_global_outer.json` | `d27f9f7521399b93` |
| `certified_farfield.json` | `c8015c978c64d0eb` |
| `certified_aligned_bound.json` | `4021d7349de463eb` |
| `certified_planar_full_hessian.json` | `a0bb927bb876f55d` |
| `certified_c16_4d_full_hessian.json` | `c2cb01bc4bfeece0` |
| `certified_k16_hessian.json` | `80064077c7107188` |
| `certified_mc_check.json` | `6a827f27ae87d9b0` |
| `certified_ref_rule_check.json` | `4bcf398e6baa7b29` |
