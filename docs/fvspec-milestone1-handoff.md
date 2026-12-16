# fvspec milestone 1 handoff: plan and rotate

Status on 2026-12-15: the **first stop point in §15 of
[redesign.md](redesign.md) is met**. A validated, named rotate run on the
MDWF a12m375 retained20 data was reopened from a fresh process, in a separate
Slurm job, with the same identities and without reading its inputs again. All
fixture tests pass.

## Source revisions

| Repository | Branch | Commit | Notes |
|---|---|---|---|
| PyCALQ | `fvspec-pilot` (from `main` `2275a26`) | see `git log fvspec-pilot` (fvspec package `d15bd5e`, then this handoff) | not pushed |
| sigmondsamplings | `slat-correlator-exports` (from `main` `17d919b`) | `113cb89` | worktree `~/code/lqcd/worktrees/sigmondsamplings-slat-exports`; not pushed, not merged |

The shared `lqcd-ernest` environment was **not modified**. Its editable
`sigmondsamplings` still points at the main checkout (`17d919b`, which has no
`slat.correlators`). Every job here sets
`PYTHONPATH=<slat-exports worktree>:PyCALQ/fvspec/src`. Installing fvspec, or
merging the re-export branch into the env's checkout, is a separate decision.

## Implemented commands

```bash
fvspec project init DIR --name NAME
fvspec project check
fvspec inputs verify NAME [--metadata-only]
fvspec plan SPEC --through rotate [--label L] [--out plans/L.json]
fvspec run (RUN | --plan plans/L.json) [--profile NAME]
fvspec validate RUN
fvspec show RUN
fvspec runs
```

Every command also accepts `--json` and `--project DIR`. `python -m fvspec`
is equivalent. From a notebook, use `Project.discover()`, `project.plan(...)`,
`fvspec.stages.rotate.execute(run)` and `project.run(sel).open_rotated()`. See
[fvspec/README.md](../fvspec/README.md).

## Tests

| What | Where | Result |
|---|---|---|
| `slat` re-export identity (incl. HDF5 readback) | sigmondsamplings `tests/test_slat_reexports.py`, job 1933215 (green) | 5 passed |
| 132-test library baseline (§15) | same job, `tests/test_pivot.py tests/test_correlator_effective.py tests/test_correlator_average.py tests/test_fitting_from_data.py tests/test_pycalq_levels.py` | 132 passed |
| fvspec fixture tests | `fvspec/tests/`, job 1933218 (green), `sbatch -p green fvspec/scripts/test.sbatch` | 23 passed |

The fixture tests cover all the §15 "Project and run tests" and "Publication
and retry" cases:

- resolving the same spec twice;
- a relocated file keeping its identity;
- changed content, both pinned (fails) and unpinned (new identity);
- a wrong HDF5 group, either requested by the spec or absent from the file;
- reordered operators, which change the spec hash, with the run keeping the
  declared order;
- reordered replica IDs;
- a missing cell, reported as a `(time, sink, source)` list including the
  Hermitian partner;
- an ambiguous input selector and an ambiguous run selector;
- an unknown key, and a setting that is not implemented yet;
- input changes after planning, caught before compute;
- an interruption after the artifacts are written and before publication,
  then a retry that publishes as `attempt-002`;
- competing writers, both as threads and as two OS processes: exactly one
  publication, and the loser records `publication-conflict`;
- a pinned artifact digest that still loads, and a tampered artifact that is
  rejected;
- a second process that reopens the run with its inputs moved away.

Blue was saturated by another user's unlimited-walltime jobs, so the user
approved green for these small jobs (1–2 CPUs, ≤8G, ≤30 min). The pending blue
job 1933206 was cancelled.

## MDWF run

Project: `/latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/fvspec-spectroscopy`.
Its authored files mirror `fvspec/pilot/mdwf-spectroscopy/` in this repo. The
archived `A` and `D` directories were only read.

| Item | Value |
|---|---|
| Job | 1933220, green, 1 CPU, 8G, 30 min limit; COMPLETED 0:0, 7:41 elapsed, MaxRSS 555 MB (`.batch`), qcdcomp-0-21; `ernest-record` in `logs/jobs/1933220` |
| Invocation | `cd $PROJECT && sbatch -p green scripts/rotate.sbatch retained20-r1 ernest-green` |
| Run `retained20-r1` | `runs/rotate-20261216T025644Z-2862a641-1b1d3f` (attempt-001 published) |
| Repeat run `retained20-r1-repeat` | `runs/rotate-20261216T025943Z-2862a641-aac20b` |
| Spec hash | `sha256:2862a6419bc99b7539b2c60c8fcae5e2650dc12d5e009e86f3494cd6c8ee44c3` |
| Averaged-bin input | `D/avg_corrs/a12m375.hdf5[/averaged]`, sha256 `22d73eab…96c7f9` (pinned, matched), 71 sample IDs from the averaging manifest |
| Pivot ID | `45e7d8a242b15ed23365cfbba9182111ec693dec85176a402f92e34faa74406b` |
| Gate report | `gates/rotation-retained20-retained20-r1.json` |
| Second-process reopen | job 1933235 (`srun -p green … scripts/reopen.sh retained20-r1`), `gates/reopen-retained20-r1-1933235.*.json`: validate passed, identities equal, still one attempt |

The run took 37 s to plan and about 2 min to run, with 0.57 GB RSS.

### Gate 1 and 2 evidence

Each entry gives the measured value, with the tolerance in brackets.

**Gate 1: jackknife lineage**
- Jackknife recreated from bins (`SamplingInfo.jackknife_for`) vs the archived
  SS jackknife, all 72 slots: max abs 0.0 (rel 5e-12).
- Full sample vs bin mean: 0.0. Replicas vs direct delete-one: 0.0.

**Gate 2: retained20 rotation**
- Bins and replica axes: 71 bins, 72 slots (`jackknife n=71`).
- Operator order: original indices 0–11, 18–25. Times: 0–47.
- Metric modes: 16. ROT correlators: 14 (shape `[48,14,14,72]`).
- Pivot settings equal to the archived pivot. Eigenvalues: max rel 0.0
  (1e-10).
- Transformation: max rel 0.0 before alignment, 9e-17 after (1e-10).
  Phase deviation from 1 is 1e-16, so no gauge change was needed.
- Rotated samplings, all slots: max rel 5.4e-17, max abs 2.8e-14 (1e-10).
  Diagonal: 0.0.
- Rotated bins: max rel 5.1e-17 (1e-10).
- Independent `T†CT`: our transform on our data 6.4e-16 (5e-12). The archived
  transform on the archived jackknife, and our transform on the archived
  jackknife: both 6.4e-16 (5e-12).
- Metric identity: 2.6e-15 (1e-12). Diagonalization: 1.1e-15 (1e-12).
- HDF5 round trips (pivot, rotated samplings, rotated bins): exact. Rotation
  bindings are all `(45e7d8…, level)`.
- Effective energies, forward and symmetric: failure masks identical (1684
  and 7468 failed entries). Finite values: max abs 0.0 (1e-9).
- Repeat run with the same pinned inputs and environment: transformation and
  rotated data identical (0.0), same pivot ID. This is the repeat-run
  tolerance evidence for this environment.

**Known difference.** Our pivot ID (`45e7d8…`) and `pivot.hdf5` digest differ
from the archived values (`cc17770…`, `a1eafa…`). The archived pivot was built
from the jackknife file (`D/jk_corrs`). Ours was built from the bins
resampled in memory, and slat's pivot identifier digests those input refs. The
numbers are identical, and the identifier difference is expected provenance.

## Design notes for the next slice

- Publication uses an exclusive claim (`.publication.claim`), then
  `validation.json` (atomic replace), then a hard-linked, no-clobber
  `results.toml`. If an attempt dies between the claim and `results.toml`, the
  run is blocked on purpose: inspect it, then remove the claim. There is no
  auto-reclaim.
- Artifacts stay in `attempts/<id>/artifacts/`, and `results.toml` points to
  them. They are never moved after validation.
- The run's resolved config excludes the run ID, so identical resolutions
  share `config_sha256`.
- `fvspec/src/fvspec/publish.py` holds the atomic primitives that are
  candidates for the slat extraction (milestone 2). kbfit was not touched.

## Not done (out of scope here)

These were deliberately left alone:

- the `FitResult.from_hdf5` count fix;
- the strict Cholesky policy;
- extracting the atomic writer into slat;
- Dash;
- raw-input ingestion;
- the distribution rename;
- all26;
- installing fvspec into `lqcd-ernest`.

Nothing was pushed.

## Next unfinished milestone

**ROT 0 `[5,14]` fit reproduction** (Gate 3 start, §8/§14). Pin
`retained20-r1`'s `rotated-samplings` artifact (sha256
`3dc39795…c13875`) as the input. Fit the forward two-exponential
`A e^{-E(t-5)} + B e^{-(E+gap)(t-5)}` on the real ROT 0 diagonal, normalized by
the full-sample value at t=5. Use bounds `A,B∈[0,5]`, `E∈[0.005,3]` and
`gap∈[0.01,3]`, the five seeds, `scipy_ls_trf` with `stopping_maxfun=800`,
the fixed full-jackknife covariance and strict full-rank Cholesky (check
`fit.objective.whitening.source` and rank). Compare against
`A/fit_scans/early_two_exp/fit_parameters.hdf5[/early_m0_forward2_5_14]`:
`aE0=0.501993658431556`, SE `0.005709672134569708`, Q `0.6257432364451287`,
covariance rank 10, 6 dof, all 71 replica fits. Land the `FitResult.from_hdf5`
count fix in sigmondsamplings before the regular fit-record write/read.
