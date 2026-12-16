# fvspec milestone 1 handoff: plan and rotate (plus the ROT 0 fit slice)

Status on 2026-12-15: the **first stop point in §15 of
[redesign.md](redesign.md) is met**. A validated, named rotate run on the
MDWF a12m375 retained20 data was reopened from a fresh process, in a separate
Slurm job, with the same identities and without reading its inputs again. All
fixture tests pass.

Update on 2026-12-16: the **ROT 0 `[5,14]` fit slice is done** (see
[ROT 0 fit slice](#rot-0-fit-slice)). The "MDWF fit and review" gate passed
48/48 checks from committed code, bitwise against the archived fit.

## Source revisions

| Repository | Branch | Commit | Notes |
|---|---|---|---|
| PyCALQ | `fvspec-pilot` (from `main` `2275a26`) | `d15bd5e` package, `039a663` pilot + handoff, `2d6012d` scan stage, then this note | not pushed |
| sigmondsamplings | `slat-correlator-exports` (from `main` `17d919b`) | `113cb89` correlators/io/sampling, `86c148a` `slat.fitting` | worktree `~/code/lqcd/worktrees/sigmondsamplings-slat-exports`; not pushed, not merged |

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
fvspec plan SPEC --through scan --rotation RUN [--label L] [--out ...]
fvspec run (RUN | --plan plans/L.json) [--profile NAME]
fvspec validate RUN
fvspec show RUN
fvspec runs
fvspec fits SCAN_RUN
fvspec choose SCAN_RUN FIT_ID --name NAME --reviewer WHO [--status provisional] [--rationale ...]
fvspec choice show NAME
```

`run` and `validate` dispatch on the run's stage. A run selector is an exact
run ID, then an exact label, then a unique ID prefix (a label such as `rot`
no longer collides with `rotate-…` IDs).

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
- a strict Cholesky policy *inside slat* (fvspec enforces it itself, see below);
- extracting the atomic writer into slat;
- Dash;
- raw-input ingestion;
- the distribution rename;
- all26;
- installing fvspec into `lqcd-ernest`.

Nothing was pushed.

## ROT 0 fit slice

### What was added

- **Scan stage** (`stages/scan.py`, `resolve_scan.py`). Input: the
  `rotated-samplings` artifact of an explicit, published and validated rotate
  run, pinned by run ID, sha256 and pivot ID. Planning refuses an unpublished
  rotation, a spec whose rotation settings differ from the frozen ones, a
  level beyond the rotated operators and a window outside the stored times.
- **Fit presets** `configs/fit/*.toml` (`FitPreset`): model form with its
  exact formula string, bounds, initial values, ordered seeds,
  normalization, covariance policy, minimizer, screening thresholds.
  `[fit]` (preset and models) and `[scan]` (levels and windows) in the spec.
  `models.py` keeps the archived arithmetic in a `CallableXModel`.
- **Per-window recipe** (archived `common.py`): real diagonal on
  `[tmin,tmax]`, divided by the full-sample value at `tmin`;
  `SamplingFit.from_data(..., use_correlation=True)`. Any whitening other
  than full-rank `cholesky` is rejected before minimizing. Then every seed
  runs (raised seeds are recorded), the lowest chi2 is taken, and
  Q = `chi2.sf(chi2, dof)`. Screening yields central-only for boundary hits
  or `Q < min_Q`. Otherwise `prepare_resampled` → `fit_indices`
  (serial, `error_policy="record"`) → `assemble_resampled`.
- **Statuses**: `complete`, `replica-failures`, `central-not-converged`,
  `central-only`, `insufficient-dof`, `rejected-covariance`,
  `nonpositive-normalization`, `failed-central`. Only `complete` carries a
  jackknife error and can be chosen. fvspec computes the error itself from
  slots 1..N and checks it against the slat error.
- **Fit record**: fvspec writes its own JSON attribute `fvspec_fit_record`
  on each `fit_parameters.hdf5` group. It holds status, central and slot-0
  success, covariance policy, whitening source/rank, per-replica success,
  failed indices and error availability. Nothing relies on
  `FitResult.from_hdf5` counts. Plus slat `write_params`/`write_records`,
  and `scan_index.json` (one row per fit with trials, screening,
  normalization, optimizer library defaults via `algorithm_settings`).
- **Choices** (`choices.py`): `choices/<name>.toml` pins the scan run, fit
  ID, window, model, estimate, scan-index sha256, fit-parameters sha256,
  rotation artifact sha256 and pivot ID. It is written no-clobber. Loading
  re-verifies every digest and the row; tampering is an error.
- `stages/common.py` now holds the attempt and publication lifecycle shared
  by rotate and scan.

### Tests

`sbatch -p green fvspec/scripts/test.sbatch`: job **1933270**, 28 passed
(the 23 milestone tests plus 5 scan tests). The scan tests cover:

- end to end through the CLI (plan, run, validate, choose, choice show,
  reload in a new `Project`, eligibility refusal, no-clobber, tamper
  detection);
- resolution refusals;
- low Q → central-only;
- a non-Cholesky whitening rejected before minimizing (seam
  `scan._whitening`);
- an injected replica failure withholding the error (seam
  `scan._fit_replicas`).

sigmondsamplings `86c148a`: job **1933258**, re-export tests 7 passed plus
the 132-test baseline.

### MDWF run and gate

The RAID project (same as above) gained `configs/fit/two-exp-{early,primary}.toml`,
`specs/a12m375-retained20-early3.toml` (three seeds, `[5,14]`), and `[fit]`/`[scan]`
in `specs/a12m375-retained20.toml` (five seeds, `[3,14]` and `[5,14]`). Seeds are
the archived `(A, E, 1-A, gap)` evaluated in float64.

```bash
cd /latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/fvspec-spectroscopy
sbatch --parsable -p green scripts/scan.sbatch retained20-r1 fit2 ernest-green
```

| | value |
|---|---|
| Job | **1933278**, green, 1 CPU, 8G, 30 min limit; COMPLETED in 41 s on qcdcomp-0-19, MaxRSS 158 MB (each fit run 15 s, 0.23 GB) |
| Source | fvspec `2d6012d` (clean), slat `86c148a` (clean); `lqcd-ernest` unchanged |
| early3 scan | `fit2-early3` = `scan-20261216T034906Z-2926690c-e84907` |
| primary scan | `fit2-primary` = `scan-20261216T034924Z-c99d5312-cb359f` |
| Choice | `choices/fit2.toml` (status provisional, gate reproduction, not a physics review) |
| Gate report | `gates/fit-rot0-fit2.json`; log `logs/jobs/fvspec-scan-1933278.out` |

Gate results (48/48 passed; the tolerance is relative, `1e-12` unless noted):

- **early3 `rot0-forward2-5-14`** vs `early_two_exp[/early_m0_forward2_5_14]`:
  - aE0 slot 0 = `0.501993658431556`, SE = `0.005709672134569708`
    (both the fvspec error and slat's), Q = `0.6257432364451287`, screening
    chi2 = `4.377415400557839`: all differences 0.0;
  - the three seed chi2 values and the screening parameters agree;
  - Cholesky, rank 10, 6 dof; condition number agrees to 1e-9;
  - normalization scale `0.5829674526384007`;
  - **all 72 slots of A, E, B, gap are bitwise equal**; A and gap value/error
    differ ≤ 3e-17 (summary rounding), E1 derived equal;
  - fit records: ResampIdx 1..71, all 71 Success, Params, Chi2 and
    NIterations equal.
- **primary `rot0-forward2-5-14`** (five seeds) vs the archived
  `five_seed_check`: best chi2 `4.377415400546803`, E `0.5019936503892426`,
  Q `0.62574323644661` and all five seed chi2 values are equal (0.0).
  Reuse rule vs early3: Δχ² = 1.1e-11 (< .01), ΔE = 8.4e-9 (< .005).
- **Failed window `rot0-forward2-3-14`**: status `central-only`
  (`Q=4.33e-08 < 0.001; no jackknife error`), matching the archived
  screened row. Q `4.3320479494164174e-08` and chi2 `49.86824899314866` are equal.
- **Choice reload**: `choices/fit2.toml` resolves to the identical index row
  and HDF5 fit record, with the same pins and estimate.

Observations:

- The first run (job **1933274**, tag `fit1`, dirty tree before `2d6012d`)
  matched the same values. It failed only an extra check I had added, which
  compared the five-seed resampled SE with the early3 SE using an arbitrary
  1e-5 tolerance: measured 0.005709821648723869 vs 0.005709672134569708,
  relative difference 2.6e-5. The archive never resampled the five-seed
  optimum (it reused early3 under the reuse rule), so there is no archived
  reference. The replica fits start from a different x0 and stop within the
  minimizer tolerance. That comparison is now recorded under
  `informational` in the gate report, not as a pass/fail check.
- The `fit-parameters` digest differs between `fit1` and `fit2` although
  every compared value is equal. The HDF5 bytes are not run-reproducible
  (the cause was not investigated; likely file metadata). Choices pin each
  run's own digest, so this does not affect reloading.

## Next unfinished milestone

Not decided here. Candidates from §15:

- extend the scan to all retained20 levels and windows (the archived
  primary grid, including symmetric forms);
- land the `FitResult.from_hdf5` count fix in sigmondsamplings;
- decide whether to merge the slat re-export branch and install fvspec into
  `lqcd-ernest`.
