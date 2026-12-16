# fvspec handoff: plan, rotate, fit scans, choices and export (milestones 1 and 3)

Status on 2026-12-15: the **first stop point in §15 of
[redesign.md](redesign.md) is met**. A validated, named rotate run on the
MDWF a12m375 retained20 data was reopened from a fresh process, in a separate
Slurm job, with the same identities and without reading its inputs again. All
fixture tests pass.

Update on 2026-12-16: the **ROT 0 `[5,14]` fit slice is done** (see
[ROT 0 fit slice](#rot-0-fit-slice)). The "MDWF fit and review" gate passed
48/48 checks from committed code, bitwise against the archived fit.

Update on 2026-12-16 (later): the **full primary scan, choices and export are
done** (gates 3 and 4; see [Full scan, choices and export](#full-scan-choices-and-export)).
fvspec reproduces all 140 early-grid rows and all 408 primary rows, and every
row of `chosen_energies.csv`. It imports the archived selection as versioned
choices, exports an SS-native spectrum under `exports/`, and reads it back with
slat. kbfit's own loading path reads that export.

## Source revisions

| Repository | Branch | Commit | Notes |
|---|---|---|---|
| PyCALQ | `fvspec-pilot` (from `main` `2275a26`) | `d15bd5e` package, `039a663` pilot + handoff, `2d6012d` scan stage, `a180ba9` note, `24eca34` full grid/reuse/choices/export, `beba92d` gate origin record, then this note | not pushed (Ernest has no GitHub credentials) |
| sigmondsamplings | `slat-correlator-exports` (from `main` `17d919b`) | `113cb89` correlators/io/sampling, `86c148a` `slat.fitting`, `10ed885` `slat.energy` + `SigmondWriter`/`SigmondSampling` | worktree `~/code/lqcd/worktrees/sigmondsamplings-slat-exports`; not pushed, not merged |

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
fvspec choose ... --acknowledge competing-minima --qualification TEXT   # ambiguous fits
fvspec plan CHOICES --through export [--label L]
fvspec export CHOICES --label L [--profile P]    # plan + run + validate + exports/L/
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
  every compared value is equal: a per-write random `ss_artifact_id`, fixed
  in `e365499` (see "Reproducible HDF5 digests"). Choices pin each run's own
  digest, so this does not affect reloading.

## Full scan, choices and export

### What was added (`24eca34`, `beba92d`)

- **Scan grids.**
  - `[[scan.blocks]]` adds extra window grids (purpose, levels, tmin,
    tmax, models) after the main grid, without repeating a window/model.
  - `[scan.reuse]` names published scan runs plus Δχ²/ΔE thresholds.
    Planning pins each source's index, parameters and records digests, and
    requires the same rotation artifact.
  - When this run's screened central fit agrees with a complete source fit
    (same observable, window, model, bounds, normalization, covariance and
    minimizer; only seeds may differ), the HDF5 groups are copied bitwise.
    The row records `reused_from` (run, fit, group, digests) and `reuse_check`
    (this run's central fit and the deltas).
- **Presets.**
  - `[screening]` gains `apply_to`, `min_points`, `reject_below` and
    `reject_above`.
  - A new `[diagnostics]` table records the archive's flags without changing
    status: boundary flags, competing minima for named models, per-model
    replica bound thresholds, bound counts, energy-constrained, leading
    candidate, both-states-resolved, identifiable, and E1 = E + gap.
- **Choices.**
  - A fit with competing central minima or a central boundary flag is refused
    unless `acknowledge=[...]` and a qualification are given. The
    acknowledgement is stored and re-checked on load.
  - `status = "unset"` records a reviewed level that was deliberately left
    unselected.
- **Export stage** (`resolve_export.py`, `stages/export.py`). It is planned
  from a choices file, re-verifies every pin, and writes:
  - `spectrum.hdf5`: SS samplings, one `EnergyObsInfo(sector_info=SectorInfo(twoI,S,psq,irrep), energy_type="elab", rot_idx=ROT)`
    per chosen level, in the rotation's replica order;
  - `spectrum.json`: conventions, choice status, qualification, rationale,
    reuse origin, unselected levels, and a display order kept separate from
    ROT identity;
  - `scan_review.html`: every window with its status, flags and reason;
    chosen rows highlighted.

  Validation reads the HDF5 back with slat (samples bitwise, estimates and
  errors from the stored replicas, metadata, `energy_observables()`).
  `fvspec export` hard-links the published files into `exports/<label>/`
  (no clobber).
- **Tests.** fvspec job **1933348**: 32 passed. The new tests cover
  per-model screening, blocks, bitwise reuse, ambiguity acknowledgement plus
  an unset choice, and export through the CLI. slat job **1933346**:
  re-export tests 9 passed, including an energy HDF5 round trip, plus the
  132-test baseline.

### MDWF runs

From `/latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/fvspec-spectroscopy`:

```bash
J1=$(sbatch --parsable -p green scripts/full_scan.sbatch early retained20-r1 ernest-green)
sbatch --parsable -p green --dependency=afterok:$J1 scripts/full_scan.sbatch primary retained20-r1 ernest-green
```

| Step | Job | Run / file |
|---|---|---|
| early grid (140 fits, 3 seeds) | **1933349** green, 1 CPU, 8G: 4:43, MaxRSS 238 MB | `full-early` = `scan-20261216T050709Z-b2efae25-41affa` (fit-parameters `sha256:31de0686…`) |
| primary scan (408 fits) | **1933350**: 9:42 total (scan 8:58), MaxRSS 266 MB | `full-primary` = `scan-20261216T051151Z-4631f23c-6315f9` (index `sha256:a7784de9…`, fit-parameters `sha256:97c99f76…`) |
| choices | same job | `choices/full.toml` (10 chosen/provisional + ROT 5–8 unset), `choices/full-ambiguity.toml` |
| export | same job | `full-spectrum` = `export-20261216T052103Z-fded2020-eeaf62`; `exports/full-spectrum/` (spectrum `sha256:663ad8e7…`) |
| gate (rerun) | **1933366**: 12 s | `gates/primary-full-r2.json` (passed); first run `gates/primary-full.json` |
| kbfit load | job 1933350 | `gates/kbfit-load-full.json` |

Source: fvspec `24eca34` (clean) for the runs, `beba92d` (clean) for the gate
rerun; slat `10ed885` (clean). `lqcd-ernest` was unchanged and nothing was
pushed. The `retained20-r1` rotation was reused through its published
artifact ID.

### Gate results

The tolerance is relative 1e-12 per number; sampling slots and records are
compared bitwise.

- **Early grid vs `early_two_exp/scan.json`:** 140/140 rows; 122 complete
  and 18 screened, the same split as the archive.
- **Primary vs `two_exp_primary/scan.json`:** 408/408 rows; 382 complete and
  26 central-only, as archived.
  - Of the complete rows, 276 were refit and 106 reused bitwise from
    `full-early`. Those 106 are exactly the rows the archive reused from
    `early_two_exp`, and their five-seed checks match the archived
    `five_seed_check` values.
  - Compared for every row: central χ², Q and parameters; all seed χ² and
    energies; success, competing-minima and boundary flags; rank, dof,
    condition number and normalization; values and errors; E1; bound counts,
    energy-constrained, leading-candidate, both-states-resolved,
    replica-boundary and identifiable flags; all 72 slots of every parameter;
    and the per-replica Success/Params/χ² records.
  - Every value, χ², Q, condition number and slat error is identical. The
    only nonzero differences are fvspec's own jackknife-error recomputation
    vs slat's, at most 2.2e-16 relative (one ulp, per level ≤ 2.2e-16).
- **Origin difference, recorded rather than hidden:** 10 one-state rows
  (ROT 0, 1, 2, 4, 5; `[8,14]`; forward1 and symmetric1) were reused by the
  archive from its initial one-state study (`fit_scans/scan.json`), which
  fvspec does not reproduce as a run. fvspec refits them, and the results
  are bitwise identical, including the archived five-seed check. The first
  gate run (`primary-full.json`) flagged exactly these 10 as "archived reuse,
  fvspec refit". The rerun records them under `reuse_origin_differences`
  instead.
- **`chosen_energies.csv` (all 10 rows):**
  - energy, χ², dof, χ²/dof and Q are identical;
  - errors are identical except ROT 10: 0.10015633879001017 vs
    0.10015633879001015 (1.4e-16, the ulp above);
  - window and form match;
  - 7 of the 10 are reused from `full-early` (ROT 0, 1, 2, 4, 9, 10, 13) and
    3 are refit (ROT 3, 11, 12), as in the archive.
- **Choices:**
  - The archived status text became the qualification and the rationale is
    verbatim. Status is `provisional` where the archive says "tentative",
    otherwise `chosen`.
  - ROT 5–8 are `unset`, with the archived reasons.
  - The file reloads to the same rows and fit records.
- **Ambiguous choice (real data):** `rot12-forward2-6-12` has competing
  central minima (seeds 2–4). Choosing it without an acknowledgement is
  refused ("acknowledge it explicitly and give a qualification"). With
  `competing-minima` acknowledged it is written to
  `choices/full-ambiguity.toml` and reloads.
- **Failed replicas:** none in any fvspec fit and none in the archive
  (`n_failed` = 0 for every archived row). The failed-replica path is covered
  only by the injected-failure fixture test.
- **Export:**
  - 10 levels (`rot_idx` 0–4 and 9–13); all samples bitwise equal to the
    chosen fit's E slots;
  - estimates and jackknife errors reproduced from the stored replicas;
  - unselected levels [5, 6, 7, 8];
  - display order by energy: ROT 1, 0, 2, 4, 3, 9, 10, 11, 12, 13;
  - `fvspec validate full-spectrum` passed.
- **kbfit (read-only, separate process):**
  - kbfit's own path (`SigmondLoader(...).energy_observables()`, then
    `interacting_spectra`) loads a `SingleEnsembleEnergyCollection` with 10
    interacting levels, ensemble `a12m375`, `psq=0 irrep=T1up`, samples
    exact.
  - kbfit's `select_fit_data` with a `LevelSelectionResolved` selected 0
    levels, because kbfit selects by `(psq, irrep, level_index)` and the
    spectroscopy export assigns no `level_index` (§8: ROT identity is not a
    physical rank). The separate kbfit handoff artifact (§9) has to add
    explicit level assignments.
  - kbfit was not modified.

The per-run `fit-parameters` digest change did not block anything: choices
and the export pin each run's own digest, and reused fits record their
source digests.

## Reproducible HDF5 digests (`e365499`)

**Cause.** sigmondsamplings' `SigmondWriter._open_for_write` stamps a new
`uuid4` into the file attribute `ss_artifact_id` on every write (import
estimate refs hash it). Every reassignment leaves the previous ID in freed file
space, so a multi-group `fit_parameters.hdf5` holds several random IDs. These
were the only differing bytes: `cmp` of `fit1`/`fit2` early3 showed 27 bytes in
one 36-byte UUID. The same defect affected rotate: `rotated_samplings.hdf5` and
`rotated_bins.hdf5` differed between `retained20-r1` and `-repeat`; only
`pivot.hdf5`, written without the attribute, matched.

**Fix (fvspec only; sigmondsamplings unchanged).** `identity.stabilize_revision`
repacks such a file (H5Ocopy of every top-level object into a fresh file,
dropping freed space) with the revision set to a placeholder. It then writes the
repacked file's SHA-256, shaped as a UUID, over the placeholder in place. Scan
and rotate call it before validation and digesting. Different contents still
give a different revision. Rewriting the attribute in place alone was not
enough: `attrs[...] =` and `del` leave the old bytes, and earlier writes' IDs
remain.

**Evidence.** Fixture suite: job 1934151 (green), 35 passed, including
identical scans → equal `fit-parameters`/`fit-records` digests, repeat rotate →
equal `pivot`/`rotated-samplings`/`rotated-bins` digests, and a changed value →
changed digest. Real data: job 1934155 (green, 1 CPU, 4G; 17:32, MaxRSS
241 MB), two fresh full primary scans from `retained20-r1`:
`digest-a-primary` = `scan-20261216T173527Z-4631f23c-54d4fa` and
`digest-b-primary` = `scan-20261216T174412Z-4631f23c-c10966`. Both have
fit-parameters `sha256:80bd0349…f51f4d` and fit-records
`sha256:3578f7e8…6c187b`. `scan_index.json` still differs by design: it
contains `run_id` and `created`. Runs before `e365499` keep their digests. Do
not re-stabilize published artifacts in place.

## Next unfinished milestone

Not decided here. Candidates:

- the §9 kbfit handoff artifact: explicit `level_index` assignments,
  reference-mass inputs, and a consumer validation (MDWF single-hadron
  references are still open);
- Gate 5 raw-input extension;
- the interactive review app (§12) over the scan index, choices and export;
- the pivot-stability comparisons (`pivot_stability.json`, td 9/10);
- land the `FitResult.from_hdf5` count fix in sigmondsamplings;
- decide whether to merge `slat-correlator-exports` and install fvspec into
  `lqcd-ernest`.

## §15 step 2: replay and review gaps (2026-12-16)

Branch `claude/fvspec-digest-stability-737547`, after the plan update `c8612fb`.
Failing fixtures first (`f6f53df`; green job 1934224: 33 failed, 19 passed),
then one commit per behavior:

| Commit | Behavior | Fixture evidence (green) |
|---|---|---|
| `d49589b` | Verify before execution: config bytes, spec hash, `inputs.json` vs manifest (new manifests pin it as `inputs_record`), input digest/group/sample order, reuse artifacts, upstream runs. Mismatch → `verification-failed`, no compute. | 1934228, 43 passed |
| `f45fa7a` | Record what ran: full code identity and environment per attempt; fvspec/slat commit, dirty diff, Python and key packages must match the plan unless `--accept-code-change REASON`; paths/branches informational. | 1934236, 34 passed |
| `ce934c5` | Pin reuse inputs: source config, preset, per-model fingerprints and implementation frozen and rechecked; different implementation needs `[scan.reuse].accept_implementation`; strict Δχ²/ΔE bounds tested. | 1934243, 41 passed |
| `ae94bed` | Preserve both searches: reused rows keep the source search; this run's trials, rule, decision and flags sit in `reuse_check`; review uses the union (`ambiguity`). | 1934251, 17 passed |
| `91130e1` | One choice policy (`validate_choice`) for writing and resolving; files written now carry `policy = "fvspec.choice-policy/2"`; older files resolve under their original rules and report `review_required`, which blocks export. | 1934255, 28 passed |
| `27cf2a3` | Export only E (plan-time refusal; replay check; E1 not choosable). | 1934260, 20 passed |
| `b6dcc48` | Recoverable publication: rich claims, `fvspec publication RUN`, release only by the owner with `--writer-stopped EVIDENCE`; never by age. README documents recovery. | 1934261, 17 passed |
| `2649622` | Test speed-up: environment identity cached per process; `test.sbatch` runs two parallel shards. Full suite 106 s → 57 s. | 1934264 (serial, 71 passed), 1934291 (sharded, 71 passed) |

**Real-data checks.** Read-only against the pilot project (script and output in
`~/code/lqcd/worktrees/logs/digest-exp/raid_check.{py,out}`): `fit2`, `full`
(10 chosen, 4 unset) and `full-ambiguity` resolve under their original policy
with no `review_required`; none of the 106 reused rows in `full-primary` gains a
flag from its own search; `rot12-forward2-6-12` is flagged `competing-minima`
by its own central search. Historical manifests pass `verify_frozen` with
`inputs_record` reported as not recorded.

**Gate re-run** in a separate copy,
`/latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/fvspec-step2-regression`
(authored files and the published `retained20-r1` copied; spec reuse source
renamed `s2-early`; harness `scripts/step2_gates.sbatch`, failures propagate):
job 1934301 (`s2-early`, 140 fits, 4:47) and job 1934302 (`s2-primary`, 408
fits, 9:32), fvspec `2649622`, slat `10ed885`, both clean. All 408 rows equal
the pilot's `full-primary` exactly (`gates/s2-primary-vs-pilot.json`: 0
differences; the 106 reused rows add `reuse_check.central_trials/rule/decision/
flags` and `ambiguity`); `gates/primary-s2.json` passed (max relative difference
~2e-16); the archived selection imported as `choices/s2.toml` under policy 2
with nothing to review, and the ambiguous fit was refused without
acknowledgement; `s2-spectrum` exported; `gates/kbfit-load-s2.json` passed.

**Compatibility decisions (accepted by the user on 2026-12-16, "Accept all four", relayed by the planning session).**

- Published scans planned with reuse before `ce934c5` (`full-primary`,
  `digest-a-primary`) carry no reuse pins; re-executing such a plan is refused
  (re-plan instead). They are all published, so nothing current is blocked.
- Choices files without `policy` resolve under their original rules; anything
  only the new rules reject is `review_required` and blocks export until a new
  review. No pilot file is affected.
- The spec hash is compared as recorded, not recomputed: TOML drops the
  science's `None` values. The config digest pins `resolved.toml` bytes.
- Any change to the fvspec or slat tree between `plan` and `run` (including
  editing a worktree while a job runs from it) now stops the attempt; the
  pilot scripts plan and run in one job and are unaffected.

## §15 step 1: verified on the combined sigmondsamplings tree

Combined tree `6a238c2` (`fvspec-combined-exports-reload`, at
`~/code/lqcd/worktrees/sigmondsamplings-fvspec-combined`): `10ed885` exports
merged with the `FitResult.from_hdf5` records fix `dd35479`. Both trees clean;
the logs print the resolved `slat`, `sigmondsamplings` and `fvspec` paths.

| Check | Job (green) | Result |
|---|---|---|
| fvspec fixture suite, `SS_SRC` = combined, fvspec `7675b47` | 1934342 | 41 + 31 = 72 passed |
| Library: `test_fitting_driver.py`, `test_slat_reexports.py` | 1934344 | 65 passed |
| Library baseline (§15 list) | 1934344 | 132 passed |
| New fvspec test on the old `10ed885` tree | 1934343 | fails as expected: reload gives `(n_fits, n_failed) = (0, 0)` against `(12, 1)` direct |

**Failure metadata.** `test_direct_and_file_backed_failure_metadata_agree`
(`7675b47`) injects one replica failure into a fixture scan, captures the
in-memory `FitResult` at write time and reloads it with `FitResult.from_hdf5`
from the published fit-parameters and fit-records files. On the combined tree
`n_fits`, `n_failed`, the failure map (`{5}`) and per-replica success agree;
the library's own direct/file/both cases in `test_fitting_driver.py` pass too.

## §16 step 3: fvspec uses the shared atomic writer (2026-12-16)

slat `9754e49` (`slat.files.atomic_replace`, worktree
`sigmondsamplings/.claude/worktrees/slat-atomic-replace-0e9389`, clean, on combined
`6a238c2`) is `SS_SRC` for every job below. kbfit is not touched here; its side was
switched on the Mac.

- `bfbb3ca` `publish.atomic_write(path, data)` is now `atomic_replace(path, data,
  fsync=True)`: same `.<name>.<rand>.tmp` temp in the destination directory, UTF-8
  `str`, fsync before rename, no parent creation, temp removed on any
  `BaseException`. `publish_new`, `_temporary`, `claim_file`, `claim_dir`, schemas and
  retry policy are unchanged and stay in fvspec. New tests: the wrapper's temp name,
  fsync order and encoding; failure before replace (rename error, interrupt in fsync,
  unencodable `str`, missing parent) leaves the target and no temp file;
  `publish_new` failures leave no temp file.
- `1e60a46` tests only: 4 processes replacing one 256 KiB file never give a torn read
  and leave no temp; 6 processes racing `publish_new` publish exactly once; a rename
  failure while copying `validation.json` at publication leaves the claim, no
  `validation.json` and no temp, blocks retry until the claim is released, then exactly
  one attempt publishes. `FVSPEC_ATOMIC_TEST_DIR` moves the two process races onto a
  shared filesystem.

Other writers that bypass `atomic_write` were left alone: attempt artifacts
(`pivot_summary.json`, `replicas.json`, `scan_index.json`, `spectrum.json`,
`scan_review.html`) and the run's source snapshot are written once into a private,
exclusively claimed directory and digested at publication, so replacement adds
nothing; `exports/<name>/EXPORT` goes into a directory that `link_export` has just
created. Follow-ups, not done here: `identity.stabilize_revision` repacks HDF5 through a
fixed `<name>.repack` temp with no cleanup on failure (single writer, private attempt
directory; it needs a path-based temp, not `atomic_replace`); `fvspec project init`
writes `project.toml` with `write_text` after an exists check (CLI, left for a separate
change).

| Check (green, 1–2 CPUs, ≤8G) | Job | Result |
|---|---|---|
| Full fvspec suite, two shards (`scripts/test.sbatch`, partition overridden) | 1934368 | 41 + 40 = 81 passed (72 before + 9 new) |
| Process races on raid3 nfs4 (`FVSPEC_ATOMIC_TEST_DIR`) | 1934369 | 2 passed; race directories removed |
| Historical runs in `P`, `show` + `validate`, read-only | 1934374 | 11/11 runs validate; tree fingerprint unchanged |
| Two-node race on raid3 (`xnode.sbatch`) | 1934390 | PASS (below) |

Jobs ran on the working tree whose contents are `1e60a46`; logs print the resolved
`slat`, `slat.files` and `fvspec` paths. Scripts and logs are in
`/latticeQCD/raid3/jmeneghini/fvspec-step3-atomic/`.

**Historical runs.** All 11 runs in
`/latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/fvspec-spectroscopy/runs`
(1 export, 2 rotate, 8 scan) resolve by ID, report the same manifest digests (the
`manifest.toml` SHA-256 equals the `manifest_sha256` shown) and pass `fvspec validate`
(8, 17 or 9 checks by stage). A size+mtime fingerprint of the project tree (excluding
`logs/`) was identical before and after.

**Two nodes** (`qcdcomp-0-[18,19]`, `qcdrai:/lqcdraid3` nfs4). Each node replaced one
1 MiB file 3000 times through `atomic_write` (fsync each time) while a reader thread on
each node checked every read; both started at a shared wall-clock time and overlapped
12.4 s. 0 write errors, 121,755 reads, 0 torn, 0 read errors. Then both nodes raced
`publish_new` in 40 half-second slots: 40 files, each published once with the winner's
content (16 / 24 wins), no temp files left. The batch's summary step had an indexing bug
and exited 1 after the race; the fixed summary (`xnode_summary.py`) was rerun on the
job's directory and passes (`logs/fvspec-step3-xnode-1934390.summary`). Earlier
attempts 1934373 and 1934382 were cancelled: file barriers on NFS released the nodes up
to 30 s apart, so their writes did not overlap; their directories are kept. This is
evidence, not proof: one client reader per node, NFS consistency not stressed further.

## Plan step 5: stability diagnostics (2026-12-16)

**Gate passed: 3903 checks, 0 failed** (`gates/stability-s5.json`, job 1934745); the
`--perturb` negative control (ROT 0 at td 9 shifted by 1e-6 relative) fails on exactly
that check (`gates/stability-s5-negative-control.json`).

Branch `claude/fvspec-step5-stability-576c3a` (local only). Jobs ran from the detached
checkout `~/code/lqcd/worktrees/fvspec-step5-run`, clean at each job's commit;
`SS_SRC` = combined tree `6a238c2`; project `P` with fresh `s5-*` labels (new files
only). `choices/full.toml` is unchanged: `sha256:09630986…` before the first job
(`gates/s5-choices-full.sha256`) and after the last; no new choices file.

Added: `fvspec.stability` (matching, subspaces, paired differences, review flags,
bound sides), the `compare` stage (`plan configs/compare/NAME.toml --through compare`)
and `fvspec stability RUN` (text or `--json` review); pilot specs, `two-exp-unscreened`
preset, `scripts/stability.sbatch` (phases rotate-a, rotate-b, match, fits, compare,
gate), `scripts/make_stability_fit_specs.py`, `scripts/check_stability_gate.py`.
Fixture suite: green job 1934398, 41 + 45 passed (failing first: 1934380).

| Job (green, 1 CPU, 8G) | Code | Result |
|---|---|---|
| 1934410 rotate-a, 6:31, 527 MB | `c124015` | `s5-td8-tn4` `rotate-20261216T193935Z-c81969b3-b8a4e3`, `s5-td9-tn4` `…194154Z-9fe230a7-81543d`, `s5-td10-tn5` `…194413Z-a874c9cb-08e3ce`, published and validated |
| 1934411 rotate-b, 5:52, 529 MB | `c124015` | `s5-td10-tn4` `…193935Z-f1311d41-a4aed9` published; `s5-td12-tn6` `…194152Z-514698da-a0a627` and `s5-td12-tn4` `…194337Z-362a58f7-078b19` fail (attempt-001 `failed`) on the unchanged alarm: eigenvalues −0.0421638, −0.0401661 |
| 1934429 match, 0:29 | `382ace9` | `s5-matching` `compare-20261216T194601Z-0ad30440-156a7b` |
| 1934434 fits, 3:50, 242 MB | `382ace9` | `s5-fits-td8-tn4` `scan-…194738Z-b1b7e584-9df96a`, `-td9-tn4` `…194817Z-3fd74b49-c16532`, `-td10-tn5` `…194854Z-16448c9f-c696f5`, `-td10-tn4` `…194927Z-4909adcb-392c4a`, `s5-tmax-ext` `…195000Z-443de9ac-7cdfc1` |
| 1934742 compare, 0:58, 255 MB | `3c7af76` | `s5-stability` `compare-20261216T221733Z-e03fd489-375860` published, validated; gate **failed 10/3903** (kept as `gates/stability-s5-1934742.json`), exit 1 |
| 1934745 gate, 0:06 | `e335f31` | gate passed 3903/3903; negative control exits 1 |

The 10 failures in 1934742 were one gate bug, not a numerical difference: for each
chosen fit compared with itself in the endpoint table the archive's z is undefined
(paired error exactly 0); `endpoint_results.csv`, and so the oracle, store it as an empty
string and fvspec as null. `e335f31` reads an empty cell as null; nothing else changed.

**Measured agreement** (max differences per case): pivots (9,4,4), (10,5,5), (10,5,4):
ranks, matches, ambiguity, missing counterparts exact; overlaps and subspace cos² within
1e-15; refits on matched levels and paired differences within 3e-15 relative.
Start-time scan (336 rows, 57 paired start differences) and all 58 endpoint rows within
2.2e-16. ROT 4 at [6,14]: gap bound count 68/71, all 68 at the **upper** bound (new
evidence; the archive stored counts only), central gap 2.9999999999999996, not
identifiable. Alarms, cut-unchanged, ROT 5–8 unset, qualifications equal to the archived
statuses, plan quotes within half a unit of the last quoted digit: all pass.

**(8,4,4) refits of reused baseline rows (reported, not toleranced).** The archive never
refitted (8,4,4); its rows are `scan.json` rows, 7 of which were reused early fits. Fresh
five-seed refits pass the archived reuse rule (|ΔE| < 0.005, |Δχ²| < 0.01) with
|ΔE| ≤ 2.5e-8. ROT 4, 10 and 13 are bitwise equal. ROT 0, 1, 2 and 9 differ: E by
≤ 2.5e-8 (rel ≤ 2.5e-8), χ² by ≤ 1.1e-11, Q by ≤ 1.5e-12, E error by up to rel 2.6e-5
(ROT 0: 0.0057096721 vs 0.0057098216), and paired deltas against the baseline are
≤ 2.5e-8 with paired errors ≤ 1.6e-6 instead of 0. These are listed under `reported` in
the gate report.

**Plan-vs-archive discrepancies (reported, not resolved).** ROT 3 is flagged ambiguous
only at td10 (overlap 0.345); at td9 (0.961) fvspec flags the paired shift
(z = −2.28) without ambiguity, as the archive does. The archive stores squared cosines
of principal angles, not angles; fvspec does the same. There are two td12 alarm failures
(tN=6 and the tN=4 control). ROT 4's 68/71 comes from `scan.json`, not
`endpoint_results.csv`. The archive README writes ROT 12 at td9 as "1.1471(5256)"; the
stored error is 0.05256. fvspec identifies the baseline pivot as `45e7d8a2…`, not the
archive's `cc17770d…` (a different identity scheme; Gate 2 is the equivalence evidence).

**Not reproduced.** The archive's conditional symmetric2 refits in the tmax extension
(finite-T display) are not part of `s5-tmax-ext`; only forward2 rows are gated, which
is every row in `endpoint_results.csv`.

## §10 step 4: φ–ρ kbfit consumer (2026-12-16, Mac)

Branch `claude/fvspec-step4-phirho-d3f1fc` (from `2d2efd5`, local only). The
code is unchanged since `de76652`; this section was added afterwards. The
spectroscopy export, the CLI's other commands and `publish.py` are untouched.
The new command is the only change to `cli.py`.

| Commit | Behavior |
|---|---|
| `3477dc4` | `fvspec kbfit-input REQUEST --out DIR` (`fvspec/kbfit_input.py`), a kbfit input built from typed SS spectra. It needs no fvspec project and no rotation or fit. |
| `2446b0f` | Fixture tests for item 5. Each failure exits 1, leaves only `outcome.json`, and stores the outcome of each check separately. |
| `595d979` | `fvspec/scripts/phirho_kbfit_candidate.py`: `request`, and `compare` (run in a separate kbfit process) |
| `ace22e9` | The harness compares the unfiltered candidate file too. kbfit's selection had hidden an extra level. |
| `de76652` | The manifest records `code_summary` (commit, dirty state, diff digest), not the raw diff |

**What the export does.** The request pins each converted SS file by SHA-256
and names the following:

- the sampling (method, count, seed, skip);
- the interacting unit (`phi`) and the energy types (`ecm`, `elab`, `delab`;
  `ecm` is required);
- the one absolute `psq = 0` reference;
- the relative support (φ and ρ, psq 0–3) and the absolute support (φ,
  psq 0–3);
- explicit `[[levels]]` blocks `(ensemble, psq, irrep, levels)`, each with
  optional expected NI assignments and ROT ids.

The output is the following:

- one `<name>.h5` (group `data`) per ensemble, holding bitwise copies of the
  selected φ-unit levels in every requested energy type, plus the support
  spectra. Bootstrap `SamplingInfo`, moving-frame keys, stored representations
  and NI assignments are preserved, and no absolute-unit level is exported;
- `ecm-covariance.h5`, the selected `ecm` covariance in kbfit's residual
  order;
- `kbfit-input.json`, written last.

The manifest records per-array replica digests, the covariance order and, for
each ensemble, the ROT/request-order identity. The identity is kept apart from
the `(psq, irrep, level_index)` keys.

Each ensemble goes through five checks in order. Each check is stored
separately, and the later ones are `not-run` after a failure.

| Check | What it requires |
|---|---|
| `loading` | The pinned digest, a single named ensemble, and `L` |
| `level_selection` | Exactly one observable per requested key, energy type and unit; no level requested twice; NI assignments as requested; the required support; a non-empty selection |
| `normalization` | Exactly one absolute `psq = 0` hadron, the reference; `PSQ0_phi_ref = 1`; every φ-unit array × `PSQ0_phi` equal to its lattice-unit counterpart, replica by replica |
| `sample_alignment` | One sampling across ensembles, the requested one; 2001 finite values; `ecm = sqrt(elab² − P²)` and `delab = elab − Σ_NI sqrt(m² + p²)` in φ units, replica by replica; a bitwise readback of the written file |
| `covariance` | The selected `ecm` covariance is finite, symmetric and positive definite (Cholesky); its condition number is recorded |

Checks were measured on the source with tolerances rtol = atol = 1e-12. The
largest deviations were 1.1e-16 for normalization and 1.5e-15 for the
kinematics. A permutation applied to all arrays of an ensemble at once cannot
be detected: bootstrap SS files have no sample IDs.

**Tests.** `tests/test_kbfit_input.py` has 4 tests. They cover the copy,
metadata and frames; kbfit's `ensemble_inputs_from` on the output; that ROT ids
and request order are not keys; and exit statuses 0, 1 and 2.
`tests/test_kbfit_input_failures.py` has 15 tests, one per failure:

- changed source;
- missing level;
- duplicate level, requested twice or in the source;
- wrong NI;
- missing support;
- empty selection;
- wrong reference;
- wrong units;
- shuffled φ-unit replicas;
- a level misordered consistently in both units (`ecm`, and separately
  `delab`);
- mixed sampling methods;
- unrequested sampling;
- singular covariance.

The full fvspec suite gives **91 passed** in 64 s on the Mac: 72 existing tests
plus these 19. It ran with `PYTHONPATH` = sigmondsamplings `9754e49`
(slat-atomic, which contains `6a238c2`), then `fvspec/src`, then kbfit `src`,
in the lqcd-dev env (Python 3.11.15).

**φ–ρ regression.** Results are in
`~/research/spectrum_analysis/two_scalar_fields/fvspec_candidate/`, with
`REPORT.md`, `comparison.json` and `run.log`. The request uses the ten
6-27-25 bootstrap SS files that `make_kbfit_data.py` reads, and the 40
authored `elastic.toml` blocks. The candidate was read in a separate kbfit
process in four ways:

- the unfiltered file;
- `ProjectDataSource` (`select_fit_data`);
- `select_fit_data` and `ensemble_inputs_from` called directly;
- a disposable `Project.plan(..., scratch=True)` run reopened with
  `Run.open`/`RunDataSource`. This was in a scratch copy of the project's
  authored files; the user's kbfit project was not written.

All four views match the oracle bitwise in all 771 slots. That is 217 each of
`ecm`, `elab` and `delab`, plus 120 support arrays, each with 2001 values;
max |Δ| = 0. `ensemble_inputs` are equal, and the residual order equals the
oracle's. The selected `ecm` covariance equals the oracle's bitwise, from
`np.cov`, from `SamplingStats` and from fvspec's own export. All 771 replica
digests match. L=40 psq3 A1 #5 is excluded and L=41 psq3 A1 #6 is kept.

There were two negative controls. Forcing L40 #5 into the request still
exports, since the request is valid, but the comparison exits 1. A missing
psq-4 support exits 1 in `level_selection` for all ten ensembles.

kbfit was used read-only from `~/code/lqcd/kbfit`, `dev` `83e07d6`. It is dirty
with 85 entries, and its diff SHA-256 is `5dccc2d3…`. It is one commit past
the oracle's `5a8665b`.

**Not done / follow-ups.**

- A kbfit fit on the candidate. The plan asks for an input comparison only.
- The `delab` convention (continuum free energies from the `psq = 0` masses)
  is the source's. A producer using a different convention needs a request
  option.
- Steps 3 and 5 run on other branches and still need integrating.

**MDWF readiness (separate).** The MDWF scattering handoff is still
**pending**. It lacks verified same-ensemble single-hadron reference samplings
aligned with the retained20 rotation, and reviewed level assignments. The
export path and its checks are ready: an MDWF request needs these, plus a
reference mass in the requested unit. The checks would then report a missing
reference or support in `level_selection`/`normalization` rather than writing
a file. `gates/kbfit-load-full.json` remains the historical load-only result.

## Plan step 6, part 1: saved-results review app (2026-12-16)

Branch `claude/fvspec-review-app-2e7aff` (from `8ce5879`, local only, not pushed).
This pass works over **published results only**: no fits are run from the app.
`SS_SRC` = slat `9754e49` (`slat-atomic-replace-0e9389`, clean) for every job;
`lqcd-ernest` unchanged (Dash 4.4.1, Plotly 7.1.0 were already there).

| Commit | Behavior |
|---|---|
| `7341764` | Failing tests first (`tests/test_review.py`). Green job **1934842**: collection error, `No module named 'fvspec.review'`. |
| `8db4bc2` | `fvspec.review`: pure loaders (no Dash) and the one new CLI subcommand `fvspec review`. |
| `c99c36d` | `fvspec.app`: the Dash app; `app = ["dash>=2.9", "plotly>=5"]` optional extra. |
| `8a43f1b` | One rotated-file index per artifact digest (the MDWF index build is ~9.7 s, each diagonal after it <1 s; green srun 1934863), plus an HTTP wiring test. |

`cli.py` gained only `cmd_review` and its parser block.

### What was added

- **Identities.** A fit key is `(scan_run, scan_index_sha256, fit_id)`: an exact run ID
  and the published index digest. A spectrum point's key adds the rotation artifact digest,
  pivot ID and typed observable. A stale index pin or a non-exact run ID is refused.
- **`Review(project)` loaders** (`src/fvspec/review.py`):
  - `evidence(key)`: rotation run, artifact digest, pivot, file and group; observable;
    model, params, exact times; settings fingerprint, covariance policy and whitening;
    normalization; status, category and reason; central fit (χ²/dof, Q, seeds, competing
    seeds, boundary hits); replica status; parameters and derived values; diagnostics.
    Also the HDF5 parameter and record files with digests and group, and the stored fit
    record (only that group's attribute is read). Plus reuse origin and reuse check,
    ambiguity flags, and every choices file that pins this fit (with whether its index pin
    still matches).
  - `diagonal(rotation, observable)`: reads one rotated diagonal and returns the correlator
    and the forward effective energy from `sigmondsamplings.correlators.effective_energy`
    with `on_fail="nan"`. Failed times are listed. The convention is reported:
    log C(t)/C(t+1), drawn at t+½, with T. `slat.correlators` does not re-export
    `effective_energy`, so this one import uses `sigmondsamplings` directly.
  - `fit_curve(evidence, diagonal)`: the central model scaled by the recorded
    normalization, its effective energy, and the residuals (C−model)/σ_C.
  - `spectrum("export:RUN" | "choices:NAME")`, `sources()` (with ensemble and channel),
    `scan_grid(scan, level, model)`, `window_state(grid, tmin, tmax, choices=NAME)`.
    The window state snaps to the rotation's time coordinates and reports tested or
    untested; complete, central-only or failed; and chosen, provisional, unset or
    another window.
  - `stability(compare_run)`: the published comparison view, plus the raw matching,
    missing reasons and fit keys of both sides.
  - `save_choice(name, …, base=NAME)`: `make_choice`/`make_unset_choice` +
    `write_choices`, the same policy as `fvspec choose`. It writes a **new** file holding
    the base file's other choices, each re-validated under the current policy, plus this
    one. An existing name is refused and nothing is overwritten. The return value is the
    choice as `load_choices` resolves it from the written file.
  - Caching: a bounded LRU keyed only by artifact digest and selector (scan index,
    fit record, diagonal, rotated-file index, comparison, choices files). Each artifact's
    digest is verified on first read per process. No tab or selection state is held on the
    server.
- **CLI.** `fvspec review SCAN FIT_ID` prints the evidence as JSON. `fvspec review
  --spectrum SOURCE` prints a spectrum's points. `fvspec review --serve [--port N]` runs the
  app on 127.0.0.1; a non-loopback host is refused.
- **App** (`src/fvspec/app.py`). Every callback is a method of `Callbacks`, called as a
  plain function in the tests.
  - Spectrum with ensemble/channel, baseline and overlay selectors, order by energy or
    ROT, and a status filter. Each point's customdata is its immutable key, so a click
    after reordering or filtering opens the same typed key.
  - "Fit evidence": effective energy with the window, model curve and E ± error band,
    masked-sample markers, residuals, and the full evidence record. If the diagonal is
    missing, the other panels still work.
  - "Choose t_min and t_max": a two-handle `RangeSlider` with `step=None` and marks at
    the actual times, editable endpoints, and a t_min × t_max grid of complete,
    central-only, failed and untested windows (flagged cells outlined). A click on a
    tested cell sets both endpoints and opens that exact fit record. The panel shows the
    chosen, provisional or other-window state against a choices file. "Save choice" offers
    chosen, provisional or unset, acknowledgement checkboxes and a qualification, and
    always writes a new file.
  - "Vary the GEVP and compare spectra": the baseline against each candidate pivot.
    Matched levels are joined; ambiguous matches are drawn dashed red; missing
    counterparts and failed pivots are shown. The table lists overlap², ambiguity,
    window, both energies, z and flags.
  - Tab-local `dcc.Store(storage_type="memory")` holds the selection, spectrum, detail,
    grid and window. Each selection carries a tab-local token (sequence number and fit
    ID). Details and grids are tagged with it, and any consumer drops a detail whose token
    is not the tab's current one, so a late response never replaces a newer selection.

Not done (later parts of step 6): on-demand fits and pivots (**Run fit**, **Run pivot**),
the overlap-factor panel, subspace views beyond the listed cos², saved `reviews/<id>/`
views and the read-only HTML export.

### Tests

| Check (green) | Job | Result |
|---|---|---|
| `tests/test_review.py` before implementation | 1934842 | collection error (expected) |
| `tests/test_review.py` at `c99c36d` | 1934852 | 22 passed |
| `tests/test_review.py` at `8a43f1b`'s tree | 1934872 | 23 passed |
| Full suite at `c99c36d`, two shards (`scripts/test.sbatch -p green`) | 1934857 | 41 + 95 = 136 passed |
| Full suite at `8a43f1b`, two shards | 1934876 | 41 + 96 = 137 passed |

The review tests use the `test_compare` stability fixture, plus an export of `base` and a
scan whose fits are all flagged. They cover:

- loaders: every export point resolves to its evidence; the CLI `choice show` and
  `fvspec review` give the same record; stale or inexact keys are refused; only the
  needed group is read; the cache is bounded;
- snapping and saved-vs-untested, chosen-vs-provisional-vs-unset states;
- the stability view, including the failed (alarm) candidate;
- loader and app saves that `fvspec choice show` resolves to the same row, fit record
  and estimate. A flagged fit is refused without acknowledgement or with a blank
  qualification. An untested window cannot be saved, and an existing name is never
  overwritten;
- stale responses, including a re-click of the same point; two tabs with interleaved
  loads; a click after reorder or filter; grid clicks; a missing diagonal;
- refusal of a non-loopback host; the real Dash server through Flask's test client
  (layout, 12 callbacks, two callback POSTs).

Job logs: `~/code/lqcd/worktrees/logs/fvspec-review-tests-<job>.out`,
`fvspec-tests-<job>.out`. Scripts: `~/code/lqcd/worktrees/fvspec-review-app/`.

### Smoke run on the MDWF project

`P=/latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/fvspec-spectroscopy`,
script `~/code/lqcd/worktrees/fvspec-review-app/smoke.py` (`smoke.sbatch`, green, 1 CPU,
8G), reports `smoke-<job>.json` next to it.

- **Job 1934858** (`c99c36d`, with `--save`): 28/28 checks passed.
  - `choices:full`: 10 points, ROT 5–8 unselected, nothing review-required. The export
    `full-spectrum` has the same point keys; display order 1, 0, 2, 4, 3, 9–13.
  - Every chosen level resolves to its evidence. Estimate, fit record, rotation digest
    and times all agree, and `full` pins it with a matching index digest. The fit curve
    and diagonal load, and the window state equals the file's status. ROT 5 reads as
    unset.
  - `rot12-forward2-6-12`: complete, flagged `competing-minima` (seeds 2–4; seed
    energies 0.2006 and 1.2293). It is pinned by `full-ambiguity`, provisional with the
    acknowledgement. In `full`'s view its window state is "other-window (chosen)", since
    `full` chooses `[4,12]`. The ROT 12 forward2 grid has 8 complete and 2 central-only
    cells.
  - `s5-stability`: six candidates. (8,4,4) has no ambiguity. (9,4,4) is ambiguous at
    4, 9–13. (10,5,5) and (10,5,4) are ambiguous at 1–4 and 9–12 and miss ROT 13.
    (12,6,6) and (12,6,4) failed.
  - App callbacks: a click on ROT 0 opens `rot0-forward2-5-14`. Slider [4.6, 14.2]
    snaps to [5, 14] in state "chosen". The stability table has 42 rows.
  - **Save test:** wrote `choices/review-app-smoketest-20261216.toml`, a new file and
    the only write into `P`: ROT 0 `[5,14]` from `full-primary`, provisional, reviewer
    "fvspec review-app smoke test (Claude)". `fvspec choice show` resolves the same fit
    record and estimate (0.501993658431556 ± 0.005709672134569708). It is safe to delete;
    nothing references it.
- **Job 1934875** (`8a43f1b`, read-only): 27/27 checks passed. Ten levels with evidence
  and diagonals took 12.0 s (100 s before the index cache); stability 0.3 s. The
  project fingerprint (paths, sizes and mtimes outside `logs/`) was identical before and
  after.
- Masked effective-energy times are real: for example, t=0 on most levels and later
  noisy times. They are listed in each level's `eff_failed_times`.

**Live serve check** (srun 1934878, green): `python -m fvspec --project "$P" review
--serve --port <random>` answered 200 on `/` and `/_dash-layout`, registered 12
callbacks, listened only on 127.0.0.1, and was stopped.

### Opening the app

```bash
# on the login node: read-only, about 10 s of CPU per rotation index, then light
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lqcd-ernest
export PYTHONPATH=$SS_SRC:$HOME/code/lqcd/PyCALQ/.claude/worktrees/fvspec-review-app-2e7aff/fvspec/src
python -m fvspec --project "$P" review --serve --port 8050
```

The server binds to 127.0.0.1 only. From a laptop, tunnel to the login node with
`ssh -N -L 8050:127.0.0.1:8050 jmeneghini@ernest.phys.cmu.edu`, then open
http://localhost:8050. Stop the server with Ctrl-C. A loopback server on a compute node
cannot be reached without SSH to that node, which the site guidance rules out. The first diagonal of a rotation takes about 10 s (index build);
later ones are fast.

### Next

- Decide whether to keep `choices/review-app-smoketest-20261216.toml` in `P`.
- Step 6 part 2: on-demand **Run fit** / **Run pivot** through the existing plan, run and
  Slurm path, then the overlap panel and saved review views.
