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
