# fvspec redesign plan

**Worker handoff · 2026-12-16 · Ernest**

**Resume at [§15](#15-implementation-handoff), step 1.** The retained20 pilot has reproduced the archived rotation, fits, choices and spectroscopy export. Keep these results as regression fixtures. The next task is to bring the digest fix and the slat exports together with corrected fit reloads, then close the replay and selection gaps before expanding the workflow.

[§10](#10-milestones-and-cutover) sets the implementation order and supersedes the unordered candidates at the end of the [milestone handoff](fvspec-milestone1-handoff.md). That file remains the run log. Its “milestones 1 and 3” refer to the original schedule. The numbered **gates** in §8 retain their original meaning. [§16](#16-kbfit-design-decisions) distinguishes the kbfit design on the Mac from the checkout on Ernest.

## 1. Recommendation and scope

Use **slat** now as the public name for the core Python library for lattice QCD correlators and spectroscopy. Build **fvspec**, the PyCALQ replacement, as a separate correlator-to-spectrum workflow package. Use a kbfit-style project directory, typed specs, immutable run records, and a **scan → review → save choices → reuse or refit** workflow.

- **slat** owns correlator matrices, averaging, GEVP rotations, resampling, effective energies, shared fitting, and scientific HDF5 I/O. Both applications use its configuration helpers. Step 3 adds shared file replacement.
- **fvspec** owns project specs, stage orchestration, fit reviews, accepted choices, comparisons, and spectrum exports. It depends on slat and has its own package and CLI.
- **kbfit** uses slat to load the published spectrum and work with its resampled energies and covariance. It owns Lüscher analysis and scattering models.

During the pilot, the `sigmondsamplings` distribution continues to ship both `slat` and `sigmondsamplings`. Expose the APIs needed by fvspec through the existing `slat` namespace as they are exercised, using the same underlying implementation. Develop fvspec in the existing PyCALQ checkout. Schedule the core distribution rename to `slat` after the MDWF pilot.

Use MDWF a12m375 **retained20** as the regression case. Its averaged bins are the starting point. Develop raw ingestion after the consumer and review workflows. Use slat and independent numerical checks for new validation. Retain the saved native Sigmond comparisons as historical evidence.

The planned browser app will be a second entry point to the same fvspec project. It links spectrum points to diagnostics, lets the analyst compare pivots and choose fit windows, and saves choices that the CLI can replay. See [Interactive analysis and fit-window review](#12-interactive-analysis-and-fit-window-review).

For the archived fit recipe and original HDF5 groups see [§14](#14-mdwf-artifact-map-and-fit-reproduction). See [§13](#13-design-patterns-from-sigmond_scripts) for earlier workflow precedents.

## 2. Evidence and current constraints

The pilot’s analysis and data roots are on Ernest.

```text
A = /latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/analysis/a12m375
D = /latticeQCD/raid3/jmeneghini/spectrum_analysis/corr_data/pi-pi-MDWF/a12m375
P = /latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/fvspec-spectroscopy
```

### What the worker can rely on

`A` and `D` are the archive. `P` holds the new project and published fvspec runs. Read the following paths relative to `P`. Labels below describe this project. Freeze full IDs, groups and digests when creating dependencies.

| Evidence | Established result | Limit |
|---|---|---|
| `gates/rotation-retained20-retained20-r1.json`, jobs 1933220 and 1933235 | Jackknife agrees exactly in all 72 slots. Rotation retains 16 metric modes and 14 ROTs. Maximum absolute sampling difference 2.8e-14, independent contraction relative difference 6.4e-16. Effective-energy failure masks agree. Reopened in another process. | Pivot IDs differ because the input references differ (archived jackknife versus in-memory resampling). Preserve that distinction. |
| `gates/fit-rot0-fit2.json`, job 1933278 | 48/48 checks. ROT 0 early three-seed fit matches all four parameters in all slots. The primary five-seed search independently reproduces the reuse decision. | Resampling the five-seed optimum afresh changes the error by 2.6e-5 relative. The archive reused the earlier refits. Keep this comparison informational. |
| `gates/primary-full-r2.json`, jobs 1933349, 1933350 and 1933366 | 140 early rows (122 complete), 408 primary (382 complete including 106 reused, 26 central-only). Stored parameter slots and replica records agree bitwise. Independent errors differ by at most 2.2e-16 relative. | Ten historical one-state reuses became identical fresh refits. Keep `reuse_origin_differences`. Replica failures were injected in tests only. |
| `choices/full.toml`, `exports/full-spectrum/`, `gates/kbfit-load-full.json` | All ten exported E arrays match. ROT 5–8 stay unset. kbfit reads ten interacting energies and selects **zero**. | Successful loading proves format compatibility. Physical assignments and aligned single-hadron data remain open. |
| `logs/jobs/fvspec-digest-repeat-1934155.out`, both `digest-{a,b}-primary` result inventories | Two 408-row scans on clean `e365499` and `10ed885` have equal SHA-256 values for fit parameters (`80bd0349…f51f4d`) and records (`3578f7e8…6c187b`). | Same job, node, rotation and `full-early` source. Scan indices include timestamps and run IDs. Cross-environment and spectrum-export byte equality remain untested. |

The [digest investigation](fvspec-milestone1-handoff.md#reproducible-hdf5-digests-e365499) traced drift to per-write random `ss_artifact_id` values, including old bytes in freed HDF5 space. Keep `identity.stabilize_revision` limited to the known scan and rotation layouts. It repacks the closed private file, hashes it with a placeholder, then stores the first 128 digest bits in UUID form before validation. Preserve the final file SHA-256 independently. Top-level aliases or object references would need additional copy handling. Do not change the general writer’s revision policy or rewrite any published file. If deterministic spectrum bytes become a requirement, first test repeated exports and a changed sample, including metadata readback. Job 1934151 reported 35 fixture passes on a dirty `6a5ec1b` checkout before the fix commit. Re-run from the actual integration revisions.

### Verified saved-report facts

The analysis README (`A/README.md`) and the saved records give the pilot inputs and expected results.

| Subject | Recorded evidence |
|---|---|
| Averaged input | `D/avg_corrs/a12m375.hdf5`, group `averaged`. There are 71 configuration bins, 26 operators, and 48 separations. Each bin averages 48 sources and three aligned rows. |
| Channel | `D/avg_corrs/operator_map.csv`: isotriplet, strangeness zero, total momentum zero, `T1up` |
| Saved conventions | Ensemble `a12m375`, spatial extent 16, temporal extent 48 |
| Resampling | `D/jk_corrs/a12m375_jk.hdf5`; full sample plus 71 delete-one replicas |
| Rotation reference | `A/gevp/config.json`: complex fixed `SinglePivot`, `(td,t0,tN)=(8,4,4)`, inverse-condition cut `1/150`, alarm `-5/150`; 16 metric modes and 14 ROT correlators |
| Primary fit | `A/fit_scans/two_exp_primary/chosen_energies.csv`: ROT 0, forward two-exponential, inclusive `[5,14]`, `aE0=0.501993658431556`, SE `0.005709672134569708`, nominal `Q=0.6257432364451287` |
| Replica fits | Primary-study README reports 71/71 successful ROT 0 refits |

The saved reports give this SHA-256 for the averaged file.

```text
22d73eab2b5c179a6725d7744cb2bf8af65c2e7a00324de1a7488e2d1796c7f9
```

The jackknife validation reports exact agreement with direct calculations and exact HDF5 readback in `D/jk_corrs/a12m375_jk.validation.json`.

The full saved average passed an independent termwise Hermitian-mean check. Historical native averaging evidence covers separations **0–20**. The remaining native runs were stopped at the user’s request. See the run’s validation summary.

```text
/latticeQCD/raid3/jmeneghini/spectrum_analysis/logs/
  mdwf-average-20261213-ss-blue-8g/validation-summary.json
```

Historical native rotation and symmetric effective-energy comparisons passed separately for retained20 and all26.

```text
A/gevp/native_verification/{README.md,comparison.json,provenance.json,accounting.tsv}
A/gevp/all_operators/README.md
A/gevp/all_operators/native_verification/comparison.json
A/gevp/all_operators/accounting.tsv
```

These reports record tolerance and failure-mask agreement. The saved review qualifies candidate energies. Physical level assignments still require an explicit decision.

### Local implementation precedents

PyCALQ `2275a26` uses general/task YAML, a stateful project handler, numbered output directories, and glob or modification-time discovery. Replace those mechanisms with named inputs, typed specs, and explicit run references. Preserve preview, averaging, rotation, spectrum fitting, and comparison as user-facing operations. [Task handling](../pycalq.py#L78) · [Artifact discovery](../general/project_directory.py#L309) · [Rotation selection](../fvspectrum/sigmond_spectrum_fits.py#L520)

The Mac kbfit development tree supplied the workflow precedent. Version-specific source locations and decisions are in §16. Cross-repository paths in this document are relative to each repository root so they can also be used from linked worktrees.

## 3. Library, workflow, and shared infrastructure

A **shared infrastructure** component belongs alongside the existing TOML and plotting helpers in slat when both applications need the same behavior, its interface is independent of physics and project layout, and it can be tested without scientific data. The numerical library in slat owns observable types, data formats, and scientific algorithms.

| Component | Proposed owner | Decision |
|---|---|---|
| Strict TOML parsing and serialization | `slat.toml_config` | Reuse existing implementation |
| File digests, portable paths, and atomic file replacement | `slat` | First candidates. Keep callers responsible for their path rules and serialized payloads. |
| Canonical serialization and hash primitives | `slat` | Share deterministic encoding where it matches. Each application owns the fields and schema version in its scientific hash. |
| Artifact reference and code provenance fields | `slat` | Consider after both consumers exercise file/group references and code version capture. |
| Atomic manifest-last publication | Each application calls slat primitives | Use the shared replacement primitive in step 3. Keep directory claims, manifest schemas, and success rules with the caller. |
| Presets and registry pointers/tags | Each application during the pilot | Revisit the generic `Ref[T]` shape and registry operations after both have concrete use and compatible semantics. |
| Spectroscopy project paths, stage graph, choices | fvspec | Application policy |
| kbfit sector paths, tasks, status, executors, data assembly | kbfit | Retain application ownership |
| Averaging, sampling, GEVP, fits, scientific interchange | slat numerical library (currently shipped by `sigmondsamplings`) | Library algorithms and formats |
| Scattering and Lüscher utilities | kbfit | Remove standalone phase-shift and scattering functionality from the new spectroscopy application. |

The `slat` namespace already supplies `StrictModel`, `TomlConfigModel`, and TOML helpers. The `sigmondsamplings` distribution ships both Python namespaces. Keep that packaging for the pilot. TOML code (`sigmondsamplings/slat/toml_config.py`) · Packaging configuration (`sigmondsamplings/pyproject.toml`)

**First extraction, step 3.** Share atomic replacement after the integrity fixes. Preserve each caller’s directory, encoding, flush and error behavior. §16 explains which operations can safely share code.

The dependency structure keeps scientific operations callable directly from notebooks and scripts. fvspec publishes an SS-native HDF5 spectrum that kbfit reads through slat. During the pilot, fvspec and kbfit get these APIs from the `sigmondsamplings` distribution.

```text
fvspec ───► slat
kbfit  ───► slat
```

**Existing slat surface.** Keep using `CorrelatorIndex`, `CorrelatorMatrix`, the averaging API and writer, `SinglePivot`, `SamplingFit`, and SS-native HDF5 energy and fit records. The MDWF scripts already use these APIs with `CallableXModel`. Keep the archived parameterization. Generalize correlator models once another caller exercises the amplitude reference convention. Add reusable covariance or window-fit result support only where the existing fit APIs cannot preserve numerical evidence. Overlap-based state matching, correlated ratio construction, and energy reconstruction are later library candidates when multiple projects need the same operation. SinglePivot usage (`sigmondsamplings/docs/single_pivot_usage.md`) · Correlator fitting (`sigmondsamplings/README.md`)

The MDWF adapter translates producer-specific labels and time indexing into typed correlators. fvspec owns the named input, operator selection, scan grid, fit decisions, export policy, and execution integration. Keep the cluster profile with the project. Shared project utilities operate on filesystem payloads independently of both workflows.

## 4. Project layout and sharing

The following tree includes planned additions. For the current implementation see [ProjectPaths](../fvspec/src/fvspec/paths.py) and the [pilot](../fvspec/pilot/mdwf-spectroscopy/). Use one spectroscopy project across ensembles and channels, with named inputs, bases, and analysis variants. A filesystem-backed `Project` handle reads the tree and resolves typed specs. `ProjectPaths` owns path construction. Organize reusable files at the project root so a single-hadron fit or rotation can serve multiple channels and variants.

```text
mdwf-spectroscopy/
├── project.toml
├── README.md
├── configs/
│   ├── ensembles/a12m375.toml
│   ├── basis/retained20.toml
│   ├── basis/all26.toml
│   └── fit/two-exp-primary.toml
├── profiles/ernest-blue.toml
├── inputs/
│   ├── a12m375-averaged.toml
│   ├── a12m375-jackknife-reference.toml
│   ├── a12m375-operators.csv
│   └── single-hadrons/                 # references when established
├── recipes/
│   └── mdwf-a12m375-raw.toml           # later, independently checked
├── specs/
│   ├── a12m375-retained20.toml
│   └── a12m375-pivot-stability.toml
├── choices/a12m375-primary-v1.toml    # explicit scientific choices from CLI or app
├── plans/                            # optional resolved batch plans
├── runs/<run-id>/
│   ├── request.toml
│   ├── resolved.toml
│   ├── inputs.json
│   ├── source/
│   ├── environment.json
│   ├── manifest.toml                  # frozen run inputs, published last at plan time
│   ├── attempts/<attempt-id>/
│   │   ├── execution.json
│   │   ├── logs/
│   │   ├── artifacts/                # stays with the winning attempt
│   │   └── outcome.json
│   ├── validation.json
│   └── results.toml                   # validated output inventory, published last
├── reviews/<review-id>/              # optional saved view and shareable HTML
├── exports/<label>/                  # currently spectroscopy, kbfit export later
├── registry.toml                     # optional named selections
└── historical/references.toml
```

Average once, then let multiple basis and pivot studies consume the same artifact. Scan multiple models against one fixed rotation. Reuse shared single-hadron artifacts across ratio fits and exports while preserving their identities and sampling alignment.

`project.toml` holds project identity and the catalog of available inputs and settings. A spec holds ensemble and channel selectors, stage settings, and named config references. Resolve each section from library defaults or an explicit named preset, then apply validated spec overrides. A selector that matches two conflicting overrides requires a decision during planning. Base paths on the project root and record physical input locations in the frozen manifest. Profiles own launcher, resources, BLAS thread limits, and staging. Put replica selection and any setting that can change an estimate or uncertainty in the scientific spec.

Version project TOML, named specs, basis maps, choice files, and selected pointers. Keep large data, plans, attempt logs, and outputs on RAID in generated directories. `historical/references.toml` records original locations, known checksums, and evidence coverage. Imported references preserve their historical metadata and mark unavailable fields explicitly.

## 5. Terminology, identity, and execution

| Term | Meaning |
|---|---|
| **Spec** | Versioned inputs, basis, transformations, models, covariance, and scan domain |
| **Input** | An external dataset or published artifact, including group, identities, conventions, and sampling order |
| **Stage** | A typed operation such as average, resample, rotate, scan, compare, or export |
| **Run** | A frozen invocation of one stage with resolved spec and pinned inputs |
| **Attempt** | One execution of that run; retries retain separate logs and outcomes |
| **Artifact** | A published output with identity, schema, provenance, and validation |
| **Review/choice** | Human assessment and explicit selection of fit records |

A command requesting several stages creates a plan of dependent runs. When an upstream stage is required, resolve its published artifact before freezing the downstream run. A worker reads the frozen run directory and the pinned inputs.

A **run ID identifies one frozen invocation**. Every retry gets its own attempt ID, logs, and scheduler record. Changed scientific inputs create a new run. Resolve names and tags to exact run or artifact IDs at plan time. Reject ambiguous matches.

Track four identities.

1. **Scientific spec hash:** schema-versioned canonical resolved scientific settings, excluding comments and machine bindings.
2. **Input identity:** content or established artifact digests plus HDF5 group, ordered basis, time coordinates, configuration/replica order, and conventions. Record the digest with the source location. When relocating a file, verify its identity at the new location.
3. **Implementation identity:** exact code, dirty-state snapshot, environment, and relevant binaries.
4. **Output identity:** artifact byte digest, with an optional versioned logical-content digest.

Start with explicit reuse of a named, validated artifact. Reusing an old fit for the same request requires matching scientific settings, input identity, and an approved implementation identity. Record explicit compatibility decisions. Defer automatic cache discovery until the pilot establishes these contracts.

Claim the run directory with exclusive creation, freeze its inputs, and publish the planning manifest last. Each attempt writes to private paths. After validation, publish the output inventory atomically and identify its producing attempt. A failed attempt stays inspectable while the last validated publication remains readable. Record scheduler completion and numerical validation separately.

## 6. Implemented TOML and CLI

Use the checked-in [retained20 primary spec](../fvspec/pilot/mdwf-spectroscopy/specs/a12m375-retained20.toml), [early grid](../fvspec/pilot/mdwf-spectroscopy/specs/a12m375-retained20-early-grid.toml) and [primary preset](../fvspec/pilot/mdwf-spectroscopy/configs/fit/two-exp-primary.toml). The [strict models](../fvspec/src/fvspec/specs.py) define accepted fields. In the primary example the model list is `forward1`, `symmetric1`, `forward2` and `symmetric2`. The endpoint block adds starts 4 and 5 with ends 12, 14 and 16 for the specified ROT subset. The preset freezes the formula, amplitude reference, normalization, bounds, optimizer, seeds, screening and diagnostic rules. The scan defines the grid, extra blocks and explicit reuse sources.

Inside a compute allocation with `lqcd-ernest` activated, use the paths set in §15 to inspect the existing project without creating runs.

```bash
export PYTHONPATH="$SS_SRC:$FV_TREE/fvspec/src"
cd "$P"
python -m fvspec project check
python -m fvspec show retained20-r1
python -m fvspec fits full-primary
python -m fvspec choice show full
python -m fvspec validate full-spectrum
```

For new work, `plan SPEC --through rotate` freezes a run. `plan SPEC --through scan --rotation RUN` consumes a published rotation. Use `run RUN --profile PROFILE`, then `validate RUN`. Inspect `fits SCAN_RUN`. Save a reviewed row with `choose SCAN_RUN FIT_ID --name NAME --reviewer WHO` and use `choice show NAME` before `export NAME --label LABEL --profile PROFILE`. Export plans, runs, validates and exposes the files. Use fresh names. See the [command inventory](fvspec-milestone1-handoff.md#implemented-commands) for flags. The interactive controls in §12 are planned features.

The primary spec names `full-early`. When repeating with a new rotation, resolve a new early-grid run on that rotation and update the new spec’s `[scan.reuse].runs` reference. A byte digest alone cannot identify the intended run. Avoid replaying the entire historical job script against existing labels (§15).

## 7. Fit scans as reviewable scientific records

Save enough information for a reviewer to reproduce each tested window and the selection.

- Exact observable, component, normalization, model formula, parameterization, bounds, seeds, optimizer configuration, and code identity.
- Exact time coordinates, data identity, full-sample value, ordered replicas, covariance matrix or lossless reconstruction inputs, whitening, rank, conditioning, and regularization policy.
- Central seed outcomes, competing minima, replica parameters and statuses, boundary hits, failure reasons, and sampling arrays.
- Raw chi-square, degrees of freedom, nominal Q definition, predictions, residuals, and paired-difference inputs.
- Origin artifact and group for every reused record.

The primary MDWF fits use the full jackknife covariance for each window, fixed across central and replica fits, with full-rank Cholesky whitening. Preserve that policy when reproducing the saved result. Shrinkage, SVD cuts, or diagonal fits are separate scientific specs. The forward two-state model has positive amplitudes and `E1 = E0 + gap`. Preserve the start-shifted amplitude convention, the five central seeds, and the saved parameter bounds from `A/fit_scans/two_exp_primary/config.json` and its scripts. Record the exact nominal Q convention.

Keep failed replicas in their original positions with their causes. Mark the ordinary jackknife error unavailable when a required replica fails. A complete result carries the full input replica order. Central-only diagnostics carry a point estimate and status.

A choice points to a specific fit record and records its rationale, qualifications, reviewer, and review evidence. Preserve unselected modes explicitly. Export display order separately from ROT identity.

The historical MDWF study reused selected earlier fits after checking central agreement within `Δχ² = 0.01` and `ΔE = 0.005`. Record those rules and the original storage locators when importing the study. Apply the project’s identity and validation checks for new reuse decisions. For comparisons across pivots, preserve the common-metric state mapping, overlap, rank changes, and ambiguous or missing matches. Pair differences by replica when the inputs share an exact sampling plan.

## 8. Concrete MDWF pilot and acceptance gates

**Gates 1–4 passed for the retained20 archive reproduction** (§2). Use the criteria below for regression checks after changes. The original review was imported. Independent stability review, all26 in fvspec, and Gate 5 remain open.

### Gate 1: establish lineage

Register the existing averaged bins and jackknife reference. Verify group names, full producer identities, ordered configuration IDs, stream boundaries, time coordinates, Hermitian assembly, and full-sample placement. Recreate the jackknife from the bins and compare every replica to the saved SS reference before using it for fit regression.

Check the exact replica ordering before claiming fit agreement. Preserve `L=16`, `T=48` and the saved stream/time conventions with their provenance. For a fresh raw conversion, confirm those conventions from producer records.

### Gate 2: reproduce retained20 rotation

Use original operator-map indices `0–11, 18–25` in that order, resolving them to the saved typed identities. Rebuild the complex fixed full-sample pivot with the saved cuts. Require 16 metric modes and 14 ROT correlators across the full sample and all 71 jackknife replicas.

Compare the transformation and all rotated samplings against the archived `sigmondsamplings` results. Where the eigenvector gauge differs, align a single constant phase per state and apply it to every time and replica. Independently check `C_rot = T† C T` and HDF5 round-tripping. Verify effective-energy failure masks exactly and finite values against a declared tolerance. Retain all26 as a separate regression case with its own saved result. Establish numeric tolerances from a repeat run with the same pinned inputs and execution environment, then record them in the fixture before testing other environments.

Use the saved SS rotation artifacts.

```text
A/gevp/{basis.csv,config.json,pivot.hdf5,rotation.npz,validation.json}
A/gevp/rotated_bins.hdf5
A/gevp/rotated_jackknife.hdf5
```

### Gate 3: reproduce primary fits and review

First reproduce ROT 0 `[5,14]` from the freshly validated rotation. Check model and covariance rank, central parameters, the full vector of 71 refits, jackknife error, chi-square, and Q against the archived fit records. Compare sampled predictions as well if equivalent minima can give different nuisance parameters. A smoke run can stop at ROT 0. This gate is complete once it regenerates the selected candidates and statuses, reloads the choices from versioned TOML, and produces the same publication from those choices.

Use the primary and historical fit records.

```text
A/fit_scans/two_exp_primary/{config.json,selection.json,scan.json}
A/fit_scans/two_exp_primary/{chosen_energies.csv,validation.json,provenance.json}
A/fit_scans/two_exp_primary/{fit_parameters.hdf5,fit_records.hdf5}
A/fit_scans/two_exp_primary/{pivot_stability.json,subspace_stability.json}
A/fit_scans/two_exp_primary/tmax_extension/endpoint_results.csv
A/fit_scans/scripts/primary_*.py
```

Resolve reused groups in `fit_scans/early_two_exp` as exact dependencies. Preserve the origin path and HDF5 group for each reused row.

Keep ROT 5–8 unselected. Preserve qualified higher candidates, pivot matching ambiguity, and missing counterparts. Give fitted ROT indices and physical level ranks their own metadata. Treat nuisance `E1` as a fit parameter until an explicit review assigns a level.

Preserve the archived input convention as stored, with block size one and new folding and VEV subtraction disabled. Run equal-amplitude symmetric models as diagnostics. Reproducing the saved primary fit establishes conditional numerical agreement, with physical assignments still subject to review.

### Gate 4: spectroscopy export

Publish an SS-native spectroscopy artifact with common replica order, ROT identities, choice status, conventions, and provenance. Round-trip it with `SigmondLoader` and reproduce estimates and errors from the stored replicas. Include an HTML or notebook-ready scan review that shows failed windows, chosen values, and qualifications.

### Gate 5: raw-input extension

Build the project adapter against `D/raw_corrs/`. Freeze a raw inventory containing replica-qualified configuration IDs, source times, rows, operator labels, file paths, sizes, timestamps, coverage, omissions, and available checksums. Record which identities come from a content digest and which come from metadata only.

Specify source-time interpretation, row alignment and phases, coefficients, divisor, Hermitian assembly, and missing-cell behavior. Start with a bounded set of configurations, source times, and rows. Compare individual mapped measurements and the termwise complex mean with an independent NumPy calculation. Expand to the full reviewed grid and reconcile coverage, operator ordering, and numerical differences with the archived averaged bins. Exercise a missing cell and misordered configuration IDs so a bad input fails with the specific term identified.

## 9. Scattering handoff and broader fixtures

Publish a separate kbfit input artifact once these requirements are satisfied.

- Verified same-ensemble single-hadron reference samplings and exact alignment.
- Units, reference-mass normalization, geometry, frame, and energy conventions.
- Explicit accepted levels, assignments, exclusions, and correlations.
- A versioned kbfit consumer validation.

The availability of aligned single-hadron reference samplings is open for this MDWF channel. Keep the validated spectroscopy product usable on its own. Use the φ–ρ project to validate the shared SS-to-kbfit format and its reference-mass convention. Keep the MDWF scattering handoff pending until its own reference data and accepted levels are established.

### Step 4 · φ–ρ regression for the separate kbfit export

**Verified reference on the Mac.** Use `$HOME/research/spectrum_analysis/two_scalar_fields/`. The relevant files are `scripts/make_kbfit_data.py`, `kbfit/project.toml`, `kbfit/data/s*.h5`, the lone sector’s `specs/bw_elastic.toml`, `configs/levels/elastic.toml` under that sector, and `kbfit/configs/quantization/swave_ecm_pencil.toml`. Frozen reference run `r0003-7191644231ee055e_bw_elastic` lives in that sector. On Ernest the historical `projects/phirho/` tree contains `levels`, `luscher` and `notes`. The Mac kbfit project was prepared later. Run this check where the prepared fixture exists or stage a checksum-verified copy of the required inputs and reference through the exchange workflow. Do not silently substitute the old Lüscher project.

**Baseline measured 2026-12-16.** The Mac development checkout resolved `bw_elastic`. Live data matched the frozen input arrays exactly, including all support rows. The frozen `data.h5` checksum matched `data.toml`. This was an input comparison, with no scattering optimization. The fvspec-produced candidate is still to be tested.

| Spatial extent | 34 | 39 | 40 | 41 | 46 | 47 | 48 | 51 | 52 | 53 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Elastic levels per representation | 14 | 20 | 20 | 22 | 23 | 23 | 23 | 24 | 24 | 24 | 217 |

1. **Build the expected set independently.** Resolve the existing spec with `Project.resolve` and use `ProjectDataSource.from_resolved`. Separately open the recorded run with `Run.open` and `RunDataSource.from_run`. Compare their `fit_data(ensemble)` and `ensemble_inputs(ensemble)`. The saved elastic selection excludes single-φ assignments and used `E_cm/m_phi + 2 sigma < 4`. Pin the authored selection. Preserve its original noninteracting assignments and provenance.
2. **Exercise the new writer.** Feed the export path the converted SS observables and explicit assignments, using the same 6-27-25 bootstrap source as the helper. Use the existing kbfit data as the oracle. Simply handing kbfit its own file tests the reader only. The pilot export currently constructs jackknife metadata and writes rest-frame `elab`. The consumer path must preserve bootstrap metadata, moving frames and stored energy representations. Keep this adapter independent of the MDWF rotation and fit recipe.
3. **Check the units and keys.** Within each ensemble validate every requested `(psq, irrep, level_index)` and require one observable per expected energy type and unit. Keep ROT identity and display order separate. `select_fit_data` retains all representations of a selected level. Mixing absolute and relative interacting energies can duplicate observations. Use φ units for interacting energies, one absolute PSQ=0 φ reference and relative φ and ρ masses. Preserve NI assignments for shifts. The reference fit uses `ecm`. Auto-ranging also needs `ecm` even for other fit coordinates.
4. **Read the candidate in a separate kbfit process.** Go through the actual source, `select_fit_data` and `ensemble_inputs_from`, then freeze and reopen a disposable candidate run. Compare by ensemble and typed key, including units and support spectra. Expect 217 each of `ecm`, `elab` and `delab`, plus 120 support arrays, 771 total, each with a full sample and 2,000 bootstrap replicas. Check every slot against the fixture, verify order evidence within each ensemble, and compare the selected `ecm` covariance using the same estimator and block ordering. Record tolerances and maximum discrepancies. Equal replica counts alone cannot establish alignment.
5. **Fail clearly** on a missing or duplicate level, a wrong reference or units, mixed sampling methods, shuffled replica order, missing required support, or an unexpectedly empty selection. Store separate outcomes for loading, level selection, normalization, sample alignment and covariance. A required failed check must propagate a failing exit status. Keep `gates/kbfit-load-full.json` as the historical MDWF load-only result.

Use these existing projects as follow-on fixtures.

| Fixture | Required behavior |
|---|---|
| H-dibaryon D200: `levels/fit_tasks.yaml`, `compare_spectrums_task.yaml`, `quick_tmin_picker.py`, `john_and_juan_final_choices.yml` | Per-ROT choices, one/two-exponential and ratio comparisons, explicit noninteracting assignments, shared single hadrons |
| Tetraquarks: `a1gm_with_tq_levels_B250/rotate.yml`, `common_analysis_code/src/tetraquarks/paths.py` | Split inputs, named ordered bases, complex improved operators, distinct phase/covariance settings, resolved logs |
| `two_scalar_fields/README.md`, `scripts/make_kbfit_data.py` | Templates across ten volumes, historical assignment mappings, sampling normalization, native SS export and reference mass |
| rho_nolan: `average_check_report.md`, `sigmond_truth/fit_compare_mpi.py` | Variant lineage, averaging discrepancies, pivot scans, fixed reference data, paired direct/ratio comparisons |

## 10. Milestones and cutover

Work in this order. Use one reviewable change per independent behavior. Preserve existing archive evidence, including failed or superseded checks. §15 gives the first patches, §16 the kbfit boundaries and §9 the consumer test.

| Step | Deliverable | Completion check |
|---|---|---|
| **1. Consolidate the pilot** | Test the digest fix, narrow slat exports and corrected fit reloads together. | Direct and file-backed failure metadata agree. Clean, identified trees pass both fixture suites. |
| **2. Protect replay and selection** | Check frozen inputs before computing, preserve ambiguity across reuse, enforce identical review rules and restrict export to E. | Negative tests fail before publication. Original choices still resolve, with any newly surfaced ambiguity reported for review. |
| **3. Share file operations** | Extract the common atomic replacement code into slat. Keep immutable publication separate. | Concurrent writes, failure cleanup, collision and interrupted-publication tests pass in both applications. Historical paths and digests still resolve. |
| **4. Exercise the φ–ρ consumer** | Produce a separate kbfit input from reviewed, typed spectra and support data. | Reproduce the accepted level set, masses, units, ordered arrays and covariance of the real fixture. Report MDWF readiness separately. |
| **5. Reproduce stability diagnostics** | Publish comparisons for pivot, subspace and time-window changes on retained20. | Reproduce the archived controls and known ambiguities below. Review from the CLI or notebook first. |
| **6. Add interactive review, then expand** | Implement the saved-results workflow in §12, then on-demand fits. Follow with Gate 5, all26 and the remaining §9 fixtures. | Two tabs can inspect different fits. Saved choices replay through the CLI. Raw validation accounts for every selected term before scaling up. |

### Step 5 acceptance cases

Use `A/fit_scans/two_exp_primary/{README.md,pivot_stability.json,subspace_stability.json}` and `tmax_extension/endpoint_results.csv`. Replicate the saved windows and models at `td=8,9,10`, `t0=td//2`, `tN=t0`, plus the fixed-`tN=4` control at 10. Keep the retained20 basis, cuts and alarm fixed. Reproduce the common-`C(4)` matches, ranks, squared overlaps and principal angles. Compare paired energy differences only after checking identical replica ordering. Store both source IDs and windows, the matching method, missing counterparts and reasons for rejected fits.

- ROT 0 supplies the stable control. Its central estimates are approximately 0.50199, 0.50203 and 0.50460.
- ROT 3 at [4,12] shifts from 0.86077(2164) to 0.81893(3009) at 9 despite squared overlap 0.961. At 10 the overlap is 0.345. Flag ambiguous identity even when fit quality is acceptable.
- Compare clusters (0,1), (2,3,4) and (9–13) as subspaces. ROT 13 loses its counterpart at 10. Record the alarm at 12 without silently changing the cut.
- Reproduce endpoint and start-time dependence, including the ROT 4 nuisance gap hitting a bound on 68/71 replicas at start 6. Keep 5–8 unset and retain provisional qualifications. A diagnostic cannot promote a choice automatically.

### Later cutover

Import known legacy YAML, supported `!include` choices and archived spectrum HDF5 with an ambiguity and assumptions report. Verify one real project before changing defaults. Keep historical releases available. Treat distribution renaming as a separate release after compatibility checks (§11). Raw producer lineage, cross-environment numerical tolerances and MDWF scattering assignments remain separate open questions.

## 11. Product name, commands, and compatibility

Use **slat** for the core library and **fvspec** for the separate workflow package and command. The assembly of project runs belongs to fvspec. A user can also call the same correlator matrix, GEVP, and fit operations directly from a notebook using slat. Keep `kbfit` and `kb` as the separately released scattering application.

| Entry point | Pilot | After the core distribution rename |
|---|---|---|
| Core distribution and imports | Install `sigmondsamplings`. Introduce the public `slat` imports exercised by fvspec, such as `from slat.correlators import SinglePivot`. | Install `slat`. Keep `import sigmondsamplings` as a compatibility path with the same class identities and implementations. |
| File and exploratory commands | `ss` | Preserve `ss` for querying, conversion, editing, and diagnostics. |
| Project workflow | Develop and test the separate `fvspec` package and CLI in the PyCALQ checkout. | `fvspec` remains the project CLI. Keep the legacy `pycalq` workflow available for historical replay and provide an explicit migration command. |
| Scattering analysis | `kb` reads the validated spectrum through the library shipped by `sigmondsamplings`. | `kb` uses the `slat` distribution through the same public APIs. |

Use the slat and fvspec names in docs now. During the pilot, verify that the `slat` import paths exercise the same GEVP and fit behavior as `sigmondsamplings` and that kbfit loads an SS-native spectrum from the φ–ρ handoff fixture. Verify package and executable name availability before publication. At the core distribution rename, give a single distribution ownership of the `slat` namespace and keep the existing CLI syntax and defaults through the compatibility period. The project and repository names can be updated independently of the distribution.

Cutover checks should cover `kbfit` installation, existing notebooks and scripts, SSH and Slurm entry points on Ernest, and opening old Sigmond and PyCALQ HDF5 data. Preserve scientific schemas, observable identities, and run provenance across the naming transition. Version any future schema change independently.

## 12. Interactive analysis and fit-window review

Start with **Dash and Plotly** as an optional fvspec frontend, launched by a command such as `fvspec explore --project .`. Dash can link a spectrum click to several figures and has a two-handle range control. The Mac kbfit dashboard gives us a local precedent for tab-local selections, bounded server caches, and calls into the same analysis API as the CLI. Build the reader and choice-writing operations in fvspec so a notebook can use them too. A shareable, read-only HTML export can bundle the saved plots and summaries for offline browsing. [Dash linked graphs](https://dash.plotly.com/interactive-graphing) · [Dash range slider](https://dash.plotly.com/dash-core-components/rangeslider) · [Plotly.js click events](https://plotly.com/javascript/plotlyjs-events/) · kbfit dashboard design (`kbfit/docs/design/dashboard-analysis-plan.md`)

```mermaid
flowchart LR
    UI["Dash review app"] --> API["fvspec project API"]
    CLI["CLI or notebook"] --> API
    API --> Results["Saved run artifacts"]
    API --> Choices["Versioned choice TOML"]
    API --> Plan["Plan and executor"]
    Plan --> Worker["Run worker calling slat"]
    Worker --> Results
```

### Pick a level and see the evidence

Use a spectrum as the main view, with an ensemble/channel selector and a baseline and comparison pivot. Put the selected point’s effective energy, fit-window scan, and overlap factors together in a detail area. Let users hide panels or show all three. Carry the **pivot artifact ID and rotated observable key** in each point’s Plotly click data, with the fit record ID where applicable. Reordering the plot or switching units leaves that identity intact. Show the ROT label and any published level assignment as separate fields.

- **Effective mass or energy.** Load only the selected diagonal from the rotated HDF5, calculate the requested effective energy through slat, and mark the active fit interval. Show the relevant time convention, masked sample failures, and saved fit information. An optional correlator view can overlay fit predictions and residuals.
- **Window dependence.** Put `t_min` on one axis and `t_max` on the other in a grid of tested windows. Show the fitted energy and uncertainty, fit quality, and replica status for the selected cell. Offer one-dimensional slices at fixed `t_max` or fixed `t_min` for the familiar stability plots. Distinguish untested, failed, central-only, and complete resampled fits.
- **Overlap factors.** Load saved overlaps or derive them from the same pivot and a compatible amplitude set. Convert model-specific amplitudes to the convention expected by slat, including any shift of the fit’s reference time. The current `SinglePivot.overlaps` API requires a complete amplitude set. Where that is unavailable, the panel can show a clearly labeled pivot-vector or `Z` diagnostic and say what is missing from the fitted overlap view. Overlap API (`sigmondsamplings/sigmondsamplings/correlators/pivot.py`) · Amplitude and normalization conventions (`sigmondsamplings/docs/single_pivot_usage.md`)

### Vary the GEVP and compare spectra

Switch instantly among computed pivots that share the same input. Show the two spectra together, with retained rank, eigencut, warnings, and state-match quality. When comparing distinct pivots, match states in a common basis with a declared metric and record the reference pivot, overlap score, and ambiguity. For mixed or near-degenerate modes, offer a subspace comparison. Keep ambiguous and missing matches visible. Show paired energy differences with jackknife errors only when the replica identities and order agree. A rotated mode with no saved fit can display its effective energy while its spectrum point is pending.

Expose `t_N`, `t_0`, `t_D`, and the eigenvalue cut as draft controls. A computed setting loads the saved rotation and its fits. For a new setting, **Run pivot** resolves a spec against the existing averaged or resampled input and submits a standard fvspec run. Fit only the requested modes and scan windows for that new rotation. Start with a focused, precomputed grid for smooth exploration. A new settings combination may take a job to finish. On Ernest, the app submits and monitors the existing Slurm execution path, and fit and scan workers do the numerical work on compute nodes. The CLI and app share the same manifests and retry rules.

### Choose `t_min` and `t_max`

Use two handles snapped to the actual time coordinates, with editable endpoint values. Highlight the same inclusive window on the correlator and effective-energy plots. A click on a tested scan cell sets both endpoints and brings up its exact fit record. An untested window can be queued with **Run fit** using the same rotation, model, covariance, and sampling policy. Moving a handle updates the view immediately. Job submission is a separate button.

Keep the candidate window in the tab while the analyst compares nearby windows, models, or pivots. **Save choice** writes the same versioned `choices/<name>.toml` used by `fvspec choice show NAME` and `fvspec export NAME --label LABEL`. Record the rotation and fit artifact IDs, observable key, model, inclusive window, reviewer and rationale. Require explicit acknowledgement and a nonblank qualification for ambiguous fits. Check that the fit record matches the selected window and scientific settings before saving. Allow an explicit unset or provisional choice so an inconclusive mode can remain visible in review. Save a new choice revision. Refuse a concurrent write to the same name.

### Use the existing project files

| Location | What the app reads or writes |
|---|---|
| `runs/<rotation-id>/attempts/<attempt-id>/artifacts/` | Published pivot, rotated correlators, ordered operator keys, and diagnostics. All fit variants can reuse this rotation. |
| `runs/<scan-id>/attempts/<attempt-id>/artifacts/` | Compact index by observable, model, and window pointing to fit-record and sampling groups in HDF5. The index carries energy, error, quality, replica status, and failure reasons for fast browsing. |
| `runs/<comparison-id>/attempts/<attempt-id>/artifacts/` | State and subspace matches, overlap scores, and paired comparison summaries. |
| `reviews/<review-id>/` | Optional saved view and shareable HTML with pinned artifact IDs. The browser sends compact plot data derived from the artifacts. |
| `choices/<name>.toml` | Explicit fit decisions that drive the CLI and subsequent spectrum publication. |

Switching tabs, changing display settings, and inspecting fit windows are view actions. The app can cache a bounded number of small summaries in memory, keyed by artifact identity and observable. Published HDF5 files and manifests supply the durable results. Save a review to reopen the same evidence and use a choice file to replay the selection.

**First interactive milestone.** Open the saved MDWF retained20 results, click ROT 0, and view its effective energy alongside the window scan. Compare the saved `t_D=8` and `t_D=9` pivots using their existing state matches. Pick `[5,14]` from the scan, save it, and verify that the CLI resolves the same fit record and estimate. Verify that a failed window remains visible and that a missing overlap input leaves the other panels usable. Follow with compute-on-demand for new windows and pivots after this saved-results workflow works.

## 13. Design patterns from sigmond_scripts

The reviewed public revisions are `895d67b` on `master` for the analysis launcher, `efd94f7` on `pip` for the importable package, and `1eb2c9f` on `new_gioperator` for the converter. Pin the revision when reading an example because package paths and operator handling vary between branches. PyCALQ imports the packaged `sigmond_scripts` data handler. fvspec takes its execution and data-model lessons from this code and uses slat for computation. [Packaged source](https://github.com/andrewhanlon/sigmond_scripts/tree/efd94f73fba43a63387db6d48fbb98844d267dc3/src/sigmond_scripts) · [PyCALQ imports](../fvspectrum/sigmond_project_handler.py#L1)

| Pattern in sigmond_scripts | How to use it in fvspec |
|---|---|
| The C103 example supplies ensemble info, pivot settings, minimizer settings, non-interacting assignments, and named tasks as separate inputs. | Keep reusable ensemble, basis, pivot, fit, and assignment presets. Select them explicitly in a spec, record which preset and override supplied each field, and freeze the resolved values. Detect conflicting selectors during planning. [C103 example](https://github.com/andrewhanlon/sigmond_scripts/blob/895d67be9f8cc3baa0764d75cca745cf7b506eaf/README.md#L41-L109) |
| The launcher composes configuration, builds concrete task XML, invokes a local or Slurm executor, and finalizes results. | Keep the useful boundary between planning, execution, and review. A frozen stage request takes the place of the generated XML. Record scheduler outcome and validate artifacts before publication. [Launcher](https://github.com/andrewhanlon/sigmond_scripts/blob/895d67be9f8cc3baa0764d75cca745cf7b506eaf/analysis/launcher.py#L51-L76) |
| The data handler inventories raw, averaged, and rotated data and distinguishes bins and samplings by file and HDF5 group. The rotation task computes a common time range for a chosen operator set. | Use slat’s metadata index for file/group inventory and basis coverage during planning. A planned worker receives exact input locations and time coordinates. If a chosen basis has holes, report the specific operator pairs and times. [Data discovery](https://github.com/andrewhanlon/sigmond_scripts/blob/895d67be9f8cc3baa0764d75cca745cf7b506eaf/analysis/data_handling/data_handler.py#L268-L325) · [Rotation task](https://github.com/andrewhanlon/sigmond_scripts/blob/895d67be9f8cc3baa0764d75cca745cf7b506eaf/analysis/tasks/rotate_correlators.py#L174-L222) |
| The average task builds an ordered result-to-input basis mapping for each raw channel and presents mismatched mappings for review. Its XML writer records each term and coefficient. The converter writes its configuration list and operator order. | Put an explicit mapping, ordered configuration IDs, source/row coverage, coefficients, and the divisor in the averaging plan and result manifest. Resolve missing or ambiguous mappings in a reviewed recipe before running a worker. Preserve the momentum orbit when shell labels alone are ambiguous. Check historical normalization before importing or comparing an average. The native superposition writer has unit default coefficients, while the converter explicitly takes a mean. [Basis mapping](https://github.com/andrewhanlon/sigmond_scripts/blob/895d67be9f8cc3baa0764d75cca745cf7b506eaf/analysis/tasks/average_corrs.py#L175-L244) · [XML writer](https://github.com/andrewhanlon/sigmond_scripts/blob/895d67be9f8cc3baa0764d75cca745cf7b506eaf/analysis/sigmond_info/sigmond_input.py#L1217-L1263) · [HDF5 converter](https://github.com/andrewhanlon/sigmond_scripts/blob/1eb2c9f51f2add2f7f3fbe62768293310e111383/data_conversion/general/to_hdf5.py#L86-L155) |

A useful extension to the CLI is a readable preview of the resolved operator order, time bounds, HDF5 groups, sampling plan, and expected products. The same preview should serve the CLI and the app. Bind dataset discovery to the selected project and immutable input references so two projects or browser tabs can inspect independently.

## 14. MDWF artifact map and fit reproduction

The Ernest Codex session `01a27c8c-9604-70d0-b9b4-fa74e7e2213a` verified these file/group pairs with shallow HDF5 metadata. The paths use `A` and `D` from section 2. `/Info` is file metadata.

| Artifact | Exact read location |
|---|---|
| Averaged bins | `D/avg_corrs/a12m375.hdf5[/averaged]` |
| Archived jackknife | `D/jk_corrs/a12m375_jk.hdf5[/averaged]` |
| Retained20 pivot | `A/gevp/pivot.hdf5[/pivot]` |
| Retained20 rotated bins | `A/gevp/rotated_bins.hdf5[/rotated]` |
| Retained20 rotated jackknife | `A/gevp/rotated_jackknife.hdf5[/samplings]` |
| Canonical ROT 0 fit samplings | `A/fit_scans/early_two_exp/fit_parameters.hdf5[/early_m0_forward2_5_14]` |
| Canonical ROT 0 optimizer records | `A/fit_scans/early_two_exp/fit_records.hdf5[/early_m0_forward2_5_14]` |

Resolve the two ROT 0 files from the `storage` and `group` fields in the primary `scan.json`. The primary study reused the earlier fit. Its `five_seed_check` records the central cross-check and the reuse criterion. The parameter group has four observables (`A`, `E`, `B`, `gap`), each with 72 slots. Read it by observable key and explicit group. Slot zero is the full sample and slots 1–71 are the replicas.

### Reproduction details for ROT 0

The archived `fit_scans/logs/source-1932872/primary_common.py` takes the real diagonal on inclusive `[5,14]` and divides all samples by the full-sample value at the first time, `0.5829674526384007`. It fits `A exp[-E(t-5)] + B exp[-(E+gap)(t-5)]` in order `(A,E,B,gap)`. Bounds are `A,B ∈ [0,5]`, `E ∈ [0.005,3]`, and `gap ∈ [0.01,3]`.

The five seed tuples in that parameter order are `(0.8,0.4,0.2,0.4)`, `(0.5,0.15,0.5,0.7)`, `(0.9,0.6,0.1,1.2)`, `(0.7,0.9,0.3,0.7)`, and `(0.9,1.2,0.1,1.0)`. The code constructs the initial `B` as `1-A`. It skips central trials that raise, ranks returned trials by raw chi-square, and records optimizer success separately. The original stored fit used three seeds. Treat reproducing that result and reproducing the five-seed reuse decision as two checks.

Use `scipy_ls_trf` with `stopping_maxfun=800` and correlated fits. The wrapper leaves convergence tolerances to library defaults. Resolve and record those defaults against the archived slat implementation `17d919b3e6b4bb1c33243cbeeeddf70f19ccd473` and the fitted environment. Pass the selected central parameters to `fit_resampled(x0=...)` with serial execution and one worker/thread. Record the screening minimum and the reported sampling-slot-zero value independently, since the resampled driver performs its own central fit. The reference has covariance rank 10, six degrees of freedom, and 71 successful replica fits.

This fixture requires full-rank Cholesky for every fit window. The current general `WhiteningTransform.from_stats` may fall back to eigendecomposition. Verify `fit.objective.whitening.source` and rank before accepting a fit under this policy. Use `fit_resampled` for measured jackknife uncertainty. The existing `fit_full_sample` also generates synthetic parameter draws, so any preview based on it must carry synthetic status and stay out of the measured-replica export. Whitening (`sigmondsamplings/sigmondsamplings/fitting/whitening.py`) · Fit objective (`sigmondsamplings/sigmondsamplings/fitting/objective.py`) · Full-sample fitting (`sigmondsamplings/sigmondsamplings/fitting/fit.py`) · Resampled fitting (`sigmondsamplings/sigmondsamplings/fitting/fit.py`)

### Reference reads and open checks

1. Read `A/README.md` and `D/jk_corrs/a12m375_jk.validation.json`, then `A/gevp/{config.json,basis.csv,conventions.json,validation.json}`.
2. Read `A/gevp/scripts/{probe.py,finalize.py}` and `A/scripts/jackknife.py` for the independent matrix contraction and delete-one checks. Reuse the calculations in a new harness with new output paths. The historical scripts write their own study artifacts.
3. Read `A/fit_scans/two_exp_primary/{config.json,selection.json,scan.json,validation.json}` and `A/fit_scans/logs/source-1932872/{primary_common.py,primary_scan.py}`. The reused ROT 0 fit has earlier source in `A/fit_scans/logs/source-1932869/{common.py,early_refit.py}`.
4. For raw ingest, use `D/avg_corrs/operator_map.csv` for the GI identities and `A/gevp/basis.csv` for retained and dropped operators. `conventions.json` covers two inspected inputs, `D/raw_corrs/152/correlators_source_time0.hdf5` and `correlators_source_time24.hdf5`. The first groups hold `Correlator`, `SinkOperator`, and `SourceOperator`, with 48 correlator entries. Confirm the full raw inventory, stream boundaries, configuration order, and time and row conventions before reducing it. The mapping CSVs and archived array sizes cover only part of that lineage.

Keep the validated averaged-bin pilot pinned to this archive. Scattering export for a12m375 still depends on aligned single-hadron references and explicitly accepted physical levels. The φ–ρ fixture is the separate consumer check. kbfit currently expects a unique absolute PSQ=0 reference mass and single-hadron masses in reference units. Its level selector operates on PSQ, irrep, and level index and preserves the support spectra. kbfit input selection and nuisance parameters (`kbfit/src/kbfit/assemble/inputs.py`)

## 15. Implementation handoff

### Step 1 · Pick the right checkouts

These paths and revisions were inspected on Ernest on 2026-12-16. Recheck them before editing. Use the commit evidence if a worktree has since been integrated or retired. Keep unrelated working changes intact.

```bash
LQCD=$HOME/code/lqcd
FV_TREE=$LQCD/PyCALQ/.claude/worktrees/fvspec-digest-stability-737547
SS_SRC=$LQCD/worktrees/sigmondsamplings-slat-exports
SS_COUNTS=$LQCD/sigmondsamplings/.claude/worktrees/fitresult-reload-counts-35b810
P=/latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/fvspec-spectroscopy
git -C "$LQCD/PyCALQ" worktree list
git -C "$LQCD/sigmondsamplings" worktree list
for tree in "$FV_TREE" "$SS_SRC" "$SS_COUNTS" "$LQCD/kbfit"; do
  git -C "$tree" status --short --branch
  git -C "$tree" log -1 --oneline
done
```

| Tree | Starting point and action |
|---|---|
| `FV_TREE` | `fvspec-pilot` at `6a5ec1b` is the earlier baseline. Use its descendant with `e365499` (stabilization) and `db55867` (updated evidence). The installable package lives under `PyCALQ/fvspec/`. Keep legacy PyCALQ available. |
| `SS_SRC` | `slat-correlator-exports` at `10ed885` provides the thin correlator, I/O, sampling, fitting and energy imports. Preserve class identity on HDF5 reload. |
| `SS_COUNTS` | `054a0f6` corrects counts in a separate worktree. Finish the failure-map fix below and test a tree containing **both** the fix and the exports. Record that combined revision. |
| `sigmondsamplings` main | `17d919b` lacks the new exports. Its local `MDWF_AVERAGING_HANDOFF.md` records completed averaging and the limited native comparison. Preserve that edit during integration. |
| `kbfit` | Use the actual Ernest revision and record it. The Mac working tree includes additional design work (§16). |

**First code change.** In `sigmondsamplings/fitting/result.py`, resolve the effective records once in `FitResult.from_hdf5`. Add cases in `tests/test_fitting_driver.py`.

- For `records_file`, direct `records=` and both together, keep explicit records authoritative. Derive `n_fits`, `n_failed` and `failures` from that same list. Warn on conflicting supplied metadata. Preserve supplied counts without records, including older kbfit runs and `keep="none"`.
- In `054a0f6` a directly supplied failure increments the count while leaving the map empty. Test `model_func(drop_failed=True)` on bootstrap data. Check the exact excluded index, including a conflict where two lists have equal failure counts at different indices. Preserve the failed-jackknife restriction.
- Initialize `log_reader = None` before the optional trace read. Exercise an unreadable SQLite trace and require successful reload of the remaining HDF5 data.

**Verify the actual trees.** Follow the current Ernest instructions and use Slurm for imports, tests, data processing and fits. Keep the existing `lqcd-ernest` environment unchanged. Set `SS_SRC` to the combined checkout once available. Use this fixture submission from the selected PyCALQ root.

```bash
cd "$FV_TREE"
export SS_SRC
export FVSPEC="$FV_TREE/fvspec"
export FVSPEC_SRC="$FVSPEC/src"
sbatch --parsable fvspec/scripts/test.sbatch
```

`test.sbatch` uses **FVSPEC**. The pilot `scripts/full_scan.sbatch` uses **FVSPEC_SRC**. Both otherwise default to the older PyCALQ location. Verify resolved module paths, both Git revisions, dirty status, profile and final pytest result in the job log. The script defaults to blue. Prior green results describe historical jobs. Check current site guidance for new submissions.

For numerical regression use a separate project copy with fresh labels and output names. The archived `full_scan.sbatch` hardcodes `full-early`, `full-primary`, `choices/full.toml`, `full-spectrum` and report paths. Its final checks use `|| echo`, so inspect the gate JSON and make failures propagate in a new harness. Avoid modifying `A`, `D`, historical `P` products or existing choice files. Use the explicit IDs from the handoff for read-only comparisons.

### Step 2 · Close the replay and review gaps

The following are code-review findings, with no observed corruption of the archived pilot. Paths below start at [fvspec/src/fvspec](../fvspec/src/fvspec/). Add failing fixtures before changing each behavior.

| Change | Implementation and regression |
|---|---|
| Verify before execution | `planning.py` already stores the SHA-256 of `resolved.toml`. In `runs.py` and `stages/common.py` verify the bytes and matching stage/spec identity before calling the stage. Check frozen input records against their manifest and reverify actual artifacts before numerical reads. Hash `inputs.json` in new manifests if needed. `validate_common` currently checks configuration after publication. Change a frozen config, group, sample order or dependency between plan and run. Assert no compute and no published result. |
| Record what ran | Capture execution-time fvspec/slat revisions, dirty diff identities, imports and relevant environment in the common attempt record for all stages. Compare against the plan and record any explicit compatibility decision. Distinguish scheduler/node changes from scientific implementation changes. Exercise a changed worker revision after planning and reject silent substitution. |
| Pin reuse inputs | `resolve_scan.py` and `stages/scan.py` currently consult the source preset again. Freeze and verify its resolved digest, implementation and relevant fit settings alongside the source artifact digests. Reject changed sources or incompatible implementations. Record explicit exceptions for supported historical inputs. A matching central χ² and E is only one condition. Preserve the pilot’s strict absolute bounds of Δχ² < 0.01 and ΔE < 0.005 for this specific reuse rule. |
| Preserve both searches | In `_reuse_row`, retain the source parameter slots, fit records, settings and origin separately from **all** current trials, thresholds, flags and reuse decision. Use the union of ambiguity flags for review. Test a three-seed source with a five-seed search that retains the best minimum yet discovers a competitor. Require acknowledgement, keep reused arrays exact and expose the new evidence in the index and review. |
| Apply one choice policy | In `choices.py` share validation between `make_choice` and `resolve_choice`. Check exact pins, typed observable, window, model, estimate, eligible status and HDF5 record. Require the exact acknowledgement set and a nonblank qualification for flagged rows. Validate unset rows against their scan and rotation. Test hand-authored TOML, stale pins and missing or extra flags. Use `rot12-forward2-6-12` as a real ambiguity example. |
| Export only energy | Reject any `estimate.parameter` other than `E` in `resolve_export.py` before freezing. Defend the invariant in `stages/export.py` on replay. The writer currently looks up the requested parameter and labels it `elab`. Test `A`, `B` and `gap` with internally consistent values and errors. None may publish. Keep nuisance `E1` out of the spectrum. |
| Keep publication recoverable | Report an abandoned `.publication.claim` with owner, attempt and publication status. Document recovery after confirming the writer has stopped. Never reclaim solely by age. Test interruption after the claim, simultaneous writers, and an already published winner. |

Keep old manifests readable. Distinguish missing historical evidence from a successful check. If the new review exposes a previously hidden ambiguity, report the affected rows, keep the original choices unchanged and request a new review. Compare the pilot numbers against §2 independently of any status changes.

**First stop point for the next worker.** Return the integrated tree identities, targeted failure tests, fixture job logs and a list of any outstanding compatibility decisions after steps 1–2. For an implementation change, rerun the affected gates with new outputs and retain the differences.

### Existing numerical workflow through the public APIs

1. **Resolve without expensive reads.** Match an fvspec project schema marker during project discovery. Parse TOML with `slat.toml_config` and validate unknown keys. Resolve file/group refs, the typed ensemble and channel, ordered operator identities, stored key form, explicit separations, sampling settings, and pivot parameters. Use `SigmondLoader(..., group=...)` and `CorrelatorIndex.coverage(...)` to explain missing cells without reading samples. Freeze the complete resolved config and input identities before execution.
2. **Load and resample.** Assemble `loader.correlators.matrix(...)` in the pinned basis order. For MDWF pass `SamplingInfo.jackknife_for(index.ensemble_info)` when assembling bins into samplings. Check that full-sample placement, bin and replica identity, ensemble geometry, and time coordinates match §14. `SamplingInfo` equality covers method and settings. Carry ordered configuration/replica IDs or a verified order manifest separately to establish alignment.
3. **Build once and apply the fixed pivot.** Map `tN`, `t0`, `tD` to `norm_time`, `metric_time`, `diagonalize_time` in `SinglePivot.from_matrix`. Pass the explicit complex numeric type, cutoff, and alarm. Use `pivot.rotate(matrix)` for the requested data and record the transformation and rank diagnostics. Use `SinglePivot.write/read` and the existing matrix HDF5 writer. Preserve `RotationBinding(pivot_id, index)` in the rotated metadata. Validate reloaded data and independent `T†CT` before publishing. Matrix assembly and coverage (`sigmondsamplings/sigmondsamplings/correlators/index.py`) · Fixed pivot construction and rotation (`sigmondsamplings/sigmondsamplings/correlators/pivot.py`) · RotationBinding (`sigmondsamplings/sigmondsamplings/observables/series.py`)
4. **Fit one mode through the same path used by scans.** Select the typed diagonal and real component, slice by exact coordinates, and use `SamplingFit.from_data` with the bound model and resolved parameter spec. Apply the frozen normalization and Cholesky policy. Run the central trials and replica fits using the shared fitting machinery. Write native fit parameter samplings and a compact scan index, then validate the stored results against the archived record before broadening the grid. Fit construction (`sigmondsamplings/sigmondsamplings/fitting/fit.py`)
5. **Publish and replay.** Write a choice referencing that exact result and have the CLI resolve and publish from it. Read the spectrum back with slat and check the samples, metadata, and display order. Step 6 will add the interactive reader for this same fit and rotation.

### Version-one records and execution behavior

| Record | Required contents |
|---|---|
| `manifest.toml` plus `resolved.toml` | Schema version, run ID, stage kind, resolved science settings and config digest, input references, and recorded code/environment identity. Each input has a role, locator and HDF5 group where applicable, content identity, and applicable order/convention evidence. A plan preview can carry expected digests with a clear verification status. |
| `attempts/<attempt-id>/execution.json` and `outcome.json` | Run digest, profile, command or batch script, resource settings, start/end, scheduler job ID if assigned, and terminal outcome or unresolved submission status. |
| `results.toml` plus `validation.json` | Producer run and attempt, artifact kind, relative path, explicit group, content digest, upstream IDs, and scoped validation results. The result inventory is the publication marker. |
| Scan index and choice | Each index row carries the rotation artifact and typed observable key, exact time coordinates, model/parameter settings fingerprint, covariance policy, central and replica status, fit diagnostics, and HDF5 file/group pointer. A choice pins a row and its output digest with reviewer and status. Browser state keeps these IDs and the current view. Fit and replica arrays stay in HDF5. |

Use deterministic encoding for the resolved spec hash, retain the order of arrays such as the basis and sample IDs, and record the digest at freeze time. Treat file paths as locators. A relocated file with matching content and scientific metadata retains its identity. A changed digest or group fails validation before use. Use explicit status plus absent optional fields for failed fits in the index. Keep masks and sampling slots in the numerical artifact.

Each attempt writes to private files. Validate closed artifacts before publishing a single atomic result inventory. Use unique temporary files on the destination filesystem and an exclusive claim for run creation and publication. A retry gets a new attempt. Once a validated result exists, a deliberate repeat can use a new run ID. This keeps existing choices pointed at the exact published data. kbfit’s atomic-write code records a real Slurm race with a shared temporary filename, so exercise a competing writer in a focused test. kbfit atomic writer (`kbfit/src/kbfit/project/run.py`) · [Python file replacement](https://docs.python.org/3/library/os.html#os.replace)

The Slurm wrapper should submit the same frozen run and attempt that the local worker accepts. Capture the job ID and submitted script. If submission returns without a confirmed job ID after a connection failure, reconcile that attempt before retrying. A submitted job can wait in the queue, and a vanished job or successful exit still needs a validated output inventory. On Ernest, use `lqcd-ernest` on compute nodes, record the site job evidence, and write new outputs in a dedicated fvspec project area on RAID. The saved reference directories supply inputs throughout. [Slurm submission and job ID semantics](https://slurm.schedmd.com/sbatch.html)

The app uses tab-local selectors and immutable result IDs. Load only the needed operator, time, or fit group from HDF5, and cache bounded summaries by artifact digest and selector. A late response applies to its original selection. Display the current selection’s result. Explicit run or save actions go through the same fvspec functions as the CLI. [Dash state and callback guidance](https://dash.plotly.com/sharing-data-between-callbacks) · [h5py dataset access](https://docs.h5py.org/en/stable/high/dataset.html)

### Acceptance tests and stop points

| Test layer | First cases |
|---|---|
| Project and run tests on a generated fixture | Resolve the same spec twice, then exercise different file content, a wrong HDF5 group, reordered operators or replica IDs, a missing time/cell, and an ambiguous project selector. Check fail-before-compute behavior and diagnostic detail. |
| Publication and retry | Interrupt after artifact write and before result publication, then retry into a new attempt. Exercise two writers and verify that readers see one complete validated output. Confirm that an existing choice continues to load its pinned artifact. |
| MDWF rotation | Verify bins and replica axes, exact operator order and time coverage, 16 metric modes, 14 retained ROT correlators, and equality of the saved HDF5 round-trip. Check independent contraction with the same fixed transform and compare data and masks against the archived slat results after any documented phase alignment. Save tolerances and measured differences. |
| MDWF fit and review | Verify strict Cholesky and the ROT 0 fit recipe, compare all 71 replicas and the archive’s reported central value and uncertainty, and check a failed-window status. Reload the saved choice from TOML and resolve the same fit record. Compare the archived five-seed check separately. |
| Interactive review | Click a point after reordering or filtering the spectrum and verify the same typed key opens. Compare saved pivots with ambiguous matches, move both window endpoints, and verify saved-vs-untested and provisional-vs-chosen states. Use two tabs and interrupt or switch a pending view before a callback returns. The CLI and app resolve the same record. |
| Consumer fixture | Use the existing φ–ρ data to exercise kbfit’s source, level selector, and reference mass handling. Verify level identities, units, and ordered samplings at the handoff before executing a scattering fit. |

For the library baseline, the local `lqcd-dev` environment passed **132 tests** on `17d919b` using the existing test files below. Run these when touching the library APIs used by fvspec. For step 1 add the two focused test files below. From the combined SigmondSamplings root inside a compute allocation, ensure the active checkout comes first on the import path.

```bash
export PYTHONPATH="$PWD"
python -m pytest -q tests/test_fitting_driver.py tests/test_slat_reexports.py
python -m pytest -q tests/test_pivot.py tests/test_correlator_effective.py \
  tests/test_correlator_average.py tests/test_fitting_from_data.py \
  tests/test_pycalq_levels.py
```

At each handoff, leave the implemented commands, exact invocation and source revisions, fixture and run locations, pass/fail evidence, and the next unfinished milestone. The original first stop point, second-process reopen of the named rotation, passed in job 1933235.

## 16. kbfit design decisions

**Use the Mac checkout as the design reference and test against the deployed Ernest consumer.** The Mac `dev` tree was at `5a8665b` with uncommitted run creation, registry, analysis and dashboard changes. Ernest `dev` was clean at `9e4114b`, four commits behind, without those working changes. The missing commits include covariance choices and diagnostics. A checkout of the Mac commit alone will not reproduce the reviewed tree. Record changes and package paths for each comparison. This plan assumes no automatic update of either kbfit checkout.

### What transfers to fvspec

Paths in this section start at `kbfit/src/kbfit/` unless indicated otherwise.

| Precedent | fvspec decision |
|---|---|
| `project/project.py`, `project/layout.py`, `project/resolve.py`, `project/spec.py` | Keep filesystem discovery, typed named fragments and explicit resolution. Expose the resolved request for inspection before expensive work. Keep spectroscopy bases, windows, rotations and choices in fvspec. Keep sector paths and scattering configuration in kbfit. |
| `project/run.py` (`Run.open`, `_verify_consistency`), `execute/worker.py` | Verify stored config bytes before work. Avoid reserializing through a newer schema to check old bytes. Record scientific settings, input identity, implementation and output digests separately. Use full run IDs in dependencies. A user label or matching scientific hash cannot establish replay equivalence. |
| `project/profile.py` and `project/spec.py` | Profiles carry allocation, launch, staging and thread budgets. kbfit can limit `n_resamplings` in an unhashed profile. In fvspec freeze sampling method, count, ordered selection, failure policy, normalization, covariance and optimizer in scientific records. |
| Mac `project/run_registry.py`, `project/run_check.py` and `docs/design/run-ids-and-registry.md` at repository root | Keep exclusive directory claims, manifest-last publication, unique selector resolution and explicit incomplete-run diagnostics. The Ernest version still writes its planning manifest before tasks/status. Defer registry machinery. If introduced, resolve pointers once to full IDs. Tags group records and pointers aid navigation. Only a reviewed choice records a scientific selection. |
| `project/data.py`, `execute/data.py`, `assemble/inputs.py` | Use a common selection and normalization function for live and frozen sources. Preserve a complete support spectrum. Compare live, frozen and candidate inputs (§9). Keep large upstream artifacts pinned by verified references in fvspec, with private outputs per attempt. |
| `project/analysis/publish.py`, `dashboard/analysis.py`, `dashboard/context.py` | Reuse the pattern of one typed invocation with check, preview and explicit publication for CLI, notebook and Dash. Keep selections in each tab, bound caches by digest and selector, discard stale responses and invalidate stale figures. kbfit’s replaceable analysis bundles assume one publisher. Keep the fvspec result inventory immutable under concurrent attempts. |
| `Run.results()` in `project/run.py` | Test restoration of record-backed counts and status as well as older summary-only task metadata. Retain fvspec’s explicit central success, synthetic flag, covariance, failure mask and error eligibility. |

### Step 3 · A small shared atomic writer

The kbfit `project/run.py::_atomic_write` docstring records a 128-wide Slurm array race. Workers shared `status.tmp` and one rename failed after fitting. The scheduler then withheld finalization despite 250/250 completed fits. Both callers now need safe replacement.

1. Compare `kbfit/src/kbfit/project/run.py::_atomic_write` and [fvspec/publish.py](../fvspec/src/fvspec/publish.py). Extract a small, dependency-light helper in slat for text/bytes replacement. Use a private `mkstemp` in the destination directory, close it before `os.replace`, preserve requested flush/fsync behavior and remove temporary files on failure. Keep kbfit’s parent creation and UTF-8 behavior and fvspec’s existing fsync guarantee. Reuse through thin wrappers.
2. Keep `publish_new` distinct. It links the complete temporary file into place and fails if the destination exists. Replacing it with `os.replace` would allow a second publisher to overwrite a winner. Keep claims, paths, JSON/TOML schemas, result checks, task sentinels and retry policies application-owned. Share a no-replace helper only if a second caller needs that behavior.
3. Exercise both callers against the intended slat revision before changing imports. Keep existing kbfit run paths, hashes and manifest contents compatible. Regression targets on the Mac are `tests/python/test_run_creation.py`, `tests/python/test_run_registry.py::test_check_detects_config_tampering` and `tests/python/test_distributed_execution.py::test_atomic_write_survives_concurrent_writers_to_one_target`. Those 23 cases passed in the reviewed Mac tree. Some tests are absent on Ernest. Also run fvspec `tests/test_publication.py` and `tests/test_run.py`. Test failures before replacement, temporary-file cleanup, simultaneous writers and exactly one result publication. Record shared-filesystem evidence separately from local tests.
4. Optional kbfit cleanup in its own patch. `execute/data.py::freeze_run_data` appends one group per ensemble to a newly claimed file. The φ–ρ reference contains nine intermediate backups (55,593,984 bytes) beside a 13,226,168-byte final file. Pass `create_backups=False` only during this private construction. Test all groups, readback, no intermediate backups and refusal to overwrite existing run data. Leave user-owned files and historical backups alone.

### Scientific library boundary

Keep `CallableXModel` with the archived amplitude convention. Enforce full-rank Cholesky before minimization in fvspec and test refusal of the fallback. Preserve slat’s default whitening behavior for other consumers. `SamplingInfo` equality covers settings. Compare ordered sample IDs or verified order evidence separately. Keep general models, automatic reuse discovery, generic workflow engines and a distribution rename outside this pass.

For a failed replica, retain its index and error status and withhold the ordinary jackknife error in fvspec. The fit driver can use central parameters as placeholders when a replica raises, so finite parameter arrays alone cannot establish fit validity. The existing fit record and parameter writers can supply the arrays. The fvspec index supplies the run-level context. Failed-replica handling (`sigmondsamplings/sigmondsamplings/fitting/fit.py`) · Fit record writer (`sigmondsamplings/sigmondsamplings/fitting/result.py`)
