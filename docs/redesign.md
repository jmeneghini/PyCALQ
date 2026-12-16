# fvspec redesign plan

## 1. Recommendation and scope

Use **slat** now as the public name for the core Python library for lattice QCD correlators and spectroscopy. Build **fvspec**, the PyCALQ replacement, as a separate correlator-to-spectrum workflow package. Use a kbfit-style project directory, typed specs, immutable run records, and a **scan → review → save choices → reuse or refit** workflow.

- **slat** owns correlator matrices, averaging, GEVP rotations, resampling, effective energies, shared fitting, and scientific HDF5 I/O. Its shared configuration, plotting, provenance, and publication utilities also serve both applications.
- **fvspec** owns project specs, stage orchestration, fit reviews, accepted choices, comparisons, and spectrum exports. It depends on slat and has its own package and CLI.
- **kbfit** uses slat to load the published spectrum and work with its resampled energies and covariance. It owns Lüscher analysis and scattering models.

During the pilot, the `sigmondsamplings` distribution continues to ship both `slat` and `sigmondsamplings`. Expose the APIs needed by fvspec through the existing `slat` namespace as they are exercised, using the same underlying implementation. Develop fvspec in the existing PyCALQ checkout. Schedule the core distribution rename to `slat` after the MDWF pilot.

Use the existing MDWF a12m375 **retained20** study as the pilot. Start from its averaged bins, reproduce its saved `sigmondsamplings` rotation and fit results, and then add the raw-input adapter. Routine analysis, validation, and exports use `sigmondsamplings` and independent numerical checks. The saved native Sigmond comparisons belong to the historical evidence only.

The browser app is a second entry point to the same fvspec project. It links spectrum points to diagnostics, lets the analyst compare pivots and choose fit windows, and saves choices that the CLI can replay. See [Interactive analysis and fit-window review](#12-interactive-analysis-and-fit-window-review).

**Evidence.** This proposal was prepared in a read-only Codex session on Ernest and reviewed against local source and project examples. The numerical results come from saved study reports.

**Implementing this plan.** Start with the [implementation handoff](#15-implementation-handoff), the [core readiness review](#16-core-readiness-before-fvspec), the [verified MDWF artifact map](#14-mdwf-artifact-map-and-fit-reproduction), and the [sigmond_scripts precedents](#13-design-patterns-from-sigmond_scripts).

## 2. Evidence and current constraints

The pilot’s analysis and data roots are on Ernest.

```text
A = /latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/analysis/a12m375
D = /latticeQCD/raid3/jmeneghini/spectrum_analysis/corr_data/pi-pi-MDWF/a12m375
```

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

These reports record tolerance and failure-mask agreement. Physical level assignments are recorded separately in the fit review.

### Local implementation precedents

PyCALQ `2275a26` uses general/task YAML, a stateful project handler, numbered output directories, and glob or modification-time discovery. Replace those mechanisms with named inputs, typed specs, and explicit run references. Preserve preview, averaging, rotation, spectrum fitting, and comparison as user-facing operations. [Task handling](../pycalq.py#L78) · [Artifact discovery](../general/project_directory.py#L309) · [Rotation selection](../fvspectrum/sigmond_spectrum_fits.py#L520)

The checked-out kbfit development tree supplies the design precedent for typed specs, a filesystem-backed `Project` handle and `ProjectPaths`, frozen manifests, scientific hashes plus data identity, execution profiles, and registry pointers or tags. The registry is under active development. [kbfit project guide](../../kbfit/src/kbfit/project/README.md) · [Run publication](../../kbfit/src/kbfit/project/run.py#L519)

## 3. Library, workflow, and shared infrastructure

A **shared infrastructure** component belongs alongside the existing TOML and plotting helpers in slat when both applications need the same behavior, its interface is independent of physics and project layout, and it can be tested without scientific data. The numerical library in slat owns observable types, data formats, and scientific algorithms.

| Component | Proposed owner | Decision |
|---|---|---|
| Strict TOML parsing and serialization | `slat.toml_config` | Reuse existing implementation |
| File digests, portable paths, and atomic file replacement | `slat` | First candidates. Keep callers responsible for their path rules and serialized payloads. |
| Canonical serialization and hash primitives | `slat` | Share deterministic encoding where it matches. Each application owns the fields and schema version in its scientific hash. |
| Artifact reference and code provenance fields | `slat` | Consider after both consumers exercise file/group references and code version capture. |
| Atomic manifest-last publication | Each application calls slat primitives | Share atomic replacement now. Keep directory claims, manifest schemas, and success rules with the caller. |
| Presets and registry pointers/tags | Each application during the pilot | Revisit the generic `Ref[T]` shape and registry operations after both have concrete use and compatible semantics. |
| Spectroscopy project paths, stage graph, choices | fvspec | Application policy |
| kbfit sector paths, tasks, status, executors, data assembly | kbfit | Retain application ownership |
| Averaging, sampling, GEVP, fits, scientific interchange | slat numerical library (currently shipped by `sigmondsamplings`) | Library algorithms and formats |
| Scattering and Lüscher utilities | kbfit | Remove standalone phase-shift and scattering functionality from the new spectroscopy application. |

The `slat` namespace already supplies `StrictModel`, `TomlConfigModel`, and TOML helpers. The `sigmondsamplings` distribution ships both Python namespaces. Keep that packaging for the pilot. [TOML code](../../sigmondsamplings/slat/toml_config.py) · [Packaging configuration](../../sigmondsamplings/pyproject.toml#L61)

**First extraction.** Lift the same-directory atomic write from kbfit’s `run.py` into slat when fvspec needs to publish its first manifest. Keep kbfit’s caller and on-disk format compatible. Exercise successful publication, an interrupted write, and a competing run-directory claim. The applications own their respective `Project`, scope, validation, and lifecycle. [kbfit atomic writer](../../kbfit/src/kbfit/project/run.py#L719)

The dependency structure keeps scientific operations callable directly from notebooks and scripts. fvspec publishes an SS-native HDF5 spectrum that kbfit reads through slat. During the pilot, fvspec and kbfit get these APIs from the `sigmondsamplings` distribution.

```text
fvspec ───► slat
kbfit  ───► slat
```

**What to build in slat.** Start with `CorrelatorIndex`, `CorrelatorMatrix`, the averaging API and writer, `SinglePivot`, `SamplingFit`, and SS-native HDF5 energy and fit records. The MDWF scripts already use these APIs with `CallableXModel`. The first library gap worth investigating is a tested family of forward and finite-T exponential correlator models with an explicit amplitude reference time. Keep the saved pilot parameterization through the first comparison, then generalize it. Add reusable covariance or window-fit result support only where the existing fit APIs cannot preserve numerical evidence. Overlap-based state matching, correlated ratio construction, and energy reconstruction are later library candidates when multiple projects need the same operation. [SinglePivot usage](../../sigmondsamplings/docs/single_pivot_usage.md) · [Correlator fitting](../../sigmondsamplings/README.md#L383)

The MDWF adapter translates producer-specific labels and time indexing into typed correlators. fvspec owns the named input, operator selection, scan grid, fit decisions, export policy, and execution integration. Keep the cluster profile with the project. Shared project utilities operate on filesystem payloads independently of both workflows.

## 4. Project layout and sharing

Use one spectroscopy project across ensembles and channels, with named inputs, bases, and analysis variants. A filesystem-backed `Project` handle reads the tree and resolves typed specs. `ProjectPaths` owns path construction. Organize reusable files at the project root so a single-hadron fit or rotation can serve multiple channels and variants.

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
│   │   └── outcome.json
│   ├── artifacts/
│   ├── validation.json
│   └── results.toml                   # validated output inventory, published last
├── reviews/<review-id>/              # optional saved view and shareable HTML
├── exports/{spectroscopy,kbfit}/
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

## 6. Proposed TOML and CLI

The proposed `specs/a12m375-retained20.toml` defines the numerical settings shared across stages. The referenced basis file contains the exact ordered producer identities and SS operator keys.

```toml
schema_version = 1
name = "a12m375-retained20-primary"

[ensemble]
id = "a12m375"
L = 16
T = 48

[channel]
isospin = "isotriplet"
strangeness = 0
momentum_squared = 0
irrep = "T1up"

[input]
ref = "inputs/a12m375-averaged.toml"
group = "averaged"

[sampling]
method = "jackknife"
block_size = 1
include_full_sample = true
order = "preserve-input"

[transforms]
fold = false
subtract_vev = false

[basis]
ref = "configs/basis/retained20.toml"

[rotation]
kind = "single-pivot"
arithmetic = "complex"
td = 8
t0 = 4
tN = 4
min_inv_condition = 0.006666666666666667
negative_eigenvalue_alarm = -0.03333333333333333
replica_policy = "fixed-full-sample"

[fit]
preset = "configs/fit/two-exp-primary.toml"
primary = "forward-two-exp"
covariance = "fixed-full-jackknife-per-window"
whitening = "full-rank-cholesky"
failed_replicas = "invalidate-standard-jackknife"

[scan]
tmin = [3, 4, 5, 6, 7, 8]
tmax_by_rot = [14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 14, 12, 12, 14]
```

The preset must freeze the exact model formula, amplitude reference, normalization, bounds, optimizer settings, central seeds, replica initialization, windows, and diagnostic comparisons. A label such as “two exponential” is insufficient.

The proposed `fvspec` CLI plans a rotation, runs a scan against its output, then saves the reviewed choices.

```bash
fvspec project check
fvspec inputs verify a12m375-averaged --metadata-only
fvspec plan specs/a12m375-retained20.toml --through rotate \
  --out plans/pilot.json

fvspec run --plan plans/pilot.json --profile ernest-blue
fvspec validate "<rotation-run-id>"

fvspec scan specs/a12m375-retained20.toml \
  --rotation "<rotation-artifact-id>" --profile ernest-blue
fvspec review "<scan-run-id>" --out choices/a12m375-primary-v1.toml
fvspec fit --choices choices/a12m375-primary-v1.toml \
  --reuse verified --profile ernest-blue
fvspec export spectroscopy --fit "<fit-run-id>"
```

Metadata-only verification reports file and schema observations. Compute or verify content checksums at execution. On Ernest, run numerical stages on Slurm with `lqcd-ernest`, explicit resources, and bounded BLAS threads. Start resource sizing from the saved single-CPU runs and record MaxRSS and elapsed time before scaling.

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

The availability of aligned single-hadron reference samplings is open for this MDWF channel. Complete the spectroscopy pilot with the available inputs. Use the φ–ρ project to validate the shared SS-to-kbfit format and its reference-mass convention. Keep the MDWF scattering handoff pending until its own reference data and accepted levels are established.

Use these existing projects as follow-on fixtures.

| Fixture | Required behavior |
|---|---|
| H-dibaryon D200: `levels/fit_tasks.yaml`, `compare_spectrums_task.yaml`, `quick_tmin_picker.py`, `john_and_juan_final_choices.yml` | Per-ROT choices, one/two-exponential and ratio comparisons, explicit noninteracting assignments, shared single hadrons |
| Tetraquarks: `a1gm_with_tq_levels_B250/rotate.yml`, `common_analysis_code/src/tetraquarks/paths.py` | Split inputs, named ordered bases, complex improved operators, distinct phase/covariance settings, resolved logs |
| `two_scalar_fields/README.md`, `scripts/make_kbfit_data.py` | Templates across ten volumes, historical assignment mappings, sampling normalization, native SS export and reference mass |
| rho_nolan: `average_check_report.md`, `sigmond_truth/fit_compare_mpi.py` | Variant lineage, averaging discrepancies, pivot scans, fixed reference data, paired direct/ratio comparisons |

## 10. Milestones and cutover

| Milestone | Deliverable and completion check |
|---|---|
| **1. Plan and rotate** | Add `Project`, `ProjectPaths`, typed input and rotation specs, and a local worker callable from the CLI and a notebook. Freeze the averaged-bin reference, recreate the jackknife, and reproduce retained20. Gates 1–2 prove the project layout can drive the numerical path. |
| **2. Share publication** | Extract the atomic writer into slat with both callers exercised. Verify that pre-existing kbfit run paths, hashes, and manifest contents still resolve. This can land alongside the first publication change. |
| **3. Scan, review, and export** | Replay ROT 0, reproduce the saved selections, and complete gates 3–4. Exercise a failed replica and an ambiguous fit choice. A new scan reuses the existing rotation by explicit artifact ID. |
| **4. Ingest and expand** | Run the raw-input extension, add all26 as a diagnostic, and exercise an H-dibaryon ratio-fit case and a tetraquark basis variant. Validate the kbfit handoff with φ–ρ. |
| **5. Migrate projects** | Import known legacy YAML, supported `!include` fit choices, and archived spectrum HDF5. Emit the resolved typed spec and an import report identifying ambiguous paths, unknown keys, and output assumptions. Verify one real project before switching default entry points. Keep the old release available to reproduce archived analyses. |
| **6. Rename the core distribution** | After the MDWF pilot passes, rename the `sigmondsamplings` distribution to `slat` in a dedicated release. Check clean installations of fvspec and kbfit, both import paths, `ss`, the archived HDF5 fixtures, and the Ernest notebooks and job entry points. |

The implementation decisions still open are raw producer lineage for the full inventory, repeat-run tolerances for cross-environment checks, and aligned MDWF single-hadron inputs and accepted physical assignments for the scattering handoff. The first averaged-bin rotation milestone can proceed with the saved inputs.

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

Start with **Dash and Plotly** as an optional fvspec frontend, launched by a command such as `fvspec explore --project .`. Dash can link a spectrum click to several figures and has a two-handle range control. The existing kbfit dashboard gives us a local precedent for tab-local selections, bounded server caches, and calls into the same analysis API as the CLI. Build the reader and choice-writing operations in fvspec so a notebook can use them too. A shareable, read-only HTML export can bundle the saved plots and summaries for offline browsing. [Dash linked graphs](https://dash.plotly.com/interactive-graphing) · [Dash range slider](https://dash.plotly.com/dash-core-components/rangeslider) · [Plotly.js click events](https://plotly.com/javascript/plotlyjs-events/) · [kbfit dashboard design](../../kbfit/docs/design/dashboard-analysis-plan.md#L111)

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
- **Overlap factors.** Load saved overlaps or derive them from the same pivot and a compatible amplitude set. Convert model-specific amplitudes to the convention expected by slat, including any shift of the fit’s reference time. The current `SinglePivot.overlaps` API requires a complete amplitude set. Where that is unavailable, the panel can show a clearly labeled pivot-vector or `Z` diagnostic and say what is missing from the fitted overlap view. [Overlap API](../../sigmondsamplings/sigmondsamplings/correlators/pivot.py#L631) · [Amplitude and normalization conventions](../../sigmondsamplings/docs/single_pivot_usage.md#L34)

### Vary the GEVP and compare spectra

Switch instantly among computed pivots that share the same input. Show the two spectra together, with retained rank, eigencut, warnings, and state-match quality. When comparing distinct pivots, match states in a common basis with a declared metric and record the reference pivot, overlap score, and ambiguity. For mixed or near-degenerate modes, offer a subspace comparison. Keep ambiguous and missing matches visible. Show paired energy differences with jackknife errors only when the replica identities and order agree. A rotated mode with no saved fit can display its effective energy while its spectrum point is pending.

Expose `t_N`, `t_0`, `t_D`, and the eigenvalue cut as draft controls. A computed setting loads the saved rotation and its fits. For a new setting, **Run pivot** resolves a spec against the existing averaged or resampled input and submits a standard fvspec run. Fit only the requested modes and scan windows for that new rotation. Start with a focused, precomputed grid for smooth exploration. A new settings combination may take a job to finish. On Ernest, the app submits and monitors the existing Slurm execution path, and fit and scan workers do the numerical work on compute nodes. The CLI and app share the same manifests and retry rules.

### Choose `t_min` and `t_max`

Use two handles snapped to the actual time coordinates, with editable endpoint values. Highlight the same inclusive window on the correlator and effective-energy plots. A click on a tested scan cell sets both endpoints and brings up its exact fit record. An untested window can be queued with **Run fit** using the same rotation, model, covariance, and sampling policy. Moving a handle updates the view immediately. Job submission is a separate button.

Keep the candidate window in the tab while the analyst compares nearby windows, models, or pivots. **Save choice** writes the same versioned `choices/<name>.toml` used by `fvspec fit --choices`. Record the rotation and fit artifact IDs, observable key, model, inclusive window, reviewer, and optional rationale or qualification. Check that the fit record matches the selected window and scientific settings before saving. Allow an explicit unset or provisional choice so an inconclusive mode can remain visible in review. Save a new revision or check the expected file version before replacing an existing choice from another tab.

### Use the existing project files

| Location | What the app reads or writes |
|---|---|
| `runs/<rotation-id>/artifacts/` | Published pivot, rotated correlators, ordered operator keys, and diagnostics. All fit variants can reuse this rotation. |
| `runs/<scan-id>/artifacts/` | Compact index by observable, model, and window pointing to fit-record and sampling groups in HDF5. The index carries energy, error, quality, replica status, and failure reasons for fast browsing. |
| `runs/<comparison-id>/artifacts/` | State and subspace matches, overlap scores, and paired comparison summaries. |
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

The useful deliverable for the first fvspec plan is a readable preview of the resolved operator order, time bounds, HDF5 groups, sampling plan, and expected products. The same preview should serve the CLI and the app. Bind dataset discovery to the selected project and immutable input references so two projects or browser tabs can inspect independently.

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

This fixture requires full-rank Cholesky for every fit window. The current general `WhiteningTransform.from_stats` may fall back to eigendecomposition. Verify `fit.objective.whitening.source` and rank before accepting a fit under this policy. Use `fit_resampled` for measured jackknife uncertainty. The existing `fit_full_sample` also generates synthetic parameter draws, so any preview based on it must carry synthetic status and stay out of the measured-replica export. [Whitening](../../sigmondsamplings/sigmondsamplings/fitting/whitening.py#L30) · [Fit objective](../../sigmondsamplings/sigmondsamplings/fitting/objective.py#L65) · [Full-sample fitting](../../sigmondsamplings/sigmondsamplings/fitting/fit.py#L703) · [Resampled fitting](../../sigmondsamplings/sigmondsamplings/fitting/fit.py#L1248)

### Reference reads and open checks

1. Read `A/README.md` and `D/jk_corrs/a12m375_jk.validation.json`, then `A/gevp/{config.json,basis.csv,conventions.json,validation.json}`.
2. Read `A/gevp/scripts/{probe.py,finalize.py}` and `A/scripts/jackknife.py` for the independent matrix contraction and delete-one checks. Reuse the calculations in a new harness with new output paths. The historical scripts write their own study artifacts.
3. Read `A/fit_scans/two_exp_primary/{config.json,selection.json,scan.json,validation.json}` and `A/fit_scans/logs/source-1932872/{primary_common.py,primary_scan.py}`. The reused ROT 0 fit has earlier source in `A/fit_scans/logs/source-1932869/{common.py,early_refit.py}`.
4. For raw ingest, use `D/avg_corrs/operator_map.csv` for the GI identities and `A/gevp/basis.csv` for retained and dropped operators. `conventions.json` covers two inspected inputs, `D/raw_corrs/152/correlators_source_time0.hdf5` and `correlators_source_time24.hdf5`. The first groups hold `Correlator`, `SinkOperator`, and `SourceOperator`, with 48 correlator entries. Confirm the full raw inventory, stream boundaries, configuration order, and time and row conventions before reducing it. The mapping CSVs and archived array sizes cover only part of that lineage.

The averaged-bin pilot can proceed against the pinned archive. Scattering export for a12m375 still depends on aligned single-hadron references and explicitly accepted physical levels. The φ–ρ fixture is the separate consumer check. kbfit currently expects a unique absolute PSQ=0 reference mass and single-hadron masses in reference units. Its level selector operates on PSQ, irrep, and level index and preserves the support spectra. [kbfit input selection and nuisance parameters](../../kbfit/src/kbfit/assemble/inputs.py#L43)

## 15. Implementation handoff

**Start with the rotation slice.** Set up the fvspec package and make `project check → plan --through rotate → run → validate` work end to end on a small local fixture. Register the archived a12m375 averaged bins and basis in a new project and run the same path there. Deliver the resolved plan, pivot, rotated samplings, and validation report. Use that output as the pinned input to the next slice, which reproduces ROT 0 `[5,14]` and exports a choice. Dash, raw ingestion, broad legacy migration, and the core distribution rename follow their own milestones.

### Code locations and public boundaries

| Location | Initial contents |
|---|---|
| PyCALQ checkout | Add an independently installable fvspec package. A practical pilot layout is `fvspec/pyproject.toml`, `fvspec/src/fvspec/`, and `fvspec/tests/`. The legacy checkout can still build its existing package for archived runs. Start fvspec at Python 3.11 to match the current core dependency. |
| fvspec project layer | Strict models and resolution for project info, input refs, basis, rotation, fit, scan, and profiles. A filesystem-backed `Project` handle returns plans and reads manifests. One path module owns the directory tree. |
| fvspec worker and CLI | Implement one local worker for the same resolved stage request used by the CLI, notebook, and later Slurm executor. Add direct stage functions first with typed input and output records. Extract an executor interface when adding the second executor. |
| fvspec review and optional Dash extra | Build pure loaders that resolve a spectrum point or fit-window key to its evidence, then use them from the CLI and Dash. Supply the same choice model to both. |
| sigmondsamplings checkout | Use its existing implementations via the public APIs. Introduce only the `slat` public imports exercised by fvspec and verify identity with the existing imported types. Add a strict library whitening API only if the current objective’s whitening metadata cannot express or enforce the requested policy. |
| kbfit checkout | Use the existing project and publication code as examples. The first integration check loads a φ–ρ SS-native spectrum through its existing source and fit-data code. |

The starting source review used PyCALQ `2275a26`, sigmondsamplings `17d919b`, and the local kbfit `dev` checkout at `5a8665b` with in-progress changes. Check current branches and working trees before editing. A small Slat extraction belongs in its own patch once the fvspec caller needs it. Keep the numerical pilot and the package rename separate.

### First vertical slice through the public APIs

1. **Resolve without expensive reads.** Match an fvspec project schema marker during project discovery. Parse TOML with `slat.toml_config` and validate unknown keys. Resolve file/group refs, the typed ensemble and channel, ordered operator identities, stored key form, explicit separations, sampling settings, and pivot parameters. Use `SigmondLoader(..., group=...)` and `CorrelatorIndex.coverage(...)` to explain missing cells without reading samples. Freeze the complete resolved config and input identities before execution.
2. **Load and resample.** Assemble `loader.correlators.matrix(...)` in the pinned basis order. For MDWF pass `SamplingInfo.jackknife_for(index.ensemble_info)` when assembling bins into samplings. Check that full-sample placement, bin and replica identity, ensemble geometry, and time coordinates match `14`. `SamplingInfo` equality covers method and settings. Carry ordered configuration/replica IDs or a verified order manifest separately to establish alignment.
3. **Build once and apply the fixed pivot.** Map `tN`, `t0`, `tD` to `norm_time`, `metric_time`, `diagonalize_time` in `SinglePivot.from_matrix`. Pass the explicit complex numeric type, cutoff, and alarm. Use `pivot.rotate(matrix)` for the requested data and record the transformation and rank diagnostics. Use `SinglePivot.write/read` and the existing matrix HDF5 writer. Preserve `RotationBinding(pivot_id, index)` in the rotated metadata. Validate reloaded data and independent `T†CT` before publishing. [Matrix assembly and coverage](../../sigmondsamplings/sigmondsamplings/correlators/index.py#L256) · [Fixed pivot construction and rotation](../../sigmondsamplings/sigmondsamplings/correlators/pivot.py#L445) · [RotationBinding](../../sigmondsamplings/sigmondsamplings/observables/series.py#L126)
4. **Fit one mode through the same path used by scans.** Select the typed diagonal and real component, slice by exact coordinates, and use `SamplingFit.from_data` with the bound model and resolved parameter spec. Apply the frozen normalization and Cholesky policy. Run the central trials and replica fits using the shared fitting machinery. Write native fit parameter samplings and a compact scan index, then validate the stored results against the archived record before broadening the grid. [Fit construction](../../sigmondsamplings/sigmondsamplings/fitting/fit.py#L586)
5. **Publish and replay.** Write a choice referencing that exact result and have the CLI resolve and publish from it. Read the spectrum back with slat and check the samples, metadata, and display order. Open the same fit and rotation in the saved-results review app after the CLI path works.

### Version-one records and execution behavior

| Record | Required contents |
|---|---|
| `manifest.toml` plus `resolved.toml` | Schema version, run ID, stage kind, resolved science settings and config digest, input references, and recorded code/environment identity. Each input has a role, locator and HDF5 group where applicable, content identity, and applicable order/convention evidence. A plan preview can carry expected digests with a clear verification status. |
| `attempts/<attempt-id>/execution.json` and `outcome.json` | Run digest, profile, command or batch script, resource settings, start/end, scheduler job ID if assigned, and terminal outcome or unresolved submission status. |
| `results.toml` plus `validation.json` | Producer run and attempt, artifact kind, relative path, explicit group, content digest, upstream IDs, and scoped validation results. The result inventory is the publication marker. |
| Scan index and choice | Each index row carries the rotation artifact and typed observable key, exact time coordinates, model/parameter settings fingerprint, covariance policy, central and replica status, fit diagnostics, and HDF5 file/group pointer. A choice pins a row and its output digest with reviewer and status. Browser state keeps these IDs and the current view. Fit and replica arrays stay in HDF5. |

Use deterministic encoding for the resolved spec hash, retain the order of arrays such as the basis and sample IDs, and record the digest at freeze time. Treat file paths as locators. A relocated file with matching content and scientific metadata retains its identity. A changed digest or group fails validation before use. Use explicit status plus absent optional fields for failed fits in the index. Keep masks and sampling slots in the numerical artifact.

Each attempt writes to private files. Validate closed artifacts before publishing a single atomic result inventory. Use unique temporary files on the destination filesystem and an exclusive claim for run creation and publication. A retry gets a new attempt. Once a validated result exists, a deliberate repeat can use a new run ID. This keeps existing choices pointed at the exact published data. kbfit’s atomic-write code records a real Slurm race with a shared temporary filename, so exercise a competing writer in a focused test. [kbfit atomic writer](../../kbfit/src/kbfit/project/run.py#L719) · [Python file replacement](https://docs.python.org/3/library/os.html#os.replace)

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

For the library baseline, the local `lqcd-dev` environment passed **132 tests** on `17d919b` using the existing test files below. Run these when touching the library APIs used by fvspec. MDWF becomes a separate archive-based regression on Ernest.

```bash
python -m pytest -q tests/test_pivot.py tests/test_correlator_effective.py \
  tests/test_correlator_average.py tests/test_fitting_from_data.py \
  tests/test_pycalq_levels.py
```

At each handoff, leave the implemented commands, exact invocation and source revisions, fixture and run locations, pass/fail evidence, and the next unfinished milestone. The first stop point is a validated named rotate run opened from a second process with the same identities and without rerunning its inputs.

## 16. Core readiness before fvspec

**Start the fvspec rotation slice on `17d919b`.** The existing `ss pivot` command already assembles a matrix, builds a fixed `SinglePivot`, rotates the data, and writes a pivot and rotated HDF5. Core tests cover pivot identity, import/export of rotated metadata, and reuse of saved pivots. The rotation slice adds project planning, provenance and explicit artifact selection around these APIs. [Existing CLI implementation](../../sigmondsamplings/sigmondsamplings/cli/main.py#L384) · [Rotation identity tests](../../sigmondsamplings/tests/test_correlator_identity.py#L123)

| Timing | Core decision |
|---|---|
| **Alongside the first fvspec imports** | Add narrow `slat` re-exports as fvspec reaches the numerical APIs. For rotation this means the loader, correlator matrix and pivot, and sampling metadata. `slat.correlators` is currently absent. Verify that the new and existing imports resolve to the same classes, including after HDF5 readback. The `sigmondsamplings` distribution supplies both import paths during the pilot. |
| **Before regular fit-scan write/read** | Fix `FitResult.from_hdf5` so the attempted and failed counts agree with restored per-replica records when those records are supplied. A local round-trip with 24 attempted fits and one marked failed restored the failure map correctly but produced `n_fits=0` and `n_failed=0`. Extend the existing regression test to cover the counts, including older record groups and supplied metadata. Persist explicit central success, covariance policy, and synthetic status in the fvspec fit record. These values drive review and export eligibility. [Fit reload](../../sigmondsamplings/sigmondsamplings/fitting/result.py#L824) · [Existing regression test](../../sigmondsamplings/tests/test_fitting_driver.py#L340) |
| **At the first correlated fit** | Require full-rank Cholesky for the MDWF spec and record its source and rank. fvspec can enforce this today with the prepared objective’s `whitening` metadata and reject the eigendecomposition fallback before minimizing. A public opt-in strict policy in slat would also serve notebook and kbfit callers if they need it. Preserve the current default and test both policies on a rank-deficient covariance. [Whitening behavior](../../sigmondsamplings/sigmondsamplings/fitting/whitening.py#L30) |
| **At the first import or comparison that needs it** | Carry ordered configuration and replica IDs and their evidence in fvspec manifests. `SamplingInfo` captures settings. It can be equal for files assembled in different orders. Require verified alignment for paired energy differences or joint fits. Evaluate moving a shared order reader into slat once a second consumer needs it. [SamplingInfo equality](../../sigmondsamplings/sigmondsamplings/observables/context.py#L531) · [Existing averaging-manifest writer](../../sigmondsamplings/sigmondsamplings/io/average.py#L181) |

For a failed replica, retain its index and error status and withhold the ordinary jackknife error in fvspec. The fit driver can use central parameters as placeholders when a replica raises, so finite parameter arrays alone cannot establish fit validity. The existing fit record and parameter writers can supply the arrays. The fvspec index supplies the run-level context. [Failed-replica handling](../../sigmondsamplings/sigmondsamplings/fitting/fit.py#L1103) · [Fit record writer](../../sigmondsamplings/sigmondsamplings/fitting/result.py#L543)

Keep the first MDWF model on `CallableXModel` with the archived parameterization. Shared forward and finite-T models, cross-pivot matching helpers, and overlap calculations with incomplete fit sets can evolve after a concrete consumer exercises each contract. The optional atomic-file helper extraction can land with the first fvspec publication path and retain kbfit compatibility.

**Ernest source check.** The Mac and Ernest `main` checkouts both resolve to `17d919b3e6b4bb1c33243cbeeeddf70f19ccd473`. The Ernest-only working-tree edit is `/home/jmeneghini/code/lqcd/sigmondsamplings/MDWF_AVERAGING_HANDOFF.md`. It records the full a12m375 slat average, its validation and provenance, and the limited historical native check. The other Ernest worktree (`codex/correlator-average`) is clean, and the Ernest local branch-tip commits are already present in the Mac repository, including the historical backup. Use the common source commit as the pilot baseline and record the execution environment separately when running the numerical regression.

In addition to the 132-test baseline in `15`, 19 focused local CLI pivot, identity, and fit-record tests passed. The failure-count mismatch above was checked separately with a temporary HDF5 round-trip. That is a targeted fit-reload regression for the next core patch.
