# fvspec

Correlator-to-spectrum project workflow built on the `slat` library (shipped by
the `sigmondsamplings` distribution during the pilot). This is the PyCALQ
replacement described in [`docs/redesign.md`](../docs/redesign.md); it lives in
the PyCALQ checkout as an independently installable package and does not change
the legacy `pycalq` package.

Milestone 1 ("plan and rotate") is implemented:

```bash
fvspec project init DIR --name NAME     # new project skeleton
fvspec project check                    # strict TOML validation, inputs by metadata
fvspec inputs verify NAME [--metadata-only]
fvspec plan SPEC --through rotate [--label L] [--out plans/L.json]
fvspec run (RUN | --plan plans/L.json) [--profile NAME]
fvspec validate RUN                     # re-check a published run from its files
fvspec show RUN                         # identities and attempts
fvspec runs
fvspec kbfit-input REQUEST.toml --out DIR   # kbfit input from typed SS spectra (no project)
```

`RUN` is a run ID, a unique prefix, or a unique label. Add `--json` for
machine-readable output and `--project DIR` to skip discovery. `python -m
fvspec` is equivalent. Exit status: 0 success, 1 validation failure, 2 project,
spec or input error.

## Project layout

`fvspec.paths.ProjectPaths` owns the tree (see its module docstring). A
project is the nearest directory whose `project.toml` contains

```toml
[fvspec]
kind = "fvspec.project"
schema_version = 1
```

Authored files: `inputs/<name>.toml` (file, HDF5 group, bins/samplings, pinned
content digest and ordered sample-ID digest), `configs/basis/<name>.toml`
(ordered operator keys with producer identities), `specs/<name>.toml`
(ensemble, channel, input, sampling, transforms, basis, rotation) and
`profiles/<name>.toml` (execution only). Every model rejects unknown keys and
not-yet-implemented settings. `pilot/mdwf-spectroscopy/` is the MDWF a12m375
example.

## Runs

`plan` resolves the spec without reading samples (file digests, HDF5 metadata,
the averaging manifest's ordered sample IDs, `CorrelatorIndex.coverage`),
claims `runs/<run-id>/` exclusively, writes `request.toml`, `resolved.toml`,
`inputs.json`, `environment.json` and an authored-source snapshot, and
publishes `manifest.toml` last. A missing cell, wrong group, changed content,
reordered sample IDs or ambiguous selector fails before any run directory is
created.

`run` claims a new private `attempts/attempt-NNN/`, re-verifies every input
digest, assembles the matrix in basis order, jackknifes the bins
(`SamplingInfo.jackknife_for`), builds `SinglePivot.from_matrix`
(tN/t0/tD → norm/metric/diagonalize), rotates, writes the pivot and rotated
HDF5 with the slat writers, and validates the closed files (independent
`T†CT`, metric identity, round trips, rotation bindings, full-sample placement,
delete-one replicas, optional archived-jackknife comparison). Only then does it
claim publication, write `validation.json`, and publish `results.toml`
(hard-linked, never replaced). A failed or interrupted attempt publishes
nothing and stays inspectable; a retry is a new attempt; a published run is
never rerun (plan a new run to repeat it).

Before any compute, every attempt re-verifies the frozen run (resolved config
bytes, spec hash, `inputs.json` against the manifest, every input's digest,
group and sample order, reuse sources and upstream runs) and compares the
executing fvspec/slat revisions, diffs and key package versions with the plan.
A mismatch ends the attempt as `verification-failed` or
`implementation-changed`; `fvspec run --accept-code-change REASON` records an
explicit decision to proceed. Do not edit the fvspec or slat source tree
between `plan` and `run`, including while a test job runs from it.

### Recovering an abandoned publication claim

An attempt killed between claiming publication and writing `results.toml`
leaves `runs/<id>/.publication.claim`, and every later attempt stops with a
`PublicationConflict` naming the owner. `fvspec publication RUN` reports the
owner attempt, its outcome, host, pid and Slurm job. Confirm that writer has
stopped (`sacct -j JOB` on the login node shows a terminal state, or the pid is
gone on that host), then release it:

```bash
fvspec publication RUN --release attempt-NNN --writer-stopped "sacct: job 123 CANCELLED"
```

The claim and your evidence are kept in that attempt's `released-claim.json`;
the next `fvspec run RUN` publishes normally. A claim is never released
because it is old, only on this confirmation.

From a notebook:

```python
from fvspec import Project
from fvspec.stages import rotate

project = Project.discover()
(run,) = project.plan("specs/a12m375-retained20.toml", label="r1")
rotate.execute(run)
rotated = project.run("r1").open_rotated()      # digest-verified
```

## kbfit input (separate from the spectroscopy export)

`fvspec kbfit-input REQUEST.toml --out DIR` (`fvspec.kbfit_input`) turns
converted SS energy files plus explicit level assignments into kbfit sampling
files. It needs no fvspec project and shares nothing with the MDWF
rotate/scan/export recipe. The request pins each source by SHA-256 and names
the sampling (method, count, seed), the interacting unit and energy types, the
one absolute `psq = 0` reference, the relative and absolute support spectra,
and `[[levels]]` blocks `(ensemble, psq, irrep, levels)` with optional expected
NI assignments and ROT ids (recorded, never keys).

Each ensemble is checked in order, and each check is stored separately:
`loading` (pinned digest, ensemble identity), `level_selection` (exactly one
observable per requested key, energy type and unit; required support; no empty
selection), `normalization` (exactly one absolute `psq = 0` reference;
`PSQ0_<ref>_ref = 1`; relative × reference = absolute replica by replica),
`sample_alignment` (one sampling, the requested one, across ensembles;
`ecm = sqrt(elab^2 - P^2)` and `delab = elab - sum_NI E_free` replica by
replica; bitwise readback) and `covariance` (selected `ecm`, kbfit's residual
order, finite, symmetric, positive definite). If any fails, `DIR` holds only
`outcome.json` and the command exits 1. Otherwise `DIR` holds one `<name>.h5`
(group `data`) per ensemble, `ecm-covariance.h5` and `kbfit-input.json` (written
last). `scripts/phirho_kbfit_candidate.py` is the φ–ρ consumer regression.

## Tests

```bash
cd fvspec && python -m pytest -q
```

The tests generate a small averaged-bins project. They need a `sigmondsamplings`
with the `slat.correlators`, `slat.io` and `slat.sampling` re-exports.
On Ernest, run them in a batch job (`scripts/test.sbatch`, from the PyCALQ
checkout, with `-p green` while blue is busy). With no pytest arguments and 2 CPUs
it runs the suite as two parallel file shards (about 1 minute); with arguments,
one targeted pytest process. Do not edit the source tree while a job runs from it:
runs record the code identity at plan time and refuse a changed one.
