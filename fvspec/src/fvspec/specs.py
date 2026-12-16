"""Strict typed specs for the authored project TOML files.

Every model forbids unknown keys (``slat.toml_config.StrictModel``), so a typo
is a load-time error naming the field. Settings the pilot does not implement
yet are typed as single-value literals: a spec asking for them fails before
planning instead of being silently ignored.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

from pydantic import Field, ValidationError, field_validator, model_validator
from slat.toml_config import StrictModel, load_toml_file

from .errors import SpecError

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
Name = Annotated[str, Field(min_length=1, max_length=128)]


def _check_name(value: str) -> str:
    if not _NAME.match(value):
        raise ValueError(f"{value!r} is not a valid name (letters, digits, '.', '_', '-')")
    return value


class _Named(StrictModel):
    name: Name

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return _check_name(value)


# ---------------------------------------------------------------------------
# project.toml
# ---------------------------------------------------------------------------

PROJECT_KIND = "fvspec.project"


class ProjectMarker(StrictModel):
    """``[fvspec]``: the discovery marker that tells fvspec this is its project."""

    kind: Literal["fvspec.project"]
    schema_version: Literal[1]


class ProjectInfo(_Named):
    description: str | None = None


class ProjectFile(StrictModel):
    fvspec: ProjectMarker
    project: ProjectInfo


# ---------------------------------------------------------------------------
# inputs/<name>.toml
# ---------------------------------------------------------------------------


class EnsembleSpec(StrictModel):
    id: Name
    L: int = Field(gt=0)
    T: int = Field(gt=0)
    num_bins: int | None = Field(default=None, gt=0)


class InputSpec(_Named):
    """A named external dataset: file, HDF5 group, kind and pinned identities."""

    schema_version: Literal[1]
    description: str | None = None
    kind: Literal["sigmond-hdf5"] = "sigmond-hdf5"
    path: str
    group: Name
    data: Literal["bins", "samplings"]
    sha256: str | None = None
    """Expected content digest; planning fails if the file differs."""
    sample_ids: Literal["averaging-manifest", "none"] = "averaging-manifest"
    """Where the ordered configuration/replica IDs come from."""
    sample_ids_sha256: str | None = None
    """Expected digest of the ordered sample-ID list (canonical JSON)."""
    ensemble: EnsembleSpec | None = None
    conventions: dict[str, str | int | float | bool] | None = None

    @field_validator("sha256", "sample_ids_sha256")
    @classmethod
    def _digest(cls, value: str | None) -> str | None:
        if value is None:
            return None
        from .identity import normalize_digest

        return normalize_digest(value)


# ---------------------------------------------------------------------------
# configs/basis/<name>.toml
# ---------------------------------------------------------------------------


class BasisOperator(StrictModel):
    key: str = Field(min_length=1)
    """The stored SS operator key, e.g. ``isotriplet S=0 P=(0,0,0) T1up MDWF 0``."""
    index: int | None = Field(default=None, ge=0)
    """Original producer/operator-map index, kept for the record."""
    producer: str | None = None
    """The producer's full operator identity."""


class BasisSpec(_Named):
    schema_version: Literal[1]
    description: str | None = None
    operators: list[BasisOperator] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self):
        keys = [op.key for op in self.operators]
        if len(set(keys)) != len(keys):
            dup = sorted({k for k in keys if keys.count(k) > 1})
            raise ValueError(f"duplicate basis operators: {dup}")
        return self


# ---------------------------------------------------------------------------
# specs/<name>.toml
# ---------------------------------------------------------------------------


class ChannelSpec(StrictModel):
    isospin: str
    strangeness: int
    momentum_squared: int = Field(ge=0)
    irrep: str


class InputSelect(StrictModel):
    ref: str
    """An input name or a project-relative ``inputs/<name>.toml`` path."""
    group: Name
    """Must equal the input's declared HDF5 group."""


class SamplingSpec(StrictModel):
    method: Literal["jackknife"]
    block_size: Literal[1] = 1
    include_full_sample: Literal[True] = True
    order: Literal["preserve-input"] = "preserve-input"
    reference: str | None = None
    """Optional input holding archived samplings to compare every replica against."""


class TransformsSpec(StrictModel):
    fold: Literal[False] = False
    subtract_vev: Literal[False] = False


class BasisSelect(StrictModel):
    ref: str


class RotationSpec(StrictModel):
    kind: Literal["single-pivot"]
    arithmetic: Literal["complex", "real"]
    td: int = Field(ge=0)
    t0: int = Field(ge=0)
    tN: int = Field(ge=0)
    min_inv_condition: float = Field(ge=0)
    negative_eigenvalue_alarm: float | None = Field(default=None, le=0)
    replica_policy: Literal["fixed-full-sample"] = "fixed-full-sample"
    rotated_name: Name = "ROT"
    """Name of the rotated operators (``<channel> <rotated_name> <level>``)."""
    times: Literal["all"] | list[int] = "all"
    """``"all"``: every stored time, all of which must be fully covered."""
    write_rotated_bins: bool = False
    upper_triangle_only: bool = True

    @model_validator(mode="after")
    def _times(self):
        if self.tN > min(self.t0, self.td) or self.t0 == self.td:
            raise ValueError("require tN <= t0, td and t0 != td")
        if isinstance(self.times, list):
            if not self.times or len(set(self.times)) != len(self.times):
                raise ValueError("explicit times must be nonempty and distinct")
            if any(t < 0 for t in self.times):
                raise ValueError("times must be nonnegative")
        return self


# ---------------------------------------------------------------------------
# configs/fit/<name>.toml: a frozen fit preset
# ---------------------------------------------------------------------------

MODEL_FORMS: dict[str, tuple[tuple[str, ...], str]] = {
    "forward1": (("A", "E"), "A*exp(-E*(t-t0))"),
    "forward2": (("A", "E", "B", "gap"),
                 "A*exp(-E*(t-t0)) + B*exp(-(E+gap)*(t-t0))"),
    "symmetric1": (("A", "E"), "A*(exp(-E*(t-t0)) + exp(-E*(T-t-t0)))"),
    "symmetric2": (("A", "E", "B", "gap"),
                   "A*(exp(-E*(t-t0)) + exp(-E*(T-t-t0))) "
                   "+ B*(exp(-(E+gap)*(t-t0)) + exp(-(E+gap)*(T-t-t0)))"),
}
"""Implemented model forms: parameter order and the exact formula (t0 = window start)."""


class FitModelSpec(StrictModel):
    form: Literal["forward1", "forward2", "symmetric1", "symmetric2"]
    formula: str
    """Must equal the implemented formula for ``form`` (guards against drift)."""
    amplitude_reference: Literal["window-start"] = "window-start"
    params: list[str]
    bounds: dict[str, list[float]]
    initial: dict[str, float]
    seeds: list[dict[str, float]] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self):
        names, formula = MODEL_FORMS[self.form]
        if tuple(self.params) != names:
            raise ValueError(f"params for {self.form} must be {list(names)}")
        if self.formula != formula:
            raise ValueError(f"formula for {self.form} must be {formula!r}")
        for table, label in ((self.bounds, "bounds"), (self.initial, "initial")):
            if set(table) != set(names):
                raise ValueError(f"{label} must give exactly {list(names)}")
        for name, pair in self.bounds.items():
            if len(pair) != 2 or not pair[0] < pair[1]:
                raise ValueError(f"bounds.{name} must be [lower, upper] with lower < upper")
        for i, seed in enumerate(self.seeds):
            if set(seed) != set(names):
                raise ValueError(f"seeds[{i}] must give exactly {list(names)}")
            for name, value in seed.items():
                lo, hi = self.bounds[name]
                if not lo <= value <= hi:
                    raise ValueError(f"seeds[{i}].{name}={value} outside bounds")
        return self


class FitNormalization(StrictModel):
    kind: Literal["full-sample-at-window-start"]
    """Divide every sample by the full-sample value at the window's first time."""


class FitCovariance(StrictModel):
    kind: Literal["fixed-full-jackknife-per-window"]
    whitening: Literal["full-rank-cholesky"]
    """Reject (before minimizing) any window whose whitening is not a full-rank Cholesky."""


class FitMinimizer(StrictModel):
    algorithm: str
    options: dict[str, int | float | str | bool] = {}


class FitScreening(StrictModel):
    """Which central fits go on to replica fits; the others stay central-only.

    Screening applies to ``apply_to`` (every model when omitted). A screened
    window keeps its central point estimate and status, with no jackknife error.
    """

    apply_to: list[str] | None = None
    min_points: int = Field(default=0, ge=0)
    """Screen windows with fewer time slices than this."""
    min_Q: float = Field(ge=0, le=1)
    """Screen central fits with Q below this."""
    reject_below: dict[str, float] = Field(default_factory=dict)
    """Screen when a central parameter is below this value."""
    reject_above: dict[str, float] = Field(default_factory=dict)


class FitDiagnostics(StrictModel):
    """Recorded fit diagnostics; they never change a fit's status by themselves."""

    boundary_below: dict[str, float] = Field(default_factory=dict)
    """Central boundary flag: a parameter below this value."""
    boundary_above: dict[str, float] = Field(default_factory=dict)
    competing_models: list[str] | None = None
    """Models whose central trials are checked for competing minima (all if omitted)."""
    competing_delta_chi2: float = Field(default=1.0, ge=0)
    competing_delta_E: float = Field(default=0.05, ge=0)
    replica_boundary_below: dict[str, dict[str, float]] = Field(default_factory=dict)
    """Per model: count parameters with any replica below this value."""
    bound_margin: float = Field(default=1e-5, ge=0)
    """A replica within this of a fit bound counts as a bound hit."""
    energy_max_relative_error: float = 0.5
    leading_min_Q: float = 0.05
    significance: float = 2.0


class FitResampling(StrictModel):
    method: Literal["fit-every-replica"] = "fit-every-replica"
    x0: Literal["best-central-trial"] = "best-central-trial"
    backend: Literal["serial"] = "serial"
    failed_replicas: Literal["invalidate-standard-jackknife"] = "invalidate-standard-jackknife"


class FitPreset(_Named):
    schema_version: Literal[1]
    description: str | None = None
    q_definition: str
    models: dict[str, FitModelSpec] = Field(min_length=1)
    normalization: FitNormalization
    covariance: FitCovariance
    minimizer: FitMinimizer
    screening: FitScreening
    diagnostics: FitDiagnostics = FitDiagnostics()
    resampling: FitResampling = FitResampling()

    @model_validator(mode="after")
    def _known_models(self):
        for label, names in (("screening.apply_to", self.screening.apply_to),
                             ("diagnostics.competing_models", self.diagnostics.competing_models)):
            unknown = sorted(set(names or []) - set(self.models))
            if not unknown and label.startswith("diagnostics"):
                unknown = sorted(set(self.diagnostics.replica_boundary_below) - set(self.models))
            if unknown:
                raise ValueError(f"{label} names unknown models {unknown}")
        return self


class FitSelect(StrictModel):
    preset: str
    models: list[str] = Field(min_length=1)
    """Fitted models, in row order within a window."""


class ScanBlock(StrictModel):
    """An extra window grid: every ``tmin`` x ``tmax`` for ``levels`` and ``models``."""

    purpose: str
    levels: list[int] = Field(min_length=1)
    tmin: list[int] = Field(min_length=1)
    tmax: list[int] = Field(min_length=1)
    models: list[str] | None = None
    """Subset of the spec's fit models (all when omitted)."""


class ScanReuse(StrictModel):
    """Reuse complete replica fits of earlier scans when the new central agrees.

    A reused fit is copied bitwise from the named published scan run, with its
    origin recorded. Only fits with the same observable, window, model formula,
    bounds, normalization, covariance policy and minimizer are candidates.
    """

    runs: list[str] = Field(min_length=1)
    delta_chi2: float = Field(gt=0)
    delta_E: float = Field(gt=0)
    accept_implementation: dict[str, str] = Field(default_factory=dict)
    """Source run (as listed in ``runs``) → reason to reuse it although it was fitted
    by a different fvspec/slat implementation or package set (an explicit,
    recorded exception for supported historical inputs)."""

    @model_validator(mode="after")
    def _exceptions(self):
        unknown = sorted(set(self.accept_implementation) - set(self.runs))
        if unknown:
            raise ValueError(f"accept_implementation names {unknown}, which are not in runs")
        blank = sorted(k for k, v in self.accept_implementation.items() if not v.strip())
        if blank:
            raise ValueError(f"accept_implementation needs a reason for {blank}")
        return self


class ScanSpec(StrictModel):
    """Fit windows per rotated level (inclusive ``[tmin, tmax]``).

    Rows run level by level: the main grid (``tmin`` outer, models inner), then
    each block. A window/model already listed is not repeated.
    """

    levels: list[int] = Field(min_length=1)
    windows: list[list[int]] | None = None
    tmin: list[int] | None = None
    tmax_by_rot: list[int] | None = None
    blocks: list[ScanBlock] = Field(default_factory=list)
    reuse: ScanReuse | None = None

    @model_validator(mode="after")
    def _grid(self):
        if (self.windows is None) == (self.tmin is None or self.tmax_by_rot is None):
            raise ValueError("give either windows = [[tmin, tmax], ...] or tmin + tmax_by_rot")
        for w in self.windows or []:
            if len(w) != 2 or not 0 <= w[0] < w[1]:
                raise ValueError(f"window {w} must be [tmin, tmax] with 0 <= tmin < tmax")
        if len(set(self.levels)) != len(self.levels) or min(self.levels) < 0:
            raise ValueError("levels must be distinct and nonnegative")
        return self

    def windows_for(self, level: int) -> list[tuple[int, int]]:
        if self.windows is not None:
            return [tuple(w) for w in self.windows]
        if level >= len(self.tmax_by_rot):
            raise ValueError(f"tmax_by_rot has no entry for level {level}")
        return [(t, self.tmax_by_rot[level]) for t in self.tmin]


class AnalysisSpec(_Named):
    schema_version: Literal[1]
    description: str | None = None
    ensemble: EnsembleSpec
    channel: ChannelSpec
    input: InputSelect
    sampling: SamplingSpec
    transforms: TransformsSpec = TransformsSpec()
    basis: BasisSelect
    rotation: RotationSpec
    fit: FitSelect | None = None
    scan: ScanSpec | None = None


# ---------------------------------------------------------------------------
# profiles/<name>.toml
# ---------------------------------------------------------------------------


class SlurmResources(StrictModel):
    partition: str = "blue"
    cpus_per_task: int = Field(default=1, gt=0)
    mem: str = "4G"
    time: str = "00:30:00"


class ProfileSpec(_Named):
    """Execution settings: no scientific setting lives here."""

    schema_version: Literal[1]
    description: str | None = None
    executor: Literal["local"] = "local"
    threads: int = Field(default=1, gt=0)
    conda_env: str | None = None
    slurm: SlurmResources | None = None


# ---------------------------------------------------------------------------
# choices/<name>.toml
# ---------------------------------------------------------------------------


class ChoiceEstimate(StrictModel):
    parameter: str
    value: float
    error: float | None = None


class FitChoice(StrictModel):
    observable: str
    level: int
    status: Literal["chosen", "provisional", "unset"]
    reviewer: str
    rationale: str | None = None
    qualification: str | None = None
    rotation_run: str
    rotation_artifact_sha256: str
    pivot_id: str
    scan_run: str
    scan_index_sha256: str | None = None
    fit_parameters_sha256: str | None = None
    fit_id: str | None = None
    model: str | None = None
    tmin: int | None = None
    tmax: int | None = None
    estimate: ChoiceEstimate | None = None
    acknowledged: list[str] = Field(default_factory=list)
    """Diagnostics the reviewer accepted explicitly (e.g. ``competing-minima``)."""

    @model_validator(mode="after")
    def _complete(self):
        if self.status != "unset":
            missing = [k for k in ("scan_index_sha256", "fit_parameters_sha256", "fit_id", "model",
                                   "tmin", "tmax", "estimate") if getattr(self, k) is None]
            if missing:
                raise ValueError(f"a {self.status} choice needs {missing}")
        return self


class ChoicesFile(_Named):
    schema_version: Literal[1]
    kind: Literal["fvspec.choices"]
    created: str
    policy: Literal["fvspec.choice-policy/2"] | None = None
    """Review policy the file was written under; absent in files that predate it."""
    choices: list[FitChoice] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self):
        keys = [c.observable for c in self.choices]
        if len(set(keys)) != len(keys):
            raise ValueError("one choice per observable")
        return self


M = TypeVar("M", bound=StrictModel)


def load_spec(model: type[M], path: str | Path) -> M:
    """Parse and validate ``path`` as ``model``; errors name the file and fields."""
    path = Path(path)
    if not path.is_file():
        raise SpecError(f"{path}: file not found")
    try:
        document: dict[str, Any] = load_toml_file(path)
    except Exception as exc:  # tomlkit raises several parse error types
        raise SpecError(f"{path}: invalid TOML: {exc}") from exc
    try:
        return model.model_validate(document)
    except ValidationError as exc:
        lines = []
        for err in exc.errors():
            where = ".".join(str(p) for p in err["loc"]) or "<document>"
            lines.append(f"  {where}: {err['msg']}")
        raise SpecError(f"{path}: invalid {model.__name__}:\n" + "\n".join(lines)) from None
