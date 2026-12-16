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
