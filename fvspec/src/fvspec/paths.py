"""The one module that owns the fvspec project directory tree.

::

    <root>/
    ├── project.toml                 schema marker, project identity
    ├── configs/{basis,ensembles,fit}/<name>.toml
    ├── profiles/<name>.toml         execution profiles
    ├── inputs/<name>.toml           named input references
    ├── specs/<name>.toml            analysis specs
    ├── choices/  reviews/  exports/  historical/
    ├── plans/<name>.json            resolved batch plans (generated)
    └── runs/<run-id>/               one frozen invocation        ── RunPaths
        ├── request.toml  resolved.toml  inputs.json  environment.json
        ├── source/                  authored TOML snapshot
        ├── manifest.toml            frozen run inputs, published last at plan time
        ├── attempts/<attempt-id>/   private per-attempt files    ── AttemptPaths
        │   ├── execution.json  outcome.json  validation.json
        │   ├── logs/
        │   └── artifacts/
        ├── validation.json          validation of the published attempt
        └── results.toml             output inventory, published last

Every node holds absolute :class:`pathlib.Path` objects. Authored paths in
TOML resolve against the project root (absolute paths are kept).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_FILE = "project.toml"


def _toml(directory: Path, name: str) -> Path:
    return directory / (name if name.endswith(".toml") else f"{name}.toml")


@dataclass(frozen=True)
class AttemptPaths:
    root: Path

    @property
    def id(self) -> str:
        return self.root.name

    @property
    def execution(self) -> Path:
        return self.root / "execution.json"

    @property
    def outcome(self) -> Path:
        return self.root / "outcome.json"

    @property
    def validation(self) -> Path:
        return self.root / "validation.json"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @property
    def id(self) -> str:
        return self.root.name

    @property
    def request(self) -> Path:
        return self.root / "request.toml"

    @property
    def resolved(self) -> Path:
        return self.root / "resolved.toml"

    @property
    def inputs(self) -> Path:
        return self.root / "inputs.json"

    @property
    def environment(self) -> Path:
        return self.root / "environment.json"

    @property
    def source(self) -> Path:
        return self.root / "source"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.toml"

    @property
    def attempts(self) -> Path:
        return self.root / "attempts"

    def attempt(self, attempt_id: str) -> AttemptPaths:
        return AttemptPaths(self.attempts / attempt_id)

    @property
    def validation(self) -> Path:
        return self.root / "validation.json"

    @property
    def results(self) -> Path:
        return self.root / "results.toml"

    @property
    def publication_claim(self) -> Path:
        """Exclusive marker naming the attempt that is publishing results."""
        return self.root / ".publication.claim"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root).resolve())

    @property
    def project_file(self) -> Path:
        return self.root / PROJECT_FILE

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def basis_dir(self) -> Path:
        return self.configs / "basis"

    def basis(self, name: str) -> Path:
        return _toml(self.basis_dir, name)

    @property
    def fit_dir(self) -> Path:
        return self.configs / "fit"

    def fit_preset(self, name: str) -> Path:
        return _toml(self.fit_dir, name)

    def choice(self, name: str) -> Path:
        return _toml(self.choices, name)

    @property
    def ensembles_dir(self) -> Path:
        return self.configs / "ensembles"

    @property
    def profiles(self) -> Path:
        return self.root / "profiles"

    def profile(self, name: str) -> Path:
        return _toml(self.profiles, name)

    @property
    def inputs(self) -> Path:
        return self.root / "inputs"

    def input(self, name: str) -> Path:
        return _toml(self.inputs, name)

    @property
    def specs(self) -> Path:
        return self.root / "specs"

    def spec(self, name: str) -> Path:
        return _toml(self.specs, name)

    @property
    def plans(self) -> Path:
        return self.root / "plans"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    def run(self, run_id: str) -> RunPaths:
        return RunPaths(self.runs / run_id)

    @property
    def choices(self) -> Path:
        return self.root / "choices"

    @property
    def reviews(self) -> Path:
        return self.root / "reviews"

    @property
    def exports(self) -> Path:
        return self.root / "exports"

    @property
    def historical(self) -> Path:
        return self.root / "historical"

    def authored(self, path: str | Path) -> Path:
        """An authored path: absolute paths kept, relative paths joined to the root."""
        p = Path(path).expanduser()
        return p if p.is_absolute() else self.root / p

    def relative(self, path: Path) -> str:
        """``path`` relative to the root when inside it, else absolute."""
        path = Path(path).resolve()
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return str(path)
