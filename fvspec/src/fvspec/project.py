"""The filesystem-backed :class:`Project` handle.

A project is a directory whose ``project.toml`` carries the ``[fvspec]``
marker. The handle reads and validates authored files, selects named inputs,
bases, specs, profiles and runs (rejecting ambiguous selectors), plans runs,
and opens their records. It holds no mutable state beyond its root.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from .errors import AmbiguousSelection, ProjectNotFound, SelectionError, SpecError
from .paths import PROJECT_FILE, ProjectPaths
from .specs import (
    AnalysisSpec,
    BasisSpec,
    ChoicesFile,
    FitPreset,
    InputSpec,
    ProfileSpec,
    ProjectFile,
    load_spec,
)

if TYPE_CHECKING:
    from .runs import RunHandle

M = TypeVar("M")

_KINDS: dict[str, tuple[str, type]] = {
    "input": ("inputs", InputSpec),
    "basis": ("basis_dir", BasisSpec),
    "spec": ("specs", AnalysisSpec),
    "profile": ("profiles", ProfileSpec),
    "fit": ("fit_dir", FitPreset),
    "choices": ("choices", ChoicesFile),
}


def _is_marked(path: Path) -> bool:
    """True when ``path`` is an fvspec ``project.toml`` (other tools' files are skipped)."""
    from slat.toml_config import load_toml_file

    try:
        document = load_toml_file(path)
    except Exception:
        return False
    marker = document.get("fvspec")
    return isinstance(marker, dict) and marker.get("kind") == "fvspec.project"


@dataclass
class CheckReport:
    root: Path
    files: dict[str, list[str]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {"root": str(self.root), "ok": self.ok, "files": self.files,
                "errors": self.errors, "observations": self.observations}


class Project:
    """A handle on one fvspec project directory."""

    def __init__(self, root: str | os.PathLike):
        paths = ProjectPaths(Path(root))
        if not paths.project_file.is_file():
            raise ProjectNotFound(f"{paths.root}: no {PROJECT_FILE}")
        if not _is_marked(paths.project_file):
            raise ProjectNotFound(f"{paths.project_file}: missing [fvspec] kind = \"fvspec.project\"")
        self._paths = paths
        self._info = load_spec(ProjectFile, paths.project_file)

    def __repr__(self) -> str:
        return f"Project({str(self.root)!r})"

    # ------------------------------------------------------------------
    # Discovery and identity
    # ------------------------------------------------------------------

    @classmethod
    def discover(cls, start: str | os.PathLike | None = None) -> Project:
        """The nearest enclosing directory with a schema-marked ``project.toml``."""
        here = Path(start or os.getcwd()).resolve()
        for directory in (here, *here.parents):
            candidate = directory / PROJECT_FILE
            if candidate.is_file() and _is_marked(candidate):
                return cls(directory)
        raise ProjectNotFound(f"no fvspec project.toml at or above {here}")

    @property
    def paths(self) -> ProjectPaths:
        return self._paths

    @property
    def root(self) -> Path:
        return self._paths.root

    @property
    def name(self) -> str:
        return self._info.project.name

    @property
    def info(self) -> ProjectFile:
        return self._info

    # ------------------------------------------------------------------
    # Authored files
    # ------------------------------------------------------------------

    def _directory(self, kind: str) -> Path:
        return getattr(self._paths, _KINDS[kind][0])

    def _files(self, kind: str) -> list[Path]:
        directory = self._directory(kind)
        return sorted(directory.glob("*.toml")) if directory.is_dir() else []

    def locate(self, kind: str, selector: str) -> Path:
        """The file a name or path selects.

        A selector ending in ``.toml`` (or containing ``/``) is a path, relative
        to the project root. Otherwise it is a name: it matches files whose stem
        or declared ``name`` equals it. Several distinct matches are ambiguous.
        """
        if kind not in _KINDS:
            raise SelectionError(f"unknown kind {kind!r}")
        if selector.endswith(".toml") or "/" in selector:
            path = self._paths.authored(selector)
            if not path.is_file():
                raise SelectionError(f"{kind} {selector!r}: {path} not found")
            return path.resolve()
        from slat.toml_config import load_toml_file

        matches = []
        for path in self._files(kind):
            declared = None
            try:
                declared = load_toml_file(path).get("name")
            except Exception:
                pass
            if path.stem == selector or declared == selector:
                matches.append(path.resolve())
        if not matches:
            raise SelectionError(f"no {kind} named {selector!r} in {self._directory(kind)}")
        if len(matches) > 1:
            listing = "\n".join(f"  {self._paths.relative(p)}" for p in matches)
            raise AmbiguousSelection(
                f"{kind} selector {selector!r} matches {len(matches)} files; "
                f"select one by path:\n{listing}")
        return matches[0]

    def load(self, kind: str, selector: str):
        path = self.locate(kind, selector)
        return path, load_spec(_KINDS[kind][1], path)

    def load_input(self, selector: str) -> tuple[Path, InputSpec]:
        return self.load("input", selector)

    def load_basis(self, selector: str) -> tuple[Path, BasisSpec]:
        return self.load("basis", selector)

    def load_spec(self, selector: str) -> tuple[Path, AnalysisSpec]:
        if Path(selector).is_absolute() or Path(selector).exists():
            path = Path(selector).resolve()
            return path, load_spec(AnalysisSpec, path)
        return self.load("spec", selector)

    def load_profile(self, selector: str) -> tuple[Path, ProfileSpec]:
        return self.load("profile", selector)

    def input_file(self, spec: InputSpec) -> Path:
        return self._paths.authored(spec.path).resolve()

    # ------------------------------------------------------------------
    # Check
    # ------------------------------------------------------------------

    def check(self) -> CheckReport:
        """Validate every authored file; observe input files by metadata only."""
        report = CheckReport(self.root)
        seen_names: dict[tuple[str, str], Path] = {}
        for kind, (_, model) in _KINDS.items():
            for path in self._files(kind):
                rel = self._paths.relative(path)
                report.files.setdefault(kind, []).append(rel)
                try:
                    spec = load_spec(model, path)
                except SpecError as exc:
                    report.errors.append(str(exc))
                    continue
                key = (kind, spec.name)
                if key in seen_names:
                    report.errors.append(
                        f"{kind} name {spec.name!r} is declared by both "
                        f"{self._paths.relative(seen_names[key])} and {rel}")
                seen_names[key] = path
                if kind == "input":
                    report.observations.append(self._observe_input(spec, rel))
        for obs in report.observations:
            if not obs["exists"]:
                report.errors.append(f"{obs['file']}: input file {obs['path']} not found")
            elif not obs.get("group_present", True):
                report.errors.append(
                    f"{obs['file']}: group {obs['group']!r} not in {obs['path']} "
                    f"(root groups: {obs.get('root_groups')})")
        for path in self._files("spec"):
            try:
                spec = load_spec(AnalysisSpec, path)
            except SpecError:
                continue
            refs = [(spec.input.ref, "input"), (spec.basis.ref, "basis")]
            if spec.fit is not None:
                refs.append((spec.fit.preset, "fit"))
            if spec.sampling.reference:
                refs.append((spec.sampling.reference, "input"))
            for ref, ref_kind in refs:
                try:
                    self.locate(ref_kind, ref)
                except SelectionError as exc:
                    report.errors.append(f"{self._paths.relative(path)}: {exc}")
        return report

    def _observe_input(self, spec: InputSpec, rel: str) -> dict[str, Any]:
        path = self.input_file(spec)
        obs: dict[str, Any] = {"file": rel, "name": spec.name, "path": str(path),
                               "group": spec.group, "exists": path.is_file()}
        if obs["exists"]:
            stat = path.stat()
            obs.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                       verification="metadata-only")
            try:
                import h5py

                with h5py.File(path, "r") as handle:
                    obs["root_groups"] = sorted(handle.keys())
                    obs["group_present"] = spec.group in handle
            except OSError as exc:
                obs["group_present"] = False
                obs["error"] = str(exc)
        return obs

    # ------------------------------------------------------------------
    # Planning and runs
    # ------------------------------------------------------------------

    def plan(self, spec: str, *, through: str = "rotate", label: str | None = None,
             request: dict[str, Any] | None = None, rotation: str | None = None) -> list[RunHandle]:
        """Resolve ``spec`` and freeze one run per stage up to ``through``."""
        from .planning import plan

        return plan(self, spec, through=through, label=label, request=request, rotation=rotation)

    def load_fit_preset(self, selector: str):
        return self.load("fit", selector)

    def choices(self, selector: str):
        """Resolve every choice in ``choices/<selector>.toml`` to its pinned fit record."""
        from .choices import load_choices

        return load_choices(self, selector)

    def runs(self) -> list[RunHandle]:
        from .runs import RunHandle

        if not self._paths.runs.is_dir():
            return []
        return [RunHandle(self, p.name) for p in sorted(self._paths.runs.iterdir())
                if p.is_dir() and not p.name.startswith(".")]

    def run(self, selector: str) -> RunHandle:
        """A run by exact ID, then exact label, then unique ID prefix."""
        from .runs import RunHandle

        exact = self._paths.run(selector).root
        if exact.is_dir():
            return RunHandle(self, selector)
        # An exact label wins over an ID prefix ("rot" must not also match "rotate-...").
        runs = self.runs()
        candidates = [run for run in runs if run.label == selector]
        if not candidates:
            candidates = [run for run in runs if run.run_id.startswith(selector)]
        if not candidates:
            raise SelectionError(f"no run matches {selector!r}")
        if len(candidates) > 1:
            listing = "\n".join(f"  {r.run_id} (label {r.label!r})" for r in candidates)
            raise AmbiguousSelection(f"run selector {selector!r} matches {len(candidates)} runs:\n"
                                     f"{listing}")
        return candidates[0]

    def iter_specs(self) -> Iterator[Path]:
        yield from self._files("spec")
