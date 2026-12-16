"""Read-side handle on one run directory and its published results."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import Any

from slat.toml_config import load_toml_file

from .errors import RunStateError
from .identity import file_digest
from .paths import AttemptPaths, RunPaths
from .publish import claim_dir


def _json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


class RunHandle:
    """One frozen invocation. Reads never modify the run."""

    def __init__(self, project, run_id: str):
        self.project = project
        self.run_id = run_id
        self.paths: RunPaths = project.paths.run(run_id)
        if not self.paths.root.is_dir():
            raise RunStateError(f"run {run_id} not found under {project.paths.runs}")

    def __repr__(self) -> str:
        return f"RunHandle({self.run_id!r})"

    # -- planning records -----------------------------------------------------

    @property
    def is_frozen(self) -> bool:
        return self.paths.manifest.is_file()

    @cached_property
    def manifest(self) -> dict[str, Any]:
        if not self.is_frozen:
            raise RunStateError(f"run {self.run_id} has no manifest.toml: incomplete plan")
        return load_toml_file(self.paths.manifest)

    @property
    def manifest_digest(self) -> str:
        return file_digest(self.paths.manifest)

    @property
    def label(self) -> str | None:
        return self.manifest.get("label") if self.is_frozen else None

    @property
    def stage(self) -> str:
        return self.manifest["stage"]

    def resolved(self) -> dict[str, Any]:
        return load_toml_file(self.paths.resolved)

    def inputs(self) -> dict[str, Any]:
        return _json(self.paths.inputs) or {}

    # -- attempts --------------------------------------------------------------

    def attempts(self) -> list[dict[str, Any]]:
        if not self.paths.attempts.is_dir():
            return []
        out = []
        for root in sorted(p for p in self.paths.attempts.iterdir() if p.is_dir()):
            attempt = AttemptPaths(root)
            out.append({"id": attempt.id, "execution": _json(attempt.execution),
                        "outcome": _json(attempt.outcome)})
        return out

    def new_attempt(self) -> AttemptPaths:
        """Claim the next ``attempt-NNN`` directory exclusively."""
        self.paths.attempts.mkdir(exist_ok=True)
        for n in range(1, 10_000):
            attempt = self.paths.attempt(f"attempt-{n:03d}")
            try:
                claim_dir(attempt.root)
            except FileExistsError:
                continue
            attempt.artifacts.mkdir()
            attempt.logs.mkdir()
            return attempt
        raise RunStateError(f"run {self.run_id}: no free attempt slot")

    # -- results ---------------------------------------------------------------

    @property
    def is_published(self) -> bool:
        return self.paths.results.is_file()

    @cached_property
    def results(self) -> dict[str, Any]:
        if not self.is_published:
            raise RunStateError(f"run {self.run_id} has no published results.toml")
        return load_toml_file(self.paths.results)

    def artifact(self, kind: str) -> dict[str, Any]:
        matches = [a for a in self.results["artifacts"] if a["kind"] == kind]
        if len(matches) != 1:
            raise RunStateError(f"run {self.run_id}: {len(matches)} artifacts of kind {kind!r}")
        return matches[0]

    def artifact_path(self, kind: str, *, expect_sha256: str | None = None,
                      verify: bool = True) -> Path:
        """The published file for ``kind``; its digest is checked when ``verify``."""
        entry = self.artifact(kind)
        path = self.paths.root / entry["path"]
        if expect_sha256 is not None and expect_sha256 != entry["sha256"]:
            raise RunStateError(f"run {self.run_id} {kind}: published digest {entry['sha256']} "
                                f"is not the pinned {expect_sha256}")
        if verify:
            actual = file_digest(path)
            if actual != entry["sha256"]:
                raise RunStateError(f"run {self.run_id} {kind}: {path} digest {actual} differs "
                                    f"from published {entry['sha256']}")
        return path

    def open_pivot(self, *, verify: bool = True):
        from slat.correlators import SinglePivot

        entry = self.artifact("pivot")
        return SinglePivot.read(self.artifact_path("pivot", verify=verify), group=entry["group"])

    def open_rotated(self, kind: str = "rotated-samplings", *, verify: bool = True):
        """The published rotated matrix, in its recorded level order."""
        from slat.correlators import parse_operator
        from slat.io import SigmondLoader

        entry = self.artifact(kind)
        path = self.artifact_path(kind, verify=verify)
        index = SigmondLoader(str(path), group=entry["group"]).correlators
        return index.matrix([parse_operator(op) for op in entry["operators"]])

    def identities(self) -> dict[str, Any]:
        """The identities a consumer pins: run, spec, inputs, outputs."""
        m = self.manifest
        out: dict[str, Any] = {
            "run_id": self.run_id, "stage": m["stage"], "label": m.get("label"),
            "manifest_sha256": self.manifest_digest, "spec_hash": m["spec"]["hash"],
            "config_sha256": m["config"]["sha256"],
            "inputs": [{k: i.get(k) for k in ("role", "name", "group", "sha256", "identity_digest",
                                              "sample_ids_sha256")} for i in m["inputs"]],
            "code": {k: m["code"][k]["commit"] for k in ("fvspec", "slat")},
            "published": self.is_published,
        }
        if self.is_published:
            r = self.results
            out["attempt_id"] = r["attempt_id"]
            out["artifacts"] = {a["kind"]: a["sha256"] for a in r["artifacts"]}
            pivot = [a for a in r["artifacts"] if a["kind"] == "pivot"]
            if pivot:
                out["pivot_id"] = pivot[0]["pivot_id"]
        return out
