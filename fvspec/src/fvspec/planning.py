"""Freeze resolved requests into run directories.

The run directory is claimed with exclusive creation. Request, resolved
config, input identities, environment and an authored-source snapshot are
written first; ``manifest.toml`` is published last and without clobbering, so
a directory without a manifest is an incomplete plan that no worker accepts.
"""

from __future__ import annotations

import secrets
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from slat.toml_config import dump_toml

from .errors import FvspecError
from .identity import (
    code_identity,
    digest_bytes,
    digest_value,
    environment_identity,
    strip_private,
)
from .publish import atomic_write, claim_dir, dumps_json, publish_new
from .resolve import ResolvedRotate, resolve_rotate
from .runs import RunHandle

STAGES = ("rotate",)
MANIFEST_KIND = "fvspec.run-manifest"


def utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds").replace("+00:00", "Z")


def _new_run_id(stage: str, spec_hash: str, moment: datetime) -> str:
    stamp = moment.strftime("%Y%m%dT%H%M%SZ")
    return f"{stage}-{stamp}-{spec_hash.split(':', 1)[1][:8]}-{secrets.token_hex(3)}"


def _snapshot_sources(project, resolved: ResolvedRotate, source_dir: Path) -> dict[str, str]:
    digests = {}
    files = [project.paths.project_file, *resolved.sources]
    for path in dict.fromkeys(Path(p).resolve() for p in files):
        rel = project.paths.relative(path)
        dest = source_dir / (rel if not Path(rel).is_absolute() else f"external/{path.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        dest.write_bytes(data)
        digests[rel] = digest_bytes(data)
    return digests


def _code_summary(code: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"python": code["python"]}
    for label in ("fvspec", "slat"):
        git = code[label]["git"] or {}
        out[label] = {"module_path": code[label]["module_path"], "commit": git.get("commit", ""),
                      "branch": git.get("branch", ""), "dirty": bool(git.get("dirty")),
                      **({"diff_sha256": git["diff_sha256"]} if git.get("diff_sha256") else {})}
    out["packages"] = {k: v for k, v in code["packages"].items() if v is not None}
    return out


def freeze_rotate(project, resolved: ResolvedRotate, *, label: str | None = None,
                  request: dict[str, Any] | None = None) -> RunHandle:
    paths = project.paths
    paths.runs.mkdir(parents=True, exist_ok=True)
    created = utc_now()
    run_id = _new_run_id("rotate", resolved.spec_hash, created)
    run_paths = paths.run(run_id)
    claim_dir(run_paths.root)

    run_paths.source.mkdir()
    sources = _snapshot_sources(project, resolved, run_paths.source)
    code = code_identity()
    for name in ("fvspec", "slat"):
        git = code[name]["git"]
        if git and git.get("_diff"):
            (run_paths.source / f"{name}.diff").write_text(git["_diff"])
    environment = {"code": strip_private(code), "environment": environment_identity()}
    atomic_write(run_paths.environment, dumps_json(environment))

    request_doc = {"schema_version": 1, "stage": "rotate", "through": "rotate",
                   "spec": paths.relative(resolved.spec_path), "created": _iso(created),
                   "argv": list((request or {}).get("argv", sys.argv))}
    if label:
        request_doc["label"] = label
    atomic_write(run_paths.request, dump_toml(request_doc))

    resolved_doc = {"schema_version": 1,
                    "spec": {"name": resolved.spec.name,
                             "file": paths.relative(resolved.spec_path),
                             "hash": resolved.spec_hash},
                    "science": resolved.science}
    resolved_text = dump_toml(resolved_doc)
    atomic_write(run_paths.resolved, resolved_text)
    atomic_write(run_paths.inputs, dumps_json({
        "schema_version": 1, "inputs": [i.record() for i in resolved.inputs],
        "coverage": resolved.coverage}))

    ops = resolved.science["basis"]["operators"]
    manifest = {
        "schema_version": 1,
        "kind": MANIFEST_KIND,
        "run_id": run_id,
        "stage": "rotate",
        "created": _iso(created),
        "project": project.name,
        "spec": {"name": resolved.spec.name, "file": paths.relative(resolved.spec_path),
                 "hash": resolved.spec_hash},
        "config": {"file": "resolved.toml", "sha256": digest_bytes(resolved_text.encode())},
        "basis": {"name": resolved.science["basis"]["name"], "count": len(ops),
                  "operators_sha256": digest_value(ops)},
        "times": resolved.science["times"],
        "inputs": [{
            "role": i.role, "name": i.spec.name, "locator": str(i.file), "group": i.spec.group,
            "sha256": i.identity["sha256"], "identity_digest": i.digest,
            "verification": i.locator["verification"], "data": i.spec.data,
            **({"sample_ids_sha256": i.identity["sample_ids"]["sha256"],
                "sample_ids_count": i.identity["sample_ids"]["count"]}
               if i.identity["sample_ids"] else {}),
        } for i in resolved.inputs],
        "code": _code_summary(code),
        "environment": {"file": "environment.json",
                        "sha256": digest_bytes(run_paths.environment.read_bytes())},
        "sources": sources,
    }
    if label:
        manifest["label"] = label
    publish_new(run_paths.manifest, dump_toml(manifest))
    return RunHandle(project, run_id)


def plan(project, spec: str, *, through: str = "rotate", label: str | None = None,
         request: dict[str, Any] | None = None) -> list[RunHandle]:
    if through not in STAGES:
        raise FvspecError(f"--through {through!r} is not implemented; available: {', '.join(STAGES)}")
    if label is not None:
        for run in project.runs():
            if run.label == label:
                raise FvspecError(f"label {label!r} is already used by run {run.run_id}")
    resolved = resolve_rotate(project, spec)
    return [freeze_rotate(project, resolved, label=label, request=request)]


def plan_document(project, spec: str, through: str, runs: list[RunHandle]) -> dict[str, Any]:
    return {"schema": "fvspec.plan/1", "created": _iso(utc_now()), "project": project.name,
            "spec": spec, "through": through,
            "runs": [{"stage": run.stage, "run_id": run.run_id, "depends_on": [],
                      "spec_hash": run.manifest["spec"]["hash"]} for run in runs]}
