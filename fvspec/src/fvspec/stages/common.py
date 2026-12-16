"""Attempt lifecycle, validation bookkeeping and publication shared by stages.

Every stage worker is a ``compute(run, attempt) -> (artifacts, validation)``
function. :func:`run_attempt` claims a private attempt, records execution,
calls ``compute``, refuses to publish a failed validation, and publishes
``validation.json`` then ``results.toml`` under an exclusive claim.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from slat.toml_config import dump_toml

from ..errors import (
    FrozenRunChanged,
    FvspecError,
    ImplementationChanged,
    PublicationConflict,
    RunStateError,
    ValidationFailed,
)
from ..identity import (
    code_identity,
    code_summary,
    compare_code,
    digest_value,
    environment_identity,
    file_digest,
    strip_private,
)
from ..paths import AttemptPaths
from ..publish import atomic_write, claim_file, dumps_json, publish_new
from ..runs import RunHandle

REL_TOL = 5e-12
"""Relative tolerance (to the largest magnitude) for recomputed quantities."""

RESULTS_KIND = "fvspec.run-results"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS")

Compute = Callable[[RunHandle, AttemptPaths], tuple[list[dict], dict[str, Any]]]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (complex, np.complexfloating)):
        return {"re": _clean(float(value.real)), "im": _clean(float(value.imag))}
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else None
    return value


class _Checks:
    def __init__(self):
        self.items: dict[str, dict[str, Any]] = {}

    def close(self, name: str, measured, expected, *, tol: float = REL_TOL) -> None:
        measured, expected = np.asarray(measured), np.asarray(expected)
        if measured.shape != expected.shape:
            self.items[name] = {"passed": False, "reason": f"shape {measured.shape} != "
                                                          f"{expected.shape}"}
            return
        residual = float(np.max(np.abs(measured - expected))) if measured.size else 0.0
        scale = max(float(np.max(np.abs(expected))) if expected.size else 0.0,
                    np.finfo(float).tiny)
        finite = bool(np.all(np.isfinite(measured)))
        relative = residual / scale
        self.items[name] = {"max_absolute_error": residual, "relative_to_largest_value": relative,
                            "tolerance": tol, "finite": finite,
                            "passed": bool(finite and relative <= tol)}

    def exact(self, name: str, measured, expected) -> None:
        measured, expected = np.asarray(measured), np.asarray(expected)
        same = measured.shape == expected.shape and bool(np.array_equal(measured, expected))
        entry: dict[str, Any] = {"tolerance": "exact", "passed": same}
        numeric = all(np.issubdtype(x.dtype, np.number) for x in (measured, expected))
        if measured.shape == expected.shape and measured.size and numeric:
            entry["max_absolute_error"] = float(np.max(np.abs(measured - expected)))
        self.items[name] = entry

    def equal(self, name: str, measured, expected) -> None:
        self.items[name] = {"passed": measured == expected, "measured": _clean(measured),
                            "expected": _clean(expected)}

    @property
    def passed(self) -> bool:
        return all(item["passed"] for item in self.items.values())

    def failures(self) -> list[str]:
        return [name for name, item in self.items.items() if not item["passed"]]


def execution_record(run: RunHandle, attempt: AttemptPaths, profile, argv) -> dict[str, Any]:
    slurm = {k[len("SLURM_"):].lower(): v for k, v in os.environ.items()
             if k in ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK",
                      "SLURM_JOB_NODELIST", "SLURM_STEP_ID", "SLURM_SUBMIT_DIR", "SLURM_MEM_PER_NODE")}
    return {
        "schema_version": 1, "run_id": run.run_id, "attempt_id": attempt.id,
        "run_digest": run.manifest_digest, "executor": "local",
        "profile": None if profile is None else profile,
        "command": list(argv if argv is not None else sys.argv), "cwd": os.getcwd(),
        "host": platform.node(), "pid": os.getpid(), "started": _now(), "ended": None,
        "scheduler": {"kind": "slurm", **slurm} if slurm else None,
        "threads": {k: os.environ.get(k) for k in THREAD_VARS},
        "status": "running",
    }


def _input_keys(entries: list[dict[str, Any]]) -> list[str]:
    roles = [e["role"] for e in entries]
    return [e["role"] if roles.count(e["role"]) == 1 else f"{e['role']}:{e['name']}"
            for e in entries]


def _record_value(record: dict[str, Any], key: str) -> Any:
    identity = record.get("identity") or {}
    return record.get(key, identity.get(key))


def verify_frozen(run: RunHandle) -> dict[str, Any]:
    """Re-check a frozen run before any numerical read; return the scoped record.

    Checks the resolved config bytes, the spec hash and stage, the frozen input
    records against the manifest, every pinned input file (digest, HDF5 group,
    ordered sample IDs) and every upstream run the inputs name (published,
    validated, same artifact digests). A historical manifest that did not hash
    ``inputs.json`` is reported as not recorded, never as a passed check.
    """
    from ..resolve import INPUT_SCHEMA, _read_sample_ids

    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, passed: bool, **detail) -> None:
        checks[name] = {"passed": bool(passed), **detail}

    manifest = run.manifest
    config = file_digest(run.paths.resolved)
    check("config_digest", config == manifest["config"]["sha256"],
          **({} if config == manifest["config"]["sha256"] else {"measured": config}))
    try:
        # The config digest pins resolved.toml's bytes; TOML cannot hold the science's
        # None values, so the spec hash is compared as recorded, not recomputed.
        resolved = run.resolved()
        check("spec_hash", resolved["spec"]["hash"] == manifest["spec"]["hash"])
        check("science_stage", resolved["science"].get("stage") == manifest["stage"])
    except Exception as exc:  # noqa: BLE001 - a malformed frozen config is a failed check
        check("spec_hash", False, error=f"{type(exc).__name__}: {exc}")
    pinned = manifest.get("inputs_record")
    if pinned is None:
        checks["inputs_record_digest"] = {"passed": True,
                                          "status": "not-recorded (historical manifest)"}
    else:
        check("inputs_record_digest", file_digest(run.paths.inputs) == pinned["sha256"])
    try:
        records = run.inputs().get("inputs", [])
    except Exception as exc:  # noqa: BLE001
        records = []
        check("inputs_record_readable", False, error=f"{type(exc).__name__}: {exc}")
    entries = manifest["inputs"]
    check("inputs_record_count", len(records) == len(entries))
    for key, entry, record in zip(_input_keys(entries), entries,
                                  records + [None] * len(entries), strict=False):
        if record is not None:
            same = (record.get("role") == entry["role"] and record.get("name") == entry["name"]
                    and _record_value(record, "sha256") == entry["sha256"]
                    and record.get("identity_digest") == entry["identity_digest"]
                    and ("group" not in entry
                         or _record_value(record, "group") == entry["group"]))
            if record.get("identity") is not None and "kind" in record["identity"]:
                same = same and digest_value({"schema": INPUT_SCHEMA, **record["identity"]}) \
                    == entry["identity_digest"]
                ids = record["identity"].get("sample_ids")
                same = same and (ids or {}).get("sha256") == entry.get("sample_ids_sha256")
            check(f"input_record:{key}", same)
        path = Path(entry["locator"])
        digest = file_digest(path) if path.is_file() else None
        check(f"input_digest:{key}", digest == entry["sha256"], locator=str(path),
              **({} if digest == entry["sha256"] else {"measured": digest}))
        if digest is None:
            continue
        present = True
        if entry.get("group"):
            import h5py

            try:
                with h5py.File(path, "r") as handle:
                    present = entry["group"] in handle
            except OSError:
                present = False
            check(f"input_group:{key}", present, group=entry["group"])
        identity = (record or {}).get("identity") or {}
        if identity.get("sample_ids") is not None and present:
            ids = _read_sample_ids(path, entry["group"])
            check(f"input_sample_ids:{key}", ids is not None
                  and digest_value(ids) == entry.get("sample_ids_sha256")
                  == identity["sample_ids"]["sha256"])
        for kind, artifact in (entry.get("artifacts") or {}).items():
            a_path = Path(artifact["path"])
            check(f"input_digest:{key}:{kind}",
                  a_path.is_file() and file_digest(a_path) == artifact["sha256"])
        if entry.get("run_id"):
            _check_dependency(run, key, entry, check)
        if entry["role"] == "reuse":
            _check_reuse_pins(run, key, entry, check)
    failed = [name for name, item in checks.items() if not item["passed"]]
    return {"scope": "frozen config, input records, input files and upstream runs before compute",
            "checked": _now(), "passed": not failed, "failed": failed, "checks": checks}


def _check_reuse_pins(run: RunHandle, key: str, entry: dict[str, Any], check) -> None:
    """A reuse source's frozen config and preset must be the ones planned against."""
    if "config_sha256" not in entry:
        check(f"reuse_pins:{key}", False, status="not pinned (historical plan): re-plan the scan")
        return
    try:
        source = run.project.run(entry["run_id"])
        config = file_digest(source.paths.resolved)
        preset = digest_value(source.resolved()["science"]["preset"])
    except (FvspecError, OSError) as exc:
        check(f"reuse_config:{key}", False, error=str(exc))
        return
    check(f"reuse_config:{key}", config == entry["config_sha256"], run_id=entry["run_id"])
    check(f"reuse_preset:{key}", preset == entry["preset_sha256"], run_id=entry["run_id"])


def _check_dependency(run: RunHandle, key: str, entry: dict[str, Any], check) -> None:
    try:
        upstream = run.project.run(entry["run_id"])
        published = upstream.is_published and upstream.run_id == entry["run_id"]
    except FvspecError as exc:
        check(f"upstream:{key}", False, error=str(exc))
        return
    if not published or not upstream.results["validation"]["passed"]:
        check(f"upstream:{key}", False, run_id=entry["run_id"], reason="not published and valid")
        return
    if entry.get("artifacts"):
        pins = {kind: a["sha256"] for kind, a in entry["artifacts"].items()}
    else:
        pins = {entry["artifact"]: entry["sha256"]}
    try:
        current = {kind: upstream.artifact(kind)["sha256"] for kind in pins}
    except FvspecError as exc:
        check(f"upstream:{key}", False, error=str(exc))
        return
    check(f"upstream:{key}", current == pins, run_id=entry["run_id"])


def check_implementation(run: RunHandle, accept_code_change: str | None) -> dict[str, Any]:
    """Compare the executing implementation with the one the run was planned with.

    fvspec/slat commits, dirty state and diff digests, the Python version and key
    package versions are scientific: a difference stops the attempt unless
    ``accept_code_change`` gives the reason, which is then recorded. Module
    paths and branch names only locate the same code and are recorded as
    informational, like the host and scheduler in the execution record.
    """
    code = code_identity()
    current = code_summary(code)
    scientific, informational = compare_code(run.manifest["code"], current)
    record: dict[str, Any] = {
        "planned": run.manifest["code"], "executing": current,
        "matches_plan": not scientific, "scientific_differences": scientific,
        "informational_differences": informational,
    }
    if scientific:
        reason = (accept_code_change or "").strip()
        if not reason:
            record["accepted_change"] = None
            return {"record": record, "code": code, "error": (
                f"run {run.run_id} was planned with a different implementation "
                f"({', '.join(scientific)}); plan a new run, or pass an explicit "
                f"compatibility decision (--accept-code-change REASON)")}
        record["accepted_change"] = reason
    return {"record": record, "code": code, "error": None}


def run_attempt(run: RunHandle, stage: str, compute: Compute, *,
                profile: dict[str, Any] | None = None, argv: list[str] | None = None,
                before_publish: Callable[[AttemptPaths], None] | None = None,
                accept_code_change: str | None = None) -> dict[str, Any]:
    """Run one new attempt of a frozen ``stage`` run; return its outcome record."""
    manifest = run.manifest
    if manifest["stage"] != stage:
        raise RunStateError(f"run {run.run_id} is a {manifest['stage']!r} run, not {stage!r}")
    if run.is_published:
        raise RunStateError(f"run {run.run_id} is already published by "
                            f"{run.results['attempt_id']}; plan a new run to repeat it")
    attempt = run.new_attempt()
    execution = execution_record(run, attempt, profile, argv)
    atomic_write(attempt.execution, dumps_json(execution))
    outcome: dict[str, Any] = {"schema_version": 1, "run_id": run.run_id,
                               "attempt_id": attempt.id, "status": "failed", "published": False}
    try:
        execution["verification"] = verify_frozen(run)
        if not execution["verification"]["passed"]:
            raise FrozenRunChanged(f"run {run.run_id} changed after planning; nothing computed: "
                                   f"{execution['verification']['failed']}")
        implementation = check_implementation(run, accept_code_change)
        execution["implementation"] = implementation["record"]
        execution["code"] = strip_private(implementation["code"])
        execution["environment"] = environment_identity()
        atomic_write(attempt.execution, dumps_json(execution))
        if implementation["error"]:
            raise ImplementationChanged(implementation["error"])
        if run.paths.publication_claim.exists() or run.is_published:
            raise _claim_conflict(run)  # found before any compute
        artifacts, validation = compute(run, attempt)
        atomic_write(attempt.validation, dumps_json(validation))
        if not validation["passed"]:
            raise ValidationFailed(f"run {run.run_id} {attempt.id}: validation failed: "
                                   f"{validation['failed']}")
        if before_publish is not None:
            before_publish(attempt)
        publish(run, attempt, artifacts, validation, implementation=implementation["record"])
        outcome.update(status="published", published=True)
    except PublicationConflict as exc:
        outcome.update(status="publication-conflict", error=str(exc))
        raise
    except ValidationFailed as exc:
        outcome.update(status="validation-failed", error=str(exc))
        raise
    except FrozenRunChanged as exc:
        outcome.update(status="verification-failed", error=str(exc))
        raise
    except ImplementationChanged as exc:
        outcome.update(status="implementation-changed", error=str(exc))
        raise
    except BaseException as exc:
        outcome.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc())
        raise
    finally:
        outcome["finished"] = _now()
        atomic_write(attempt.outcome, dumps_json(outcome))
        execution.update(ended=outcome["finished"], status=outcome["status"])
        atomic_write(attempt.execution, dumps_json(execution))
    return outcome


def _claim_content(attempt: AttemptPaths) -> str:
    job = os.environ.get("SLURM_JOB_ID")
    return dumps_json({"attempt_id": attempt.id, "host": platform.node(), "pid": os.getpid(),
                       "job_id": job, "claimed": _now()})


def read_claim(path: Path) -> dict[str, Any]:
    """A publication claim: JSON since step 2, a bare attempt ID before."""
    text = path.read_text().strip()
    try:
        claim = json.loads(text)
        if isinstance(claim, dict) and "attempt_id" in claim:
            return claim
    except json.JSONDecodeError:
        pass
    return {"attempt_id": text, "format": "legacy (attempt ID only)"}


RECOVERY = ("if that writer has stopped (check its job with sacct and its host/pid), release the "
            "claim with `fvspec publication RUN --release ATTEMPT --writer-stopped EVIDENCE`; a "
            "claim is never reclaimed by age")


def publication_status(run: RunHandle) -> dict[str, Any]:
    """Who holds or completed this run's publication, for diagnosis and recovery."""
    out: dict[str, Any] = {"run_id": run.run_id}
    claim_path = run.paths.publication_claim
    claim = read_claim(claim_path) if claim_path.exists() else None
    if run.is_published:
        out.update(state="published", published_by=run.results["attempt_id"])
        if claim is not None:
            out["claim"] = claim
        return out
    if claim is None:
        out["state"] = "unclaimed"
        return out
    attempt = run.paths.attempt(claim["attempt_id"])
    execution = json.loads(attempt.execution.read_text()) if attempt.execution.is_file() else {}
    outcome = json.loads(attempt.outcome.read_text()) if attempt.outcome.is_file() else None
    out.update(state="claimed-unpublished", claim=claim, owner={
        "attempt_id": claim["attempt_id"],
        "outcome": None if outcome is None else outcome.get("status"),
        "host": claim.get("host", execution.get("host")),
        "pid": claim.get("pid", execution.get("pid")),
        "job_id": claim.get("job_id") or (execution.get("scheduler") or {}).get("job_id"),
        "started": execution.get("started"),
        "claimed": claim.get("claimed"),
    }, recovery=RECOVERY)
    return out


def _claim_conflict(run: RunHandle) -> PublicationConflict:
    status = publication_status(run)
    if status["state"] == "published":
        return PublicationConflict(f"run {run.run_id} is already published by "
                                   f"{status['published_by']}")
    owner = status["owner"]
    return PublicationConflict(
        f"run {run.run_id}: publication claimed by {owner['attempt_id']} (outcome: "
        f"{owner['outcome'] or 'none recorded: running or killed'}, host {owner['host']}, "
        f"pid {owner['pid']}, job {owner['job_id']}) and not published; {RECOVERY}")


def release_claim(run: RunHandle, attempt_id: str, *, writer_stopped: str) -> Path:
    """Remove an abandoned claim after the caller confirms its writer has stopped.

    Refuses a published run, a claim held by another attempt and a blank
    confirmation. The claim and the confirmation are kept in the owner
    attempt's ``released-claim.json``.
    """
    from ..publish import publish_new

    status = publication_status(run)
    if status["state"] == "published":
        raise RunStateError(f"run {run.run_id} is published by {status['published_by']}; there is "
                            f"no abandoned claim to release")
    if status["state"] == "unclaimed":
        raise RunStateError(f"run {run.run_id} has no publication claim")
    owner = status["claim"]["attempt_id"]
    if owner != attempt_id:
        raise RunStateError(f"run {run.run_id}: the claim is owned by {owner}, not {attempt_id}")
    if not writer_stopped.strip():
        raise RunStateError("confirm that the claiming writer has stopped (job state, host and "
                            "pid) with --writer-stopped EVIDENCE")
    record = run.paths.attempt(owner).root / "released-claim.json"
    publish_new(record, dumps_json({"run_id": run.run_id, "claim": status["claim"],
                                    "owner": status["owner"], "writer_stopped": writer_stopped,
                                    "released": _now(), "released_by": {
                                        "host": platform.node(), "pid": os.getpid(),
                                        "job_id": os.environ.get("SLURM_JOB_ID")}}))
    run.paths.publication_claim.unlink()
    return record


def publish(run: RunHandle, attempt: AttemptPaths, artifacts: list[dict],
            validation: dict[str, Any], *,
            implementation: dict[str, Any] | None = None) -> None:
    """Claim, publish ``validation.json``, then ``results.toml`` (no clobber)."""
    if run.paths.results.exists():
        raise PublicationConflict(f"run {run.run_id} is already published")
    if not claim_file(run.paths.publication_claim, _claim_content(attempt)):
        raise _claim_conflict(run)
    text = attempt.validation.read_bytes()
    atomic_write(run.paths.validation, text)
    results = {
        "schema_version": 1, "kind": RESULTS_KIND, "run_id": run.run_id, "stage": run.manifest["stage"],
        "attempt_id": attempt.id, "published": _now(),
        "manifest_sha256": run.manifest_digest,
        "spec_hash": run.manifest["spec"]["hash"],
        "config_sha256": run.manifest["config"]["sha256"],
        "validation": {"path": "validation.json", "sha256": file_digest(run.paths.validation),
                       "passed": bool(validation["passed"]),
                       "attempt_copy": attempt.validation.relative_to(run.paths.root).as_posix()},
        "artifacts": artifacts,
    }
    if implementation is not None:
        results["implementation"] = {
            k: implementation[k] for k in ("matches_plan", "scientific_differences",
                                           "informational_differences")}
        if implementation.get("accepted_change"):
            results["implementation"]["accepted_change"] = implementation["accepted_change"]
    try:
        publish_new(run.paths.results, dump_toml(results))
    except FileExistsError as exc:  # pragma: no cover - the claim makes this unreachable
        raise PublicationConflict(f"run {run.run_id}: results.toml appeared concurrently") from exc


def validate_common(run: RunHandle) -> tuple[dict[str, Any], Callable[..., None]]:
    """Checks every published run shares: manifest, config, validation, artifact digests."""
    report: dict[str, Any] = {"run_id": run.run_id, "stage": None, "checks": {}}
    c = report["checks"]

    def check(name, passed, **detail):
        c[name] = {"passed": bool(passed), **detail}

    try:
        manifest, results = run.manifest, run.results
    except FvspecError as exc:
        check("published", False, error=str(exc))
        return report, check
    report["stage"] = manifest["stage"]
    check("manifest_digest", results["manifest_sha256"] == run.manifest_digest)
    check("config_digest", file_digest(run.paths.resolved) == manifest["config"]["sha256"])
    check("validation_digest", file_digest(run.paths.validation) == results["validation"]["sha256"])
    stored = json.loads(run.paths.validation.read_text())
    check("stored_validation_passed", stored.get("passed") is True and results["validation"]["passed"],
          failed=stored.get("failed"))
    for a in results["artifacts"]:
        path = run.paths.root / a["path"]
        ok = path.is_file() and file_digest(path) == a["sha256"]
        check(f"artifact_digest:{a['kind']}", ok, path=a["path"])
    return report, check


def finish_report(run: RunHandle, report: dict[str, Any]) -> dict[str, Any]:
    if run.is_published:
        report["identities"] = run.identities()
    report["passed"] = bool(report["checks"]) and all(v["passed"] for v in report["checks"].values())
    return report
