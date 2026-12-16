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
from typing import Any

import numpy as np
from slat.toml_config import dump_toml

from ..errors import FvspecError, PublicationConflict, RunStateError, ValidationFailed
from ..identity import file_digest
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


def run_attempt(run: RunHandle, stage: str, compute: Compute, *,
                profile: dict[str, Any] | None = None, argv: list[str] | None = None,
                before_publish: Callable[[AttemptPaths], None] | None = None) -> dict[str, Any]:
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
        artifacts, validation = compute(run, attempt)
        atomic_write(attempt.validation, dumps_json(validation))
        if not validation["passed"]:
            raise ValidationFailed(f"run {run.run_id} {attempt.id}: validation failed: "
                                   f"{validation['failed']}")
        if before_publish is not None:
            before_publish(attempt)
        publish(run, attempt, artifacts, validation)
        outcome.update(status="published", published=True)
    except PublicationConflict as exc:
        outcome.update(status="publication-conflict", error=str(exc))
        raise
    except ValidationFailed as exc:
        outcome.update(status="validation-failed", error=str(exc))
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


def publish(run: RunHandle, attempt: AttemptPaths, artifacts: list[dict],
             validation: dict[str, Any]) -> None:
    """Claim, publish ``validation.json``, then ``results.toml`` (no clobber)."""
    if run.paths.results.exists():
        raise PublicationConflict(f"run {run.run_id} is already published")
    if not claim_file(run.paths.publication_claim, attempt.id + "\n"):
        owner = run.paths.publication_claim.read_text().strip()
        raise PublicationConflict(f"run {run.run_id}: publication claimed by {owner}")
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
