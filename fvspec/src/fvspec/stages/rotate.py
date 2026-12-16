"""The rotate stage worker.

``execute(run)`` reads only the frozen run directory and its pinned inputs. It
claims a new private attempt, re-verifies every input identity, assembles the
matrix in the pinned basis order, resamples the bins, builds the fixed
full-sample pivot, rotates, writes the pivot and rotated HDF5 with the slat
writers, validates the closed files, and only then publishes ``validation.json``
and ``results.toml`` (the publication marker). A failed or interrupted attempt
stays inspectable and publishes nothing; a retry is a new attempt.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import traceback
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from slat.toml_config import dump_toml

from ..errors import (
    FvspecError,
    InputIdentityError,
    PublicationConflict,
    RunStateError,
    ValidationFailed,
)
from ..identity import code_identity, digest_value, file_digest, strip_private
from ..paths import AttemptPaths
from ..publish import atomic_write, claim_file, dumps_json, publish_new
from ..runs import RunHandle

REL_TOL = 5e-12
"""Relative tolerance (to the largest magnitude) for recomputed quantities."""

RESULTS_KIND = "fvspec.run-results"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS")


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
        if measured.shape == expected.shape and measured.size:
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


# ---------------------------------------------------------------------------
# Input verification and assembly
# ---------------------------------------------------------------------------


def _verify_input(entry: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Re-derive the frozen identity of one input before reading samples."""
    from ..resolve import _read_sample_ids

    path = Path(entry["locator"])
    if not path.is_file():
        raise InputIdentityError(f"input {entry['name']!r}: {path} not found")
    digest = file_digest(path)
    if digest != entry["sha256"]:
        raise InputIdentityError(f"input {entry['name']!r}: {path} digest {digest} differs from "
                                 f"frozen {entry['sha256']}")
    out = {"name": entry["name"], "role": entry["role"], "locator": str(path),
           "sha256": digest, "verified": "content-digest-at-execution"}
    ids_record = record["identity"]["sample_ids"]
    if ids_record is not None:
        ids = _read_sample_ids(path, entry["group"])
        if ids is None or digest_value(ids) != ids_record["sha256"]:
            raise InputIdentityError(f"input {entry['name']!r}: sample-ID order differs from frozen")
        out["sample_ids"] = ids
    return out


def _assemble(entry, science, *, sampling_info=None, key_form=None):
    from slat.correlators import parse_operator
    from slat.io import SigmondLoader

    index = SigmondLoader(entry["locator"], group=entry["group"]).correlators
    ops = [parse_operator(op) for op in science["basis"]["operators"]]
    return index, index.matrix(ops, science["times"], hermitian=True, subtract_vev=False,
                               key_form=key_form, sampling_info=sampling_info)


def _check_matrix(matrix, science, checks: _Checks, label: str, *, slots: int) -> None:
    checks.equal(f"{label}_operator_order", [str(op) for op in matrix.operators],
                 science["basis"]["operators"])
    checks.equal(f"{label}_times", [int(t) for t in matrix.times], science["times"])
    n = len(science["basis"]["operators"])
    checks.equal(f"{label}_shape", list(matrix.values.data.shape),
                 [len(science["times"]), n, n, slots])
    ens = matrix.values.ensemble_info
    checks.equal(f"{label}_ensemble", [str(ens.name), ens.spatial_extent, ens.temporal_extent,
                                       ens.num_bins],
                 [science["ensemble"]["id"], science["ensemble"]["L"], science["ensemble"]["T"],
                  science["ensemble"]["num_bins"]])


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _execution_record(run: RunHandle, attempt: AttemptPaths, profile, argv) -> dict[str, Any]:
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


def execute(run: RunHandle, *, profile: dict[str, Any] | None = None,
            argv: list[str] | None = None,
            before_publish: Callable[[AttemptPaths], None] | None = None) -> dict[str, Any]:
    """Run one new attempt of a frozen rotate run; return its outcome record."""
    manifest = run.manifest
    if manifest["stage"] != "rotate":
        raise RunStateError(f"run {run.run_id} is a {manifest['stage']!r} run")
    if run.is_published:
        raise RunStateError(f"run {run.run_id} is already published by "
                            f"{run.results['attempt_id']}; plan a new run to repeat it")
    attempt = run.new_attempt()
    execution = _execution_record(run, attempt, profile, argv)
    atomic_write(attempt.execution, dumps_json(execution))
    outcome: dict[str, Any] = {"schema_version": 1, "run_id": run.run_id,
                               "attempt_id": attempt.id, "status": "failed", "published": False}
    try:
        artifacts, validation = _compute(run, attempt)
        atomic_write(attempt.validation, dumps_json(validation))
        if not validation["passed"]:
            raise ValidationFailed(f"run {run.run_id} {attempt.id}: validation failed: "
                                   f"{validation['failed']}")
        if before_publish is not None:
            before_publish(attempt)
        _publish(run, attempt, artifacts, validation)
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


def _compute(run: RunHandle, attempt: AttemptPaths) -> tuple[list[dict], dict[str, Any]]:
    from slat.correlators import PivotWarning, SinglePivot
    from slat.io import SigmondLoader
    from slat.sampling import SamplingInfo

    manifest = run.manifest
    science = run.resolved()["science"]
    records = {r["role"]: r for r in run.inputs()["inputs"]}
    entries = {e["role"]: e for e in manifest["inputs"]}
    checks = _Checks()
    verified = [_verify_input(entries[role], records[role]) for role in entries]
    main = entries["correlators"]
    sample_ids = verified[0].get("sample_ids")
    key_form = science["assembly"].get("key_form")
    rot = science["rotation"]
    ens_n = science["ensemble"]["num_bins"]

    bins = None
    if main["data"] == "bins":
        index, bins = _assemble(main, science, key_form=key_form)
        _check_matrix(bins, science, checks, "bins", slots=ens_n)
        plan = SamplingInfo.jackknife_for(index.ensemble_info)
        matrix = index.matrix(bins.operators, science["times"], hermitian=True,
                              subtract_vev=False, key_form=key_form, sampling_info=plan)
    else:
        index, matrix = _assemble(main, science, key_form=key_form)
        plan = matrix.sampling_info
    expected_plan = science["sampling"]
    checks.equal("sampling_plan", [plan.method, plan.num_resamplings],
                 [expected_plan["method"], expected_plan["num_resamplings"]])
    _check_matrix(matrix, science, checks, "samplings", slots=ens_n + 1)
    data = matrix.values.data
    checks.exact("full_sample_in_slot_0", np.asarray(matrix.values.full_sample_value), data[..., 0])
    if bins is not None:
        x = bins.values.data
        checks.close("full_sample_vs_bin_mean", data[..., 0], x.mean(axis=-1))
        checks.close("replicas_vs_direct_delete_one",
                     data[..., 1:], (x.sum(axis=-1, keepdims=True) - x) / (x.shape[-1] - 1))
    if "sampling-reference" in entries:
        ref_entry = entries["sampling-reference"]
        _, reference = _assemble(ref_entry, science)
        _check_matrix(reference, science, checks, "reference", slots=ens_n + 1)
        checks.close("jackknife_vs_reference_all_replicas", data, reference.values.data)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PivotWarning)
        pivot = SinglePivot.from_matrix(
            matrix, norm_time=rot["norm_time"], metric_time=rot["metric_time"],
            diagonalize_time=rot["diagonalize_time"], min_inv_condition=rot["min_inv_condition"],
            negative_eigenvalue_alarm=rot["negative_eigenvalue_alarm"],
            numeric_type=rot["numeric_type"], name=rot["rotated_name"])
    pivot_warnings = [str(w.message) for w in caught]
    rotated = pivot.rotate(matrix)
    rotated_bins = pivot.rotate(bins) if rot["write_rotated_bins"] and bins is not None else None

    art = attempt.artifacts
    pivot_file, rotated_file = art / "pivot.hdf5", art / "rotated_samplings.hdf5"
    pivot.write(pivot_file, group="pivot", mode="w")
    rotated.write(rotated_file, group="rotated", upper_triangle_only=rot["upper_triangle_only"])
    bins_file = None
    if rotated_bins is not None:
        bins_file = art / "rotated_bins.hdf5"
        rotated_bins.write(bins_file, group="rotated", upper_triangle_only=rot["upper_triangle_only"])
    summary_file = art / "pivot_summary.json"
    summary_file.write_text(json.dumps(_clean(pivot.summary()), indent=2) + "\n")
    order_file = art / "replicas.json"
    order_file.write_text(json.dumps({
        "full_sample_slot": 0,
        "replica_slots": "slot k (1..N) deletes bin k-1 in input order",
        "sample_ids": sample_ids,
        "sample_ids_sha256": None if sample_ids is None else digest_value(sample_ids),
    }, indent=2) + "\n")

    # -- validation on closed files ------------------------------------------
    restored = SinglePivot.read(pivot_file, group="pivot")
    checks.exact("pivot_roundtrip_transformation", restored.transformation, pivot.transformation)
    checks.equal("pivot_roundtrip_identifier", restored.identifier, pivot.identifier)
    T = restored.transformation
    direct = np.einsum("ia,tijs,jb->tabs", T.conj(), data, T, optimize=True)
    checks.close("rotation_vs_independent_contraction", rotated.values.data, direct)
    central = np.asarray(matrix.values.full_sample_value)
    times = list(matrix.times)
    t0, td = times.index(rot["metric_time"]), times.index(rot["diagonalize_time"])
    checks.close("metric_identity", T.conj().T @ central[t0] @ T, np.eye(pivot.gevp.rank),
                 tol=1e-12)
    checks.close("diagonalization", T.conj().T @ central[td] @ T,
                 np.diag(pivot.gevp.eigenvalues), tol=1e-12)
    loaded = SigmondLoader(str(rotated_file), group="rotated").correlators.matrix(rotated.operators)
    checks.exact("rotated_samplings_roundtrip", loaded.values.data, rotated.values.data)
    checks.equal("rotated_samplings_bindings", {k: (b.pivot_id, b.index)
                                                for k, b in loaded.bindings.items()},
                 {op.coordinate: (pivot.identifier, i)
                  for i, op in enumerate(pivot.rotated_operators)})
    checks.equal("rotated_sampling_plan", [loaded.sampling_info.method,
                                           loaded.sampling_info.num_resamplings],
                 [plan.method, plan.num_resamplings])
    if rotated_bins is not None:
        loaded_bins = SigmondLoader(str(bins_file), group="rotated").correlators.matrix(
            rotated_bins.operators)
        checks.exact("rotated_bins_roundtrip", loaded_bins.values.data, rotated_bins.values.data)
        checks.equal("rotated_bins_bindings",
                     {k: (b.pivot_id, b.index) for k, b in loaded_bins.bindings.items()},
                     {k: (b.pivot_id, b.index) for k, b in loaded.bindings.items()})
        rb = rotated_bins.values.data
        checks.close("rotated_bins_mean_vs_full_sample", rb.mean(axis=-1), rotated.values.data[..., 0])
        checks.close("rotated_bins_delete_one_vs_replicas",
                     (rb.sum(axis=-1, keepdims=True) - rb) / (rb.shape[-1] - 1),
                     rotated.values.data[..., 1:])

    upstream = [e["identity_digest"] for e in manifest["inputs"]]
    rotated_ops = [str(op) for op in pivot.rotated_operators]
    sampling = {"method": plan.method, "num_resamplings": int(plan.num_resamplings),
                "full_sample_slot": 0}

    def entry(kind, path, group=None, **extra):
        rel = path.relative_to(run.paths.root).as_posix()
        out = {"kind": kind, "path": rel, "sha256": file_digest(path),
               "bytes": path.stat().st_size, "upstream": upstream, **extra}
        if group is not None:
            out["group"] = group
        return out

    artifacts = [
        entry("pivot", pivot_file, "pivot", format="ss-pivot-hdf5", pivot_id=pivot.identifier,
              metric_rank=int(pivot.gevp.metric_rank), rank=int(pivot.gevp.rank),
              basis=[str(op) for op in pivot.operators]),
        entry("rotated-samplings", rotated_file, "rotated", format="sigmond-samplings-hdf5",
              pivot_id=pivot.identifier, operators=rotated_ops, times=science["times"],
              sampling=sampling, upper_triangle_only=rot["upper_triangle_only"]),
    ]
    if bins_file is not None:
        artifacts.append(entry("rotated-bins", bins_file, "rotated", format="sigmond-bins-hdf5",
                               pivot_id=pivot.identifier, operators=rotated_ops,
                               times=science["times"], num_bins=ens_n,
                               upper_triangle_only=rot["upper_triangle_only"]))
    artifacts += [entry("pivot-summary", summary_file, format="json"),
                  entry("replica-order", order_file, format="json")]
    if sample_ids is not None:
        for a in artifacts[:3]:
            a["sample_ids_sha256"] = digest_value(sample_ids)

    validation = {
        "schema_version": 1, "run_id": run.run_id, "attempt_id": attempt.id,
        "scope": "rotate: inputs, assembly, resampling, pivot, rotation, HDF5 round trip",
        "inputs": [{k: v for k, v in item.items() if k != "sample_ids"} for item in verified],
        "pivot": {"identifier": pivot.identifier, "metric_rank": int(pivot.gevp.metric_rank),
                  "rank": int(pivot.gevp.rank), "warnings": pivot_warnings,
                  "eigenvalues": _clean(pivot.gevp.eigenvalues)},
        "counts": {"operators": len(matrix.operators), "times": len(times),
                   "bins": ens_n, "replicas": int(plan.num_resamplings),
                   "rotated_operators": len(rotated_ops)},
        "checks": _clean(checks.items),
        "code": {k: (v.get("git") or {}).get("commit") for k, v in
                 strip_private(code_identity()).items() if k in ("fvspec", "slat")},
        "host": platform.node(), "job_id": os.environ.get("SLURM_JOB_ID"),
        "validated": _now(),
        "passed": checks.passed,
        "failed": checks.failures(),
    }
    return artifacts, validation


def _publish(run: RunHandle, attempt: AttemptPaths, artifacts: list[dict],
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
        "schema_version": 1, "kind": RESULTS_KIND, "run_id": run.run_id, "stage": "rotate",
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


def validate_published(run: RunHandle) -> dict[str, Any]:
    """Re-check a published run from its files alone (no input reads)."""
    report: dict[str, Any] = {"run_id": run.run_id, "checks": {}}
    c = report["checks"]

    def check(name, passed, **detail):
        c[name] = {"passed": bool(passed), **detail}

    try:
        manifest, results = run.manifest, run.results
    except FvspecError as exc:
        check("published", False, error=str(exc))
        report["passed"] = False
        return report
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
    pivot = run.open_pivot()
    pivot_entry = run.artifact("pivot")
    check("pivot_identifier", pivot.identifier == pivot_entry["pivot_id"],
          identifier=pivot.identifier)
    check("pivot_basis_order", [str(op) for op in pivot.operators] ==
          run.resolved()["science"]["basis"]["operators"])
    for kind in ("rotated-samplings", "rotated-bins"):
        if not any(a["kind"] == kind for a in results["artifacts"]):
            continue
        rotated = run.open_rotated(kind)
        entry = run.artifact(kind)
        check(f"{kind}:operators", [str(op) for op in rotated.operators] == entry["operators"])
        check(f"{kind}:times", [int(t) for t in rotated.times] == entry["times"])
        bindings = rotated.bindings
        check(f"{kind}:rotation_bindings",
              all(bindings[op.coordinate].pivot_id == pivot.identifier
                  and bindings[op.coordinate].index == i
                  for i, op in enumerate(rotated.operators)))
    report["identities"] = run.identities()
    report["passed"] = all(v["passed"] for v in c.values())
    return report
