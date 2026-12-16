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
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import InputIdentityError
from ..identity import code_identity, digest_value, file_digest, stabilize_revision, strip_private
from ..paths import AttemptPaths
from ..runs import RunHandle
from .common import (
    REL_TOL,  # noqa: F401 - re-exported for callers
    _Checks,
    _clean,
    _now,
    finish_report,
    run_attempt,
    validate_common,
)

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


def execute(run: RunHandle, *, profile: dict[str, Any] | None = None,
            argv: list[str] | None = None,
            before_publish: Callable[[AttemptPaths], None] | None = None,
            accept_code_change: str | None = None) -> dict[str, Any]:
    """Run one new attempt of a frozen rotate run; return its outcome record."""
    return run_attempt(run, "rotate", _compute, profile=profile, argv=argv,
                       before_publish=before_publish,
                       accept_code_change=accept_code_change)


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
    for file in (rotated_file, bins_file):
        if file is not None:
            stabilize_revision(file)  # content-derived, not per-run, revision ID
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


def validate_published(run: RunHandle) -> dict[str, Any]:
    """Re-check a published rotate run from its files alone (no input reads)."""
    report, check = validate_common(run)
    if not run.is_published:
        return finish_report(run, report)
    results = run.results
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
    return finish_report(run, report)
