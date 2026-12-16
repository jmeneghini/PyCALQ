"""Reviewed fit choices: a TOML that pins one scan-index row per observable.

A choice names the scan run and fit ID and pins every digest that makes the
fit reproducible (rotation artifact, pivot ID, scan index, fit parameters).
Loading a choice re-verifies those digests and resolves to the exact index row
and HDF5 group the reviewer chose; any drift is an error, not a warning.
Only fits whose status is eligible (``complete``: Cholesky whitening, all
replicas converged, error available) can be chosen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from slat.toml_config import dump_toml

from .errors import InputIdentityError, SelectionError, SpecError
from .publish import publish_new
from .specs import ChoicesFile, FitChoice
from .stages.common import _now
from .stages.scan import ELIGIBLE, RECORD_ATTR, find_row, load_index


@dataclass
class ResolvedChoice:
    choice: FitChoice
    row: dict[str, Any]
    fit_record: dict[str, Any] | None
    params_path: Any

    def to_dict(self) -> dict[str, Any]:
        return {"choice": self.choice.model_dump(exclude_none=True), "row": self.row,
                "fit_record": self.fit_record, "parameters_file": str(self.params_path)}


def _record(path, fid: str) -> dict[str, Any]:
    import json

    import h5py

    with h5py.File(path, "r") as handle:
        return json.loads(handle[fid].attrs[RECORD_ATTR])


AMBIGUITIES = {
    "competing-minima": lambda row: bool(row.get("central", {}).get("competing_minima")),
    "central-boundary": lambda row: bool(row.get("central", {}).get("boundary")),
}
"""Diagnostics that make a fit ambiguous: choosing one needs an explicit acknowledgement."""


def ambiguities(row: dict[str, Any]) -> list[str]:
    return [name for name, test in AMBIGUITIES.items() if test(row)]


def make_choice(project, scan_selector: str, fid: str, *, reviewer: str,
                status: str = "chosen", rationale: str | None = None,
                qualification: str | None = None, parameter: str = "E",
                acknowledge: list[str] | None = None) -> FitChoice:
    scan = project.run(scan_selector)
    if scan.stage != "scan" or not scan.is_published:
        raise SelectionError(f"{scan_selector!r} is not a published scan run")
    index_entry = scan.artifact("scan-index")
    index = load_index(scan, expect_sha256=index_entry["sha256"])
    row = find_row(index, fid)
    if row["status"] not in ELIGIBLE:
        raise SelectionError(f"fit {fid} has status {row['status']!r} "
                             f"({row.get('reason', '')}); only {list(ELIGIBLE)} can be chosen")
    flagged = ambiguities(row)
    acknowledged = sorted(set(acknowledge or []))
    unacknowledged = [a for a in flagged if a not in acknowledged]
    if unacknowledged:
        raise SelectionError(f"fit {fid} is ambiguous ({', '.join(unacknowledged)}): acknowledge "
                             f"it explicitly and give a qualification to choose it")
    if flagged and not qualification:
        raise SelectionError(f"fit {fid} is ambiguous ({', '.join(flagged)}): a qualification "
                             f"is required")
    extra = sorted(set(acknowledged) - set(flagged))
    if extra:
        raise SelectionError(f"fit {fid} does not show {extra}; acknowledge only flagged "
                             f"diagnostics {flagged}")
    params_entry = scan.artifact("fit-parameters")
    record = _record(scan.artifact_path("fit-parameters", expect_sha256=params_entry["sha256"]),
                     fid)
    if record["status"] != row["status"] or not record["error_available"]:
        raise SelectionError(f"fit {fid}: HDF5 fit record disagrees with the scan index")
    estimate = row["parameters"][parameter]
    rot = index["rotation"]
    return FitChoice(
        observable=row["observable"], level=row["level"], status=status, reviewer=reviewer,
        rationale=rationale, qualification=qualification, rotation_run=rot["run_id"],
        rotation_artifact_sha256=rot["sha256"], pivot_id=rot["pivot_id"], scan_run=scan.run_id,
        scan_index_sha256=index_entry["sha256"], fit_parameters_sha256=params_entry["sha256"],
        fit_id=fid, model=row["model"], tmin=row["tmin"], tmax=row["tmax"],
        estimate={"parameter": parameter, "value": estimate["value"],
                  "error": estimate["error"]}, acknowledged=acknowledged)


def make_unset_choice(project, scan_selector: str, level: int, *, reviewer: str,
                      rationale: str) -> FitChoice:
    """Record that a scanned level was reviewed and deliberately left unselected."""
    scan = project.run(scan_selector)
    if scan.stage != "scan" or not scan.is_published:
        raise SelectionError(f"{scan_selector!r} is not a published scan run")
    index = load_index(scan)
    keys = {r["observable"] for r in index["rows"] if r["level"] == level}
    if len(keys) != 1:
        raise SelectionError(f"level {level} has {len(keys)} observables in scan {scan.run_id}")
    rot = index["rotation"]
    return FitChoice(observable=keys.pop(), level=level, status="unset", reviewer=reviewer,
                     rationale=rationale, rotation_run=rot["run_id"],
                     rotation_artifact_sha256=rot["sha256"], pivot_id=rot["pivot_id"],
                     scan_run=scan.run_id,
                     scan_index_sha256=scan.artifact("scan-index")["sha256"])


def write_choices(project, name: str, choices: list[FitChoice]) -> Any:
    """Write a new ``choices/<name>.toml`` (never overwrites an existing review)."""
    doc = ChoicesFile(name=name, schema_version=1, kind="fvspec.choices", created=_now(),
                      choices=choices)
    path = project.paths.choice(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        publish_new(path, dump_toml(doc.model_dump(mode="json", exclude_none=True)))
    except FileExistsError as exc:
        raise SpecError(f"{path} already exists; write a new choices file") from exc
    return path


def resolve_choice(project, choice: FitChoice) -> ResolvedChoice | None:
    if choice.status == "unset":
        scan = project.run(choice.scan_run)
        if choice.scan_index_sha256:
            load_index(scan, expect_sha256=choice.scan_index_sha256)
        return None
    scan = project.run(choice.scan_run)
    if scan.run_id != choice.scan_run:
        raise SelectionError(f"choice names scan run {choice.scan_run}, resolved {scan.run_id}")
    index = load_index(scan, expect_sha256=choice.scan_index_sha256)
    params_path = scan.artifact_path("fit-parameters", expect_sha256=choice.fit_parameters_sha256)
    rot = index["rotation"]
    pinned = {"rotation_run": rot["run_id"], "rotation_artifact_sha256": rot["sha256"],
              "pivot_id": rot["pivot_id"]}
    for key, value in pinned.items():
        if getattr(choice, key) != value:
            raise InputIdentityError(f"choice {choice.observable}: {key} {getattr(choice, key)} "
                                     f"!= scan's {value}")
    row = find_row(index, choice.fit_id)
    same = (row["observable"] == choice.observable and row["level"] == choice.level
            and row["model"] == choice.model and row["tmin"] == choice.tmin
            and row["tmax"] == choice.tmax and row["status"] in ELIGIBLE)
    est = choice.estimate
    if same and est is not None:
        p = row["parameters"][est.parameter]
        same = p["value"] == est.value and p.get("error") == est.error
    if same and ambiguities(row) != [a for a in ambiguities(row) if a in choice.acknowledged]:
        same = False
    if not same:
        raise InputIdentityError(f"choice {choice.observable}: scan row {choice.fit_id} no "
                                 f"longer matches the reviewed window, model or estimate")
    return ResolvedChoice(choice, row, _record(params_path, choice.fit_id), params_path)


def load_choices(project, selector: str) -> dict[str, Any]:
    path, doc = project.load("choices", selector)
    resolved = {c.observable: resolve_choice(project, c) for c in doc.choices}
    return {"path": path, "file": doc, "resolved": resolved}
