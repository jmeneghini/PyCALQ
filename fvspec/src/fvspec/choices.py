"""Reviewed fit choices: a TOML that pins one scan-index row per observable.

A choice names the scan run and fit ID and pins every digest that makes the
fit reproducible (rotation artifact, pivot ID, scan index, fit parameters).
Loading a choice re-verifies those digests and resolves to the exact index row
and HDF5 group the reviewer chose; any drift is an error, not a warning.
Only fits whose status is eligible (``complete``: Cholesky whitening, all
replicas converged, error available) can be chosen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from slat.toml_config import dump_toml

from .errors import InputIdentityError, SelectionError, SpecError
from .publish import publish_new
from .specs import ChoicesFile, FitChoice
from .stages.common import _now
from .stages.scan import ELIGIBLE, RECORD_ATTR, find_row, central_flags, load_index, row_flags


POLICY = "fvspec.choice-policy/2"
"""The review policy new choices files are written under (``policy`` key).

A file without it predates this policy: rules it already enforced stay errors,
and what only the current rules reject (newly surfaced flags of a reused fit,
extra acknowledgements, a blank qualification) is reported in
``review_required`` so the original choices still resolve but are not
exported until reviewed again.
"""


@dataclass
class ResolvedChoice:
    choice: FitChoice
    row: dict[str, Any]
    fit_record: dict[str, Any] | None
    params_path: Any
    review_required: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"choice": self.choice.model_dump(exclude_none=True), "row": self.row,
                "fit_record": self.fit_record, "parameters_file": str(self.params_path),
                "review_required": self.review_required}


def _record(path, fid: str) -> dict[str, Any]:
    import json

    import h5py

    with h5py.File(path, "r") as handle:
        return json.loads(handle[fid].attrs[RECORD_ATTR])


def ambiguities(row: dict[str, Any]) -> list[str]:
    """Diagnostics that make a fit ambiguous; choosing it needs an explicit acknowledgement.

    For a reused fit this is the union of the source fit's flags and this run's
    own central search.
    """
    return row_flags(row)


def _scan(project, choice: FitChoice):
    scan = project.run(choice.scan_run)
    if scan.run_id != choice.scan_run:
        raise SelectionError(f"choice {choice.observable}: scan_run {choice.scan_run!r} is not an "
                             f"exact run ID (it selects {scan.run_id})")
    if not scan.is_frozen or scan.stage != "scan" or not scan.is_published:
        raise SelectionError(f"choice {choice.observable}: {choice.scan_run} is not a published "
                             f"scan run")
    if not scan.results["validation"]["passed"]:
        raise SelectionError(f"choice {choice.observable}: scan {scan.run_id} failed validation")
    return scan


def _typed(key: str) -> str:
    from slat.correlators import parse_operator

    try:
        return str(parse_operator(key))
    except Exception as exc:  # noqa: BLE001 - any parse failure is a bad observable
        raise SpecError(f"observable {key!r} is not a typed operator key: {exc}") from exc


def validate_choice(project, choice: FitChoice, *,
                    policy: str | None = POLICY) -> ResolvedChoice | None:
    """The single check behind writing and resolving a choice.

    Verifies exact pins (scan run ID, index and parameter digests, rotation run,
    artifact and pivot), the typed observable, window, model, eligible status,
    estimate and HDF5 fit record, and the acknowledgement set and qualification
    of flagged fits. An ``unset`` row is checked against its scan and rotation.
    Returns None for ``unset``.
    """
    obs = choice.observable
    scan = _scan(project, choice)
    if not choice.scan_index_sha256:
        raise InputIdentityError(f"choice {obs}: scan_index_sha256 is not pinned")
    index = load_index(scan, expect_sha256=choice.scan_index_sha256)
    rot = index["rotation"]
    for key, value in (("rotation_run", rot["run_id"]), ("rotation_artifact_sha256", rot["sha256"]),
                       ("pivot_id", rot["pivot_id"])):
        if getattr(choice, key) != value:
            raise InputIdentityError(f"choice {obs}: {key} {getattr(choice, key)} != scan's {value}")
    rotation = project.run(rot["run_id"])
    if rotation.run_id != rot["run_id"] or not rotation.is_published \
            or rotation.artifact("rotated-samplings")["sha256"] != rot["sha256"]:
        raise InputIdentityError(f"choice {obs}: rotation {rot['run_id']} no longer publishes "
                                 f"rotated samplings {rot['sha256']}")
    if _typed(obs) != obs:
        raise InputIdentityError(f"choice {obs}: observable is not in canonical form {_typed(obs)}")

    if choice.status == "unset":
        carried = [k for k in ("fit_parameters_sha256", "fit_id", "model", "tmin", "tmax",
                               "estimate") if getattr(choice, k) is not None]
        if carried or choice.acknowledged:
            raise SelectionError(f"choice {obs}: an unset choice cannot carry "
                                 f"{carried + (['acknowledged'] if choice.acknowledged else [])}")
        keys = {r["observable"] for r in index["rows"] if r["level"] == choice.level}
        if keys != {obs}:
            raise InputIdentityError(f"choice {obs}: level {choice.level} of scan {scan.run_id} "
                                     f"holds {sorted(keys)}")
        return None

    row = find_row(index, choice.fit_id)
    differ = [k for k, v in (("observable", obs), ("level", choice.level),
                             ("model", choice.model), ("tmin", choice.tmin),
                             ("tmax", choice.tmax)) if row[k] != v]
    if differ:
        raise InputIdentityError(f"choice {obs}: scan row {choice.fit_id} differs in {differ}")
    if row["status"] not in ELIGIBLE:
        raise SelectionError(f"fit {choice.fit_id} has status {row['status']!r} "
                             f"({row.get('reason', '')}); only {list(ELIGIBLE)} can be chosen")
    est = choice.estimate
    if est.parameter not in row["params"]:
        raise SelectionError(f"{est.parameter!r} is not a fitted parameter of {choice.fit_id} "
                             f"{row['params']} (derived values such as E1 are not estimates)")
    p = row["parameters"][est.parameter]
    if p["value"] != est.value or p.get("error") != est.error:
        raise InputIdentityError(f"choice {obs}: estimate of {est.parameter} differs from scan "
                                 f"row {choice.fit_id}")
    params_path = scan.artifact_path("fit-parameters", expect_sha256=choice.fit_parameters_sha256)
    record = _record(params_path, choice.fit_id)
    if record.get("fit_id") != choice.fit_id or record["status"] != row["status"] \
            or not record["error_available"]:
        raise InputIdentityError(f"fit {choice.fit_id}: HDF5 fit record disagrees with the scan "
                                 f"index")

    flagged = ambiguities(row)
    acknowledged = list(choice.acknowledged)
    if len(set(acknowledged)) != len(acknowledged):
        raise SelectionError(f"choice {obs}: repeated acknowledgements {acknowledged}")
    missing = [f for f in flagged if f not in acknowledged]
    extra = sorted(set(acknowledged) - set(flagged))
    unqualified = bool(flagged) and not (choice.qualification or "").strip()
    review: list[str] = []
    if policy == POLICY:
        if missing:
            raise SelectionError(f"fit {choice.fit_id} is ambiguous ({', '.join(missing)}): "
                                 f"acknowledge it explicitly and give a qualification to choose it")
        if extra:
            raise SelectionError(f"fit {choice.fit_id} does not show {extra}; acknowledge only "
                                 f"the flagged diagnostics {flagged}")
        if unqualified:
            raise SelectionError(f"fit {choice.fit_id} is ambiguous ({', '.join(flagged)}): a "
                                 f"nonblank qualification is required")
    else:
        original = central_flags(row["central"])
        if [f for f in original if f not in acknowledged]:
            raise InputIdentityError(f"choice {obs}: scan row {choice.fit_id} no longer matches "
                                     f"the reviewed flags {acknowledged} (row shows {original})")
        if missing:
            review.append(f"flags {missing} surfaced by the current review rules are not "
                          f"acknowledged")
        if extra:
            review.append(f"acknowledged {extra} not flagged by the row; flags are {flagged}")
        if unqualified:
            review.append(f"flagged fit has no qualification")
    return ResolvedChoice(choice, row, record, params_path, review)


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
    if parameter not in row["params"]:
        raise SelectionError(f"{parameter!r} is not a fitted parameter of {fid} {row['params']} "
                             f"(derived values such as E1 are not estimates)")
    estimate = row["parameters"][parameter]
    rot = index["rotation"]
    choice = FitChoice(
        observable=row["observable"], level=row["level"], status=status, reviewer=reviewer,
        rationale=rationale, qualification=qualification, rotation_run=rot["run_id"],
        rotation_artifact_sha256=rot["sha256"], pivot_id=rot["pivot_id"], scan_run=scan.run_id,
        scan_index_sha256=index_entry["sha256"],
        fit_parameters_sha256=scan.artifact("fit-parameters")["sha256"],
        fit_id=fid, model=row["model"], tmin=row["tmin"], tmax=row["tmax"],
        estimate={"parameter": parameter, "value": estimate["value"],
                  "error": estimate["error"]}, acknowledged=sorted(set(acknowledge or [])))
    validate_choice(project, choice)
    return choice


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
    choice = FitChoice(observable=keys.pop(), level=level, status="unset", reviewer=reviewer,
                       rationale=rationale, rotation_run=rot["run_id"],
                       rotation_artifact_sha256=rot["sha256"], pivot_id=rot["pivot_id"],
                       scan_run=scan.run_id,
                       scan_index_sha256=scan.artifact("scan-index")["sha256"])
    validate_choice(project, choice)
    return choice


def write_choices(project, name: str, choices: list[FitChoice]) -> Any:
    """Write a new ``choices/<name>.toml`` (never overwrites an existing review)."""
    doc = ChoicesFile(name=name, schema_version=1, kind="fvspec.choices", created=_now(),
                      policy=POLICY, choices=choices)
    path = project.paths.choice(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        publish_new(path, dump_toml(doc.model_dump(mode="json", exclude_none=True)))
    except FileExistsError as exc:
        raise SpecError(f"{path} already exists; write a new choices file") from exc
    return path


def resolve_choice(project, choice: FitChoice, *,
                   policy: str | None = POLICY) -> ResolvedChoice | None:
    """Resolve one choice to its exact scan row (see :func:`validate_choice`)."""
    return validate_choice(project, choice, policy=policy)


def load_choices(project, selector: str) -> dict[str, Any]:
    path, doc = project.load("choices", selector)
    resolved = {c.observable: validate_choice(project, c, policy=doc.policy) for c in doc.choices}
    review = {k: v.review_required for k, v in resolved.items()
              if v is not None and v.review_required}
    return {"path": path, "file": doc, "resolved": resolved, "review_required": review}
