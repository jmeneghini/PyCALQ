"""Resolve a stability comparison (``configs/compare/<name>.toml``).

A comparison reads only published artifacts and records:

- the **baseline**: the rotation and scan a reviewed choices file pins (every
  non-unset choice must name the same rotation and scan run);
- the **metric source**: the baseline rotation's own frozen correlator input,
  from which the worker takes the full-sample matrix at ``metric_time``;
- **candidates**: rotate runs at other pivot settings, each optionally with a
  scan of the baseline windows on its matched levels. A candidate whose
  rotation attempt failed (for example on the negative-eigenvalue alarm) is
  pinned by its outcome record. Every candidate must keep the baseline's basis,
  eigenvalue cut and alarm: a changed cut is refused here;
- **window scans**: further scans of the baseline rotation (endpoint
  extensions).

No samples are read at plan time. A comparison never writes or changes a
choice; it reports the choice statuses it read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator
from slat.toml_config import StrictModel

from .errors import InputIdentityError, ResolutionError, RunStateError, SelectionError
from .identity import digest_value, file_digest
from .specs import _Named, load_spec

SCIENCE_SCHEMA = "fvspec.compare/1"
ROTATION_ARTIFACTS = ("pivot", "rotated-samplings", "replica-order", "pivot-summary")
SCAN_ARTIFACTS = ("scan-index", "fit-parameters")
FIXED = ("min_inv_condition", "negative_eigenvalue_alarm", "numeric_type", "replica_policy")
"""Rotation settings a candidate must share with the baseline (the cut is fixed)."""


class CompareCandidate(StrictModel):
    rotation: str
    scan: str | None = None
    role: str = ""


class CompareMatching(StrictModel):
    method: Literal["common-metric-overlap"]
    metric_time: int = Field(ge=0)
    assignment: Literal["max-total-overlap"]
    ambiguous_overlap_below: float = Field(ge=0, le=1)
    ambiguous_gap_below: float = Field(ge=0, le=1)


class CompareReview(StrictModel):
    """Thresholds of recorded review flags; they never change a choice."""

    min_Q: float = Field(default=0.05, ge=0, le=1)
    paired_z: float = Field(default=2.0, gt=0)


class CompareWindows(StrictModel):
    model: str = "forward2"
    endpoint_scans: list[str] = Field(default_factory=list)


class ComparisonSpec(_Named):
    schema_version: Literal[1]
    description: str | None = None
    choices: str
    candidates: list[CompareCandidate] = Field(min_length=1)
    matching: CompareMatching
    subspaces: list[list[int]] = Field(default_factory=list)
    review: CompareReview = CompareReview()
    windows: CompareWindows | None = None

    @model_validator(mode="after")
    def _clusters(self):
        for cluster in self.subspaces:
            if not cluster or len(set(cluster)) != len(cluster) or min(cluster) < 0:
                raise ValueError(f"subspace {cluster} must be distinct nonnegative levels")
        return self


@dataclass
class ResolvedCompare:
    spec: ComparisonSpec
    spec_path: Path
    science: dict[str, Any]
    inputs: list[dict[str, Any]]
    coverage: dict[str, Any] = field(default_factory=dict)

    stage = "compare"

    @property
    def spec_hash(self) -> str:
        return digest_value(self.science)

    @property
    def sources(self) -> list[Path]:
        return [self.spec_path]

    def input_records(self) -> list[dict[str, Any]]:
        return self.inputs

    def manifest_inputs(self) -> list[dict[str, Any]]:
        return self.inputs

    def manifest_extra(self) -> dict[str, Any]:
        s = self.science
        return {"compare": {"baseline_rotation": s["baseline"]["rotation_run"],
                            "baseline_scan": s["baseline"]["scan_run"],
                            "choices": s["choices"]["name"],
                            "candidates": [c["run_id"] for c in s["candidates"]]}}


def locate_comparison(project, selector: str) -> Path:
    if selector.endswith(".toml") or "/" in selector:
        path = Path(selector)
        path = path if path.is_absolute() else project.paths.root / path
        if not path.is_file():
            raise SelectionError(f"comparison {selector!r}: {path} not found")
        return path.resolve()
    directory = project.paths.configs / "compare"
    matches = [p for p in sorted(directory.glob("*.toml")) if p.stem == selector]
    if len(matches) != 1:
        raise SelectionError(f"no comparison named {selector!r} in {directory}")
    return matches[0].resolve()


def _artifacts(run, kinds) -> dict[str, dict[str, str]]:
    out = {}
    for kind in kinds:
        entry = run.artifact(kind)
        path = run.paths.root / entry["path"]
        digest = file_digest(path)
        if digest != entry["sha256"]:
            raise InputIdentityError(f"run {run.run_id} {kind}: {path} digest {digest} differs "
                                     f"from published {entry['sha256']}")
        out[kind] = {"path": str(path), "sha256": digest}
    return out


def _published(project, selector: str, stage: str):
    run = project.run(selector)
    if not run.is_frozen or run.stage != stage:
        raise RunStateError(f"{selector!r} is not a {stage} run")
    if not run.is_published:
        raise RunStateError(f"{stage} run {run.run_id} has no published results")
    if not run.results["validation"]["passed"]:
        raise RunStateError(f"{stage} run {run.run_id} did not pass validation")
    return run


def _dependency(run, role: str, kinds, **extra) -> dict[str, Any]:
    artifacts = _artifacts(run, kinds)
    first = kinds[0]
    identity = {"run_id": run.run_id, "artifacts": {k: v["sha256"] for k, v in artifacts.items()}}
    return {"role": role, "name": run.label or run.run_id, "run_id": run.run_id,
            "artifact": first, "locator": artifacts[first]["path"], "group": None,
            "sha256": artifacts[first]["sha256"],
            "identity_digest": digest_value({"schema": "fvspec.compare-input/1", **identity}),
            "verification": "artifact-digests-computed-at-plan", "data": "artifacts",
            "artifacts": artifacts, **extra}


def _rotation_settings(run) -> dict[str, Any]:
    science = run.resolved()["science"]
    rot = science["rotation"]
    return {"basis": list(science["basis"]["operators"]), "times": list(science["times"]),
            "td": rot["diagonalize_time"], "t0": rot["metric_time"], "tN": rot["norm_time"],
            **{k: rot[k] for k in FIXED}}


def _replica_order(run) -> dict[str, Any]:
    entry = run.artifact("rotated-samplings")
    checks = run.results.get("validation", {})
    return {"rotation_run": run.run_id, "sample_ids_sha256": entry.get("sample_ids_sha256"),
            "method": entry["sampling"]["method"],
            "num_resamplings": int(entry["sampling"]["num_resamplings"]),
            "full_sample_slot": int(entry["sampling"].get("full_sample_slot", 0)),
            "validation_passed": bool(checks.get("passed"))}


def _failed_candidate(run) -> dict[str, Any]:
    attempts = [a for a in run.attempts() if a["outcome"] is not None]
    if not attempts:
        raise RunStateError(f"candidate rotation {run.run_id} is neither published nor has a "
                            f"finished attempt; run it first")
    last = attempts[-1]
    if last["outcome"]["status"] != "failed":
        raise RunStateError(f"candidate rotation {run.run_id}: last attempt {last['id']} ended "
                            f"{last['outcome']['status']!r}, not a recorded failure")
    path = run.paths.attempt(last["id"]).outcome
    digest = file_digest(path)
    identity = {"run_id": run.run_id, "attempt": last["id"], "outcome_sha256": digest}
    # No ``run_id`` key: verify_frozen would require a published upstream.
    return {"role": "candidate-failure", "name": run.label or run.run_id,
            "failed_run_id": run.run_id, "attempt_id": last["id"], "locator": str(path),
            "group": None, "sha256": digest, "data": "outcome",
            "identity_digest": digest_value({"schema": "fvspec.compare-input/1", **identity}),
            "verification": "outcome-digest-computed-at-plan"}


def resolve_compare(project, selector: str) -> ResolvedCompare:
    from .choices import load_choices

    spec_path = locate_comparison(project, selector)
    spec = load_spec(ComparisonSpec, spec_path)

    loaded = load_choices(project, spec.choices)
    choices_path = Path(loaded["path"])
    picked = [c for c in loaded["file"].choices if c.status != "unset"]
    if not picked:
        raise ResolutionError(f"choices {spec.choices!r} have no chosen or provisional fits")
    pins = {(c.rotation_run, c.scan_run) for c in picked}
    if len(pins) != 1:
        raise ResolutionError(f"choices {spec.choices!r} pin {len(pins)} rotation/scan pairs; a "
                              f"comparison needs one baseline")
    (rotation_id, scan_id), = pins
    base_rot = _published(project, rotation_id, "rotate")
    base_scan = _published(project, scan_id, "scan")
    base_settings = _rotation_settings(base_rot)
    if spec.matching.metric_time not in base_settings["times"]:
        raise ResolutionError(f"metric_time {spec.matching.metric_time} is not a time of "
                              f"rotation {base_rot.run_id}")
    metric = next(e for e in base_rot.manifest["inputs"] if e["role"] == "correlators")
    digest = file_digest(Path(metric["locator"]))
    if digest != metric["sha256"]:
        raise InputIdentityError(f"metric source {metric['locator']} digest {digest} differs "
                                 f"from the baseline rotation's frozen {metric['sha256']}")
    inputs = [
        {"role": "choices", "name": spec.choices, "locator": str(choices_path), "group": None,
         "sha256": file_digest(choices_path), "data": "choices",
         "identity_digest": digest_value({"schema": "fvspec.compare-input/1",
                                          "choices": file_digest(choices_path)}),
         "verification": "file-digest-computed-at-plan"},
        _dependency(base_rot, "baseline-rotation", ROTATION_ARTIFACTS),
        _dependency(base_scan, "baseline-scan", SCAN_ARTIFACTS),
        {"role": "metric-source", "name": metric["name"], "locator": metric["locator"],
         "group": metric["group"], "sha256": metric["sha256"], "data": metric["data"],
         "identity_digest": digest_value({"schema": "fvspec.compare-input/1",
                                          "metric": metric["identity_digest"]}),
         "verification": "baseline-rotation-input-digest"},
    ]
    candidates = []
    for i, cand in enumerate(spec.candidates):
        run = project.run(cand.rotation)
        if not run.is_frozen or run.stage != "rotate":
            raise RunStateError(f"candidate {cand.rotation!r} is not a rotate run")
        settings = _rotation_settings(run)
        changed = [k for k in ("basis", *FIXED) if settings[k] != base_settings[k]]
        if changed:
            raise ResolutionError(f"candidate {run.run_id} changes the baseline's {changed}: the "
                                  f"basis, eigenvalue cut and alarm stay fixed in a comparison")
        record = {"index": i, "role": cand.role, "run_id": run.run_id,
                  "label": run.label, "settings": settings}
        if run.is_published:
            if not run.results["validation"]["passed"]:
                raise RunStateError(f"candidate rotation {run.run_id} did not pass validation")
            inputs.append(_dependency(run, "candidate", ROTATION_ARTIFACTS))
            record["status"] = "published"
            record["replica_order"] = _replica_order(run)
            if cand.scan is not None:
                fits = _published(project, cand.scan, "scan")
                frozen = fits.resolved()["science"]["rotation"]
                if frozen["run_id"] != run.run_id:
                    raise ResolutionError(f"candidate scan {fits.run_id} fitted rotation "
                                          f"{frozen['run_id']}, not {run.run_id}")
                inputs.append(_dependency(fits, "candidate-scan", SCAN_ARTIFACTS))
                record["scan_run"] = fits.run_id
        else:
            if cand.scan is not None:
                raise ResolutionError(f"candidate {run.run_id} has no published rotation, so "
                                      f"it cannot have a scan")
            inputs.append(_failed_candidate(run))
            record["status"] = "failed"
        candidates.append(record)

    window_scans = []
    if spec.windows is not None:
        for sel in spec.windows.endpoint_scans:
            run = _published(project, sel, "scan")
            frozen = run.resolved()["science"]["rotation"]
            if frozen["run_id"] != base_rot.run_id:
                raise ResolutionError(f"window scan {run.run_id} fitted rotation "
                                      f"{frozen['run_id']}, not the baseline {base_rot.run_id}")
            inputs.append(_dependency(run, "window-scan", SCAN_ARTIFACTS))
            window_scans.append(run.run_id)

    science = {
        "schema": SCIENCE_SCHEMA, "stage": "compare",
        "choices": {"name": spec.choices, "sha256": file_digest(choices_path),
                    "policy": loaded["file"].policy},
        "baseline": {"rotation_run": base_rot.run_id, "scan_run": base_scan.run_id,
                     "settings": base_settings, "replica_order": _replica_order(base_rot)},
        "metric": {"time": spec.matching.metric_time, "locator": metric["locator"],
                   "group": metric["group"], "sha256": metric["sha256"], "data": metric["data"],
                   "key_form": base_rot.resolved()["science"].get("assembly", {}).get("key_form"),
                   "source": "full-sample correlator matrix of the baseline rotation's input"},
        "matching": spec.matching.model_dump(mode="json"),
        "subspaces": [list(c) for c in spec.subspaces],
        "review": spec.review.model_dump(mode="json"),
        "candidates": candidates,
        "windows": None if spec.windows is None else {
            "model": spec.windows.model, "endpoint_scans": window_scans},
    }
    return ResolvedCompare(spec, spec_path, _drop_none(science), inputs)


def _drop_none(value):
    """TOML cannot hold None; keep the frozen science TOML-representable."""
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_none(v) for v in value]
    return value
