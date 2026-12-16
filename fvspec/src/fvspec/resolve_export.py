"""Resolve a spectroscopy export from a reviewed choices file.

The export's inputs are the choices file itself plus the exact fit-parameter
artifacts its choices pin (and the rotation artifact they were fitted from).
Every pin is re-verified here by loading the choices, so an export cannot be
planned from drifted or tampered fits. No samples are read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ResolutionError
from .identity import digest_value, file_digest

SCIENCE_SCHEMA = "fvspec.export/1"
TWO_I = {"isosinglet": 0, "isodoublet": 1, "isotriplet": 2, "isoquartet": 3}
CONVENTIONS = {
    "quantity": "leading energy E of each chosen fit, in lattice units (aE)",
    "energy_type": "elab",
    "frame": "rest frame (psq = 0): elab equals ecm",
    "rot_idx": "saved rotated-correlator index (ROT) of the fixed pivot; not physical order",
    "level_index": "not assigned (no physical level ranks are claimed)",
    "display_order": "ascending central energy; separate from ROT identity",
    "errors": "ordinary delete-one jackknife from the stored replicas",
    "nuisance": "E1 = E + gap is a fit parameter, not an exported level",
}


@dataclass
class ResolvedExport:
    spec: Any
    spec_path: Path
    science: dict[str, Any]
    inputs: list[dict[str, Any]]
    coverage: dict[str, Any] = field(default_factory=dict)

    stage = "export"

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
        return {"export": {"choices": self.science["choices"]["name"],
                           "levels": [e["rot_idx"] for e in self.science["entries"]],
                           "unselected": [e["rot_idx"] for e in self.science["unselected"]]}}


def resolve_export(project, choices_selector: str) -> ResolvedExport:
    loaded = project.choices(choices_selector)
    path, doc = loaded["path"], loaded["file"]
    if loaded["review_required"]:
        raise ResolutionError(
            f"{project.paths.relative(path)} predates the current review policy and needs a new "
            f"review before export: {loaded['review_required']}")
    chosen = [c for c in doc.choices if c.status != "unset"]
    if not chosen:
        raise ResolutionError(f"{project.paths.relative(path)} selects no fit")
    other = {c.observable: c.estimate.parameter for c in chosen if c.estimate.parameter != "E"}
    if other:
        raise ResolutionError(f"{project.paths.relative(path)}: a spectrum exports only E (the "
                              f"leading energy); these choices estimate {other}")
    rotations = {(c.rotation_run, c.rotation_artifact_sha256, c.pivot_id) for c in doc.choices}
    if len(rotations) != 1:
        raise ResolutionError(f"choices span several rotations {sorted(rotations)}; an export "
                              f"needs one common replica order")
    rotation_run, rotation_sha, pivot_id = rotations.pop()
    rotation = project.run(rotation_run)
    rot_science = rotation.resolved()["science"]
    rot_entry = rotation.artifact("rotated-samplings")
    rot_path = rotation.paths.root / rot_entry["path"]
    if file_digest(rot_path) != rotation_sha:
        raise ResolutionError(f"rotation artifact {rot_path} no longer has digest {rotation_sha}")

    entries, inputs, scans = [], [], {}
    for c in chosen:
        resolved = loaded["resolved"][c.observable]
        params = Path(resolved.params_path)
        scans.setdefault((c.scan_run, c.fit_parameters_sha256), params)
        entries.append({
            "rot_idx": c.level, "observable": c.observable, "status": c.status,
            "reviewer": c.reviewer, "rationale": c.rationale, "qualification": c.qualification,
            "acknowledged": list(c.acknowledged), "scan_run": c.scan_run, "fit_id": c.fit_id,
            "model": c.model, "tmin": c.tmin, "tmax": c.tmax,
            "scan_index_sha256": c.scan_index_sha256,
            "fit_parameters_sha256": c.fit_parameters_sha256,
            "estimate": c.estimate.model_dump(),
            "reused_from": resolved.row.get("reused_from"),
        })
    entries.sort(key=lambda e: e["rot_idx"])
    unselected = sorted(({"rot_idx": c.level, "observable": c.observable,
                          "reviewer": c.reviewer, "rationale": c.rationale}
                         for c in doc.choices if c.status == "unset"), key=lambda e: e["rot_idx"])
    for (run_id, sha), params in scans.items():
        identity = {"run_id": run_id, "artifact": "fit-parameters", "sha256": sha}
        inputs.append({"role": "fit-parameters", "name": run_id, "run_id": run_id,
                       "artifact": "fit-parameters", "locator": str(params), "sha256": sha,
                       "identity_digest": digest_value({"schema": "fvspec.artifact-identity/1",
                                                        **identity}),
                       "verification": "artifact-digest-computed-at-plan", "data": "samplings"})
    identity = {"run_id": rotation.run_id, "artifact": "rotated-samplings", "sha256": rotation_sha,
                "pivot_id": pivot_id}
    inputs.insert(0, {"role": "rotation", "name": rotation.label or rotation.run_id,
                      "run_id": rotation.run_id, "artifact": "rotated-samplings",
                      "locator": str(rot_path), "group": rot_entry["group"],
                      "sha256": rotation_sha, "pivot_id": pivot_id,
                      "identity_digest": digest_value({"schema": "fvspec.artifact-identity/1",
                                                       **identity}),
                      "verification": "artifact-digest-computed-at-plan", "data": "samplings"})
    choices_sha = file_digest(path)
    inputs.insert(0, {"role": "choices", "name": doc.name, "locator": str(path),
                      "sha256": choices_sha,
                      "identity_digest": digest_value({"schema": "fvspec.choices-identity/1",
                                                       "sha256": choices_sha}),
                      "verification": "choices-loaded-and-pins-verified-at-plan",
                      "data": "choices"})
    channel = rot_science["channel"]
    if channel["isospin"] not in TWO_I:
        raise ResolutionError(f"isospin {channel['isospin']!r} has no 2I mapping")
    order = sorted(entries, key=lambda e: (e["estimate"]["value"], e["rot_idx"]))
    science = {
        "schema": SCIENCE_SCHEMA, "stage": "export",
        "choices": {"name": doc.name, "file": project.paths.relative(path),
                    "sha256": choices_sha},
        "ensemble": dict(rot_science["ensemble"]),
        "channel": dict(channel),
        "sector": {"twoI": TWO_I[channel["isospin"]], "S": int(channel["strangeness"]),
                   "psq": int(channel["momentum_squared"]), "irrep": channel["irrep"]},
        "sampling": {"method": rot_entry["sampling"]["method"],
                     "num_resamplings": int(rot_entry["sampling"]["num_resamplings"]),
                     "full_sample_slot": 0},
        "rotation": {"run_id": rotation.run_id, "sha256": rotation_sha, "pivot_id": pivot_id},
        "conventions": CONVENTIONS,
        "group": "spectrum",
        "entries": entries,
        "unselected": unselected,
        "display_order": [e["rot_idx"] for e in order],
    }
    return ResolvedExport(doc, path, science, inputs)
