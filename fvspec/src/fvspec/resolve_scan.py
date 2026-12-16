"""Resolve a fit scan against an explicit, published rotation run.

The scan's only data input is the rotation run's ``rotated-samplings``
artifact, pinned by run ID and content digest. The spec's rotation-relevant
settings must match the settings the rotation run froze, so a scan cannot
silently consume a pivot built from different choices. No samples are read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import InputIdentityError, ResolutionError, RunStateError
from .identity import digest_value, file_digest
from .specs import AnalysisSpec, FitPreset

SCIENCE_SCHEMA = "fvspec.scan/1"


@dataclass
class ResolvedScan:
    spec: AnalysisSpec
    spec_path: Path
    basis_path: Path
    preset_path: Path
    science: dict[str, Any]
    rotation_input: dict[str, Any]
    coverage: dict[str, Any] = field(default_factory=dict)

    stage = "scan"

    @property
    def spec_hash(self) -> str:
        return digest_value(self.science)

    @property
    def sources(self) -> list[Path]:
        return list(dict.fromkeys([self.spec_path, self.basis_path, self.preset_path]))

    def input_records(self) -> list[dict[str, Any]]:
        return [self.rotation_input]

    def manifest_inputs(self) -> list[dict[str, Any]]:
        r = self.rotation_input
        return [{k: r[k] for k in ("role", "name", "locator", "group", "sha256", "identity_digest",
                                   "verification", "data", "artifact", "run_id", "pivot_id")}
                | ({"sample_ids_sha256": r["sample_ids_sha256"]} if r.get("sample_ids_sha256")
                   else {})]

    def manifest_extra(self) -> dict[str, Any]:
        obs = self.science["observables"]
        return {"rotation": {"run_id": self.rotation_input["run_id"],
                             "artifact_sha256": self.rotation_input["sha256"],
                             "pivot_id": self.rotation_input["pivot_id"]},
                "observables": [o["key"] for o in obs],
                "fits": sum(len(o["windows"]) * len(self.science["models"]) for o in obs)}


def _rotation_settings(spec: AnalysisSpec, basis) -> dict[str, Any]:
    rot = spec.rotation
    alarm = rot.negative_eigenvalue_alarm
    return {
        "ensemble": {"id": spec.ensemble.id, "L": spec.ensemble.L, "T": spec.ensemble.T},
        "channel": spec.channel.model_dump(),
        "basis": [op.key for op in basis.operators],
        "rotation": {"numeric_type": rot.arithmetic, "norm_time": rot.tN, "metric_time": rot.t0,
                     "diagonalize_time": rot.td, "min_inv_condition": float(rot.min_inv_condition),
                     "negative_eigenvalue_alarm": float(-5 * rot.min_inv_condition
                                                        if alarm is None else alarm),
                     "replica_policy": rot.replica_policy, "rotated_name": rot.rotated_name},
        "sampling": {"method": spec.sampling.method},
    }


def _frozen_rotation_settings(science: dict[str, Any]) -> dict[str, Any]:
    keys = ("numeric_type", "norm_time", "metric_time", "diagonalize_time", "min_inv_condition",
            "negative_eigenvalue_alarm", "replica_policy", "rotated_name")
    return {
        "ensemble": {k: science["ensemble"][k] for k in ("id", "L", "T")},
        "channel": science["channel"],
        "basis": science["basis"]["operators"],
        "rotation": {k: science["rotation"][k] for k in keys},
        "sampling": {"method": science["sampling"]["method"]},
    }


def _preset_record(preset: FitPreset, models: list[str]) -> dict[str, Any]:
    data = preset.model_dump(mode="json")
    data["models"] = {name: data["models"][name] for name in models}
    return data


def resolve_scan(project, spec_selector: str, rotation_selector: str) -> ResolvedScan:
    spec_path, spec = project.load_spec(spec_selector)
    if spec.fit is None or spec.scan is None:
        raise ResolutionError(f"{project.paths.relative(spec_path)}: a scan needs [fit] and [scan]")
    basis_path, basis = project.load_basis(spec.basis.ref)
    preset_path, preset = project.load_fit_preset(spec.fit.preset)
    unknown = [m for m in spec.fit.models if m not in preset.models]
    if unknown:
        raise ResolutionError(f"fit models {unknown} are not in preset {preset.name!r} "
                              f"(available: {sorted(preset.models)})")

    rotation = project.run(rotation_selector)
    if not rotation.is_frozen or rotation.stage != "rotate":
        raise RunStateError(f"--rotation {rotation_selector!r} is not a rotate run")
    if not rotation.is_published:
        raise RunStateError(f"rotation run {rotation.run_id} has no published results")
    if not rotation.results["validation"]["passed"]:
        raise RunStateError(f"rotation run {rotation.run_id} did not pass validation")
    frozen = rotation.resolved()["science"]
    wanted, have = _rotation_settings(spec, basis), _frozen_rotation_settings(frozen)
    if wanted != have:
        diff = sorted(k for k in wanted if wanted[k] != have[k])
        raise ResolutionError(
            f"rotation run {rotation.run_id} was frozen with different settings than "
            f"{project.paths.relative(spec_path)} for: {diff}")

    entry = rotation.artifact("rotated-samplings")
    path = rotation.paths.root / entry["path"]
    digest = file_digest(path)
    if digest != entry["sha256"]:
        raise InputIdentityError(f"rotation artifact {path} digest {digest} differs from published "
                                 f"{entry['sha256']}")
    operators, times = entry["operators"], [int(t) for t in entry["times"]]
    observables = []
    for level in spec.scan.levels:
        if level >= len(operators):
            raise ResolutionError(f"level {level} exceeds the {len(operators)} rotated operators")
        try:
            windows = spec.scan.windows_for(level)
        except ValueError as exc:
            raise ResolutionError(str(exc)) from exc
        for tmin, tmax in windows:
            missing = [t for t in range(tmin, tmax + 1) if t not in times]
            if missing:
                raise ResolutionError(f"level {level} window [{tmin},{tmax}]: times {missing} are "
                                      f"not in the rotated artifact")
        observables.append({"level": level, "key": operators[level], "component": "real",
                            "kind": "diagonal", "windows": [list(w) for w in windows]})

    preset_record = _preset_record(preset, spec.fit.models)
    science = {
        "schema": SCIENCE_SCHEMA,
        "stage": "scan",
        "ensemble": dict(frozen["ensemble"]),
        "rotation": {"run_id": rotation.run_id, "artifact": "rotated-samplings",
                     "sha256": entry["sha256"], "pivot_id": entry["pivot_id"],
                     "spec_hash": rotation.manifest["spec"]["hash"]},
        "sampling": {"method": entry["sampling"]["method"],
                     "num_resamplings": int(entry["sampling"]["num_resamplings"]),
                     "full_sample_slot": 0},
        "observables": observables,
        "models": spec.fit.models,
        "preset": preset_record,
    }
    identity = {"run_id": rotation.run_id, "artifact": "rotated-samplings",
                "sha256": entry["sha256"], "pivot_id": entry["pivot_id"]}
    rotation_input = {
        "role": "rotation", "name": rotation.label or rotation.run_id,
        "run_id": rotation.run_id, "artifact": "rotated-samplings", "locator": str(path),
        "group": entry["group"], "sha256": entry["sha256"], "pivot_id": entry["pivot_id"],
        "identity_digest": digest_value({"schema": "fvspec.artifact-identity/1", **identity}),
        "verification": "artifact-digest-computed-at-plan", "data": "samplings",
        "sample_ids_sha256": entry.get("sample_ids_sha256"),
        "operators": operators, "times": times,
    }
    return ResolvedScan(spec, spec_path, basis_path, preset_path, science, rotation_input,
                        coverage={"times": times})
