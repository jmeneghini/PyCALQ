"""Resolve an analysis spec against its inputs without reading samples.

Resolution reads authored TOML, file digests, HDF5 metadata (root groups, the
averaging manifest's ordered sample IDs) and the lazy correlator index, whose
``coverage`` explains missing cells. It never reads correlator samples. Every
failure is raised before a run directory exists.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import InputIdentityError, ResolutionError
from .identity import digest_value, file_digest
from .specs import AnalysisSpec, InputSpec

SCIENCE_SCHEMA = "fvspec.rotate/1"
INPUT_SCHEMA = "fvspec.input-identity/1"
MAX_LISTED = 20


@dataclass
class ResolvedInput:
    """Frozen identity of one input file/group as one role in a run."""

    role: str
    spec: InputSpec
    spec_path: Path
    file: Path
    identity: dict[str, Any]
    """Locator-independent identity (content digest, group, order, metadata)."""
    locator: dict[str, Any]
    """Where it was found and how it was verified."""

    @property
    def digest(self) -> str:
        return digest_value({"schema": INPUT_SCHEMA, **self.identity})

    def record(self) -> dict[str, Any]:
        return {"role": self.role, "name": self.spec.name, "identity_digest": self.digest,
                **self.locator, "identity": self.identity}


@dataclass
class ResolvedRotate:
    """Everything a rotate worker needs, decided at plan time."""

    spec: AnalysisSpec
    spec_path: Path
    basis_path: Path
    science: dict[str, Any]
    inputs: list[ResolvedInput]
    coverage: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    stage = "rotate"

    @property
    def spec_hash(self) -> str:
        return digest_value(self.science)

    def input_records(self) -> list[dict[str, Any]]:
        return [i.record() for i in self.inputs]

    def manifest_inputs(self) -> list[dict[str, Any]]:
        return [{
            "role": i.role, "name": i.spec.name, "locator": str(i.file), "group": i.spec.group,
            "sha256": i.identity["sha256"], "identity_digest": i.digest,
            "verification": i.locator["verification"], "data": i.spec.data,
            **({"sample_ids_sha256": i.identity["sample_ids"]["sha256"],
                "sample_ids_count": i.identity["sample_ids"]["count"]}
               if i.identity["sample_ids"] else {}),
        } for i in self.inputs]

    def manifest_extra(self) -> dict[str, Any]:
        ops = self.science["basis"]["operators"]
        return {"basis": {"name": self.science["basis"]["name"], "count": len(ops),
                          "operators_sha256": digest_value(ops)},
                "times": self.science["times"]}

    def input(self, role: str) -> ResolvedInput:
        (match,) = [i for i in self.inputs if i.role == role]
        return match

    @property
    def sources(self) -> list[Path]:
        paths = [self.spec_path, self.basis_path] + [i.spec_path for i in self.inputs]
        return list(dict.fromkeys(paths))


def _read_sample_ids(file: Path, group: str) -> list[str] | None:
    import h5py

    with h5py.File(file, "r") as handle:
        node = handle[group]
        name = node.attrs.get("ss_averaging_manifest", "AveragingManifest")
        if isinstance(name, bytes):
            name = name.decode()
        if name not in node:
            return None
        raw = node[name][()]
    text = raw.decode() if isinstance(raw, bytes) else str(raw)
    ids = json.loads(text).get("sample_ids")
    return None if ids is None else [str(x) for x in ids]


def _ensemble_record(info) -> dict[str, Any]:
    def num(value):
        return None if value is None else int(value)

    return {"id": str(info.name), "num_measurements": num(info.num_measurements),
            "num_bins": num(info.num_bins), "num_streams": num(info.num_streams),
            "L": num(info.spatial_extent), "T": num(info.temporal_extent)}


def _sampling_record(info) -> dict[str, Any] | None:
    if info is None:
        return None
    return {"method": info.method, "num_resamplings": int(info.num_resamplings),
            "seed": int(info.seed), "boot_skip": int(info.boot_skip)}


def resolve_input(project, role: str, selector: str, group: str | None = None) -> ResolvedInput:
    """Locate, digest and index-check one named input (no samples read)."""
    spec_path, spec = project.load_input(selector)
    if group is not None and group != spec.group:
        raise InputIdentityError(
            f"input {spec.name!r}: spec requests HDF5 group {group!r} but "
            f"{project.paths.relative(spec_path)} declares {spec.group!r}")
    file = project.input_file(spec)
    if not file.is_file():
        raise ResolutionError(f"input {spec.name!r}: file {file} not found")
    import h5py

    try:
        with h5py.File(file, "r") as handle:
            groups = sorted(handle.keys())
    except OSError as exc:
        raise InputIdentityError(f"input {spec.name!r}: {file} is not readable HDF5: {exc}") from exc
    if spec.group not in groups:
        raise InputIdentityError(
            f"input {spec.name!r}: HDF5 group {spec.group!r} not in {file} (root groups: {groups})")
    digest = file_digest(file)
    if spec.sha256 is not None and digest != spec.sha256:
        raise InputIdentityError(
            f"input {spec.name!r}: content digest {digest} of {file} differs from pinned "
            f"{spec.sha256}")
    sample_ids = None
    if spec.sample_ids == "averaging-manifest":
        sample_ids = _read_sample_ids(file, spec.group)
        if sample_ids is None:
            raise InputIdentityError(
                f"input {spec.name!r}: no averaging manifest with sample_ids in "
                f"{file}[/{spec.group}]; set sample_ids = \"none\" to proceed without order evidence")
        ids_digest = digest_value(sample_ids)
        if spec.sample_ids_sha256 is not None and ids_digest != spec.sample_ids_sha256:
            raise InputIdentityError(
                f"input {spec.name!r}: ordered sample IDs differ from the pinned order "
                f"({ids_digest} != {spec.sample_ids_sha256}); first IDs now: {sample_ids[:5]}")
    from slat.io import SigmondLoader

    loader = SigmondLoader(str(file), group=spec.group, lazy=True)
    index = loader.correlators
    if index.ensemble_info is None:
        raise ResolutionError(f"input {spec.name!r}: no correlators in {file}[/{spec.group}]")
    is_bins = spec.data == "bins"
    if index.is_bins != is_bins:
        raise InputIdentityError(
            f"input {spec.name!r}: declared data = {spec.data!r} but {file}[/{spec.group}] holds "
            f"{'bins' if index.is_bins else 'samplings'}")
    ensemble = _ensemble_record(index.ensemble_info)
    declared = spec.ensemble
    if declared is not None:
        observed = {"id": ensemble["id"], "L": ensemble["L"], "T": ensemble["T"],
                    "num_bins": ensemble["num_bins"]}
        wanted = declared.model_dump(exclude_none=True)
        diff = {k: (v, observed[k]) for k, v in wanted.items() if observed[k] != v}
        if diff:
            raise InputIdentityError(f"input {spec.name!r}: ensemble differs (declared, file): {diff}")
    if sample_ids is not None and len(sample_ids) != ensemble["num_bins"]:
        raise InputIdentityError(
            f"input {spec.name!r}: {len(sample_ids)} sample IDs but {ensemble['num_bins']} bins")
    if len(set(sample_ids or [])) != len(sample_ids or []):
        raise InputIdentityError(f"input {spec.name!r}: duplicate sample IDs")
    identity = {
        "kind": spec.kind, "sha256": digest, "group": spec.group, "data": spec.data,
        "ensemble": ensemble, "sampling": _sampling_record(index.sampling_info),
        "sample_length": index.sample_length,
        "sample_ids": None if sample_ids is None else {
            "source": spec.sample_ids, "count": len(sample_ids), "sha256": digest_value(sample_ids),
            "first": sample_ids[0], "last": sample_ids[-1]},
    }
    locator = {"locator": str(file), "spec_file": project.paths.relative(spec_path),
               "size_bytes": file.stat().st_size,
               "verification": "content-digest-computed-at-plan"
               + ("; matches pinned" if spec.sha256 else "; not pinned")}
    resolved = ResolvedInput(role, spec, spec_path, file, identity, locator)
    resolved._index = index
    resolved._sample_ids = sample_ids
    return resolved


def _check_channel(spec: AnalysisSpec, ops) -> None:
    want = spec.channel
    for op in ops:
        ch = op.channel
        observed = (f"iso{ch.isospin}", ch.strangeness, ch.momentum_squared, ch.irrep)
        if observed != (want.isospin, want.strangeness, want.momentum_squared, want.irrep):
            raise ResolutionError(
                f"basis operator {op} has channel {ch}; spec channel is "
                f"{want.isospin} S={want.strangeness} PSQ={want.momentum_squared} {want.irrep}")


def _missing_cells(coverage, ops, times) -> list[str]:
    import numpy as np

    stored = [int(t) for t in coverage.coords["time"].values]
    missing = []
    for t in times:
        if t not in stored:
            missing.append(f"time {t}: no cell stored")
            continue
        grid = np.asarray(coverage.sel(time=t).values)
        for i, j in zip(*np.nonzero(~grid), strict=True):
            missing.append(f"time {t}: ({ops[i]}, {ops[j]})")
    return missing


def resolve_basis_coverage(index, ops, times_request, *, label: str):
    """Return ``(times, key_form)`` with every requested cell covered, else raise."""
    try:
        coverage = index.coverage(ops, hermitian=True, subtract_vev=False)
    except (KeyError, ValueError) as exc:
        raise ResolutionError(f"{label}: coverage unavailable: {exc}") from exc
    stored = sorted(int(t) for t in coverage.coords["time"].values)
    times = stored if times_request == "all" else list(times_request)
    missing = _missing_cells(coverage, [str(op) for op in ops], times)
    if missing:
        shown = "\n".join(f"  {m}" for m in missing[:MAX_LISTED])
        more = f"\n  ... {len(missing) - MAX_LISTED} more" if len(missing) > MAX_LISTED else ""
        raise ResolutionError(f"{label}: {len(missing)} missing cell(s) for the basis:\n{shown}{more}")
    return times, coverage.attrs.get("key_form")


def resolve_rotate(project, spec_selector: str) -> ResolvedRotate:
    """Resolve a rotate request: specs, input identities, basis order, coverage."""
    from slat.correlators import parse_operator

    spec_path, spec = project.load_spec(spec_selector)
    basis_path, basis = project.load_basis(spec.basis.ref)
    main = resolve_input(project, "correlators", spec.input.ref, spec.input.group)
    ens = main.identity["ensemble"]
    if (ens["id"], ens["L"], ens["T"]) != (spec.ensemble.id, spec.ensemble.L, spec.ensemble.T):
        raise InputIdentityError(
            f"spec ensemble {spec.ensemble.id} L={spec.ensemble.L} T={spec.ensemble.T} differs from "
            f"input {ens['id']} L={ens['L']} T={ens['T']}")
    if spec.ensemble.num_bins is not None and spec.ensemble.num_bins != ens["num_bins"]:
        raise InputIdentityError(f"spec expects {spec.ensemble.num_bins} bins; input has "
                                 f"{ens['num_bins']}")
    try:
        ops = [parse_operator(op.key) for op in basis.operators]
    except Exception as exc:
        raise ResolutionError(f"{project.paths.relative(basis_path)}: unparsable operator: {exc}") from exc
    index = main._index
    available = set(index.operators)
    absent = [str(op) for op in ops if op not in available]
    if absent:
        raise ResolutionError(f"basis {basis.name!r}: {len(absent)} operator(s) not in input "
                              f"{main.spec.name!r}: {absent[:MAX_LISTED]}")
    _check_channel(spec, ops)
    times, key_form = resolve_basis_coverage(index, ops, spec.rotation.times,
                                             label=f"input {main.spec.name!r}")
    rot = spec.rotation
    for name, t in (("tN", rot.tN), ("t0", rot.t0), ("td", rot.td)):
        if t not in times:
            raise ResolutionError(f"rotation {name}={t} is not among the resolved times {times}")
    if spec.sampling.method == "jackknife":
        if main.spec.data == "samplings":
            sampling = main.identity["sampling"]
            if sampling["method"] != "jackknife":
                raise ResolutionError(f"input holds {sampling['method']} samplings; spec asks jackknife")
        sampling = {"method": "jackknife", "num_resamplings": ens["num_bins"], "seed": 0,
                    "boot_skip": 0}
    inputs = [main]
    if spec.sampling.reference is not None:
        ref = resolve_input(project, "sampling-reference", spec.sampling.reference)
        if ref.spec.data != "samplings":
            raise ResolutionError("sampling reference must hold samplings")
        if ref.identity["ensemble"] != ens:
            raise InputIdentityError("sampling reference ensemble differs from the input ensemble")
        if ref.identity["sampling"] != sampling:
            raise InputIdentityError(
                f"sampling reference plan {ref.identity['sampling']} differs from {sampling}")
        ref_times, _ = resolve_basis_coverage(ref._index, ops, times,
                                              label=f"reference {ref.spec.name!r}")
        assert ref_times == times
        inputs.append(ref)
    alarm = rot.negative_eigenvalue_alarm
    science = {
        "schema": SCIENCE_SCHEMA,
        "stage": "rotate",
        "ensemble": {"id": ens["id"], "L": ens["L"], "T": ens["T"], "num_bins": ens["num_bins"]},
        "channel": spec.channel.model_dump(),
        "basis": {"name": basis.name, "operators": [str(op) for op in ops],
                  "producer_indices": [op.index for op in basis.operators]},
        "times": times,
        "assembly": {"hermitian": True, "subtract_vev": spec.transforms.subtract_vev,
                     "key_form": key_form, "fold": spec.transforms.fold},
        "sampling": {**sampling, "block_size": spec.sampling.block_size,
                     "include_full_sample": spec.sampling.include_full_sample,
                     "full_sample_slot": 0, "order": spec.sampling.order},
        "rotation": {
            "kind": rot.kind, "numeric_type": rot.arithmetic, "norm_time": rot.tN,
            "metric_time": rot.t0, "diagonalize_time": rot.td,
            "min_inv_condition": float(rot.min_inv_condition),
            "negative_eigenvalue_alarm": float(-5 * rot.min_inv_condition if alarm is None else alarm),
            "replica_policy": rot.replica_policy, "rotated_name": rot.rotated_name,
            "write_rotated_bins": rot.write_rotated_bins and main.spec.data == "bins",
            "upper_triangle_only": rot.upper_triangle_only,
        },
    }
    coverage = {"times": times, "key_form": key_form, "operators": [str(op) for op in ops],
                "complete": True}
    return ResolvedRotate(spec, spec_path, basis_path, science, inputs, coverage)
