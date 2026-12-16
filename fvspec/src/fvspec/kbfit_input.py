"""A kbfit input artifact from typed SS spectra and explicit level assignments.

This path is separate from the MDWF rotate/scan/export recipe and from the
spectroscopy export stage (plan §9). It reads converted SS energy observables
(``SigmondLoader`` files, one ensemble each), keeps the levels a request names
by ``(psq, irrep, level_index)`` in every requested energy type, adds the
single-hadron support spectra kbfit derives its nuisance parameters from, and
writes one kbfit sampling file per ensemble plus a JSON manifest.

What is preserved, never rebuilt: the bootstrap/jackknife ``SamplingInfo``, the
moving-frame keys (``psq``, irrep), each stored energy representation (``ecm``,
``elab``, ``delab``) and the non-interacting assignments. Arrays are copied, so
an exported slot equals its source slot bitwise.

Units follow kbfit's convention: interacting energies only in reference-particle
units (``*_ref``; absolute-unit levels would enter beside them), exactly one
absolute ``psq = 0`` single hadron (the reference scale), and relative masses
for every particle. ROT identity and display order are recorded in the manifest
next to, never inside, the ``(psq, irrep, level_index)`` keys.

Every ensemble goes through five separately stored checks — ``loading``,
``level_selection``, ``normalization``, ``sample_alignment`` and
``covariance``. Any failed check withholds all data files: the output directory
then holds only ``outcome.json`` and the command exits 1.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field, ValidationError, model_validator
from slat.toml_config import StrictModel, load_toml_file

from .errors import SpecError
from .identity import code_identity, code_summary, digest_bytes, digest_value, file_digest, normalize_digest
from .publish import claim_dir, dumps_json, publish_new

REQUEST_KIND = "fvspec.kbfit-input-request"
MANIFEST_SCHEMA = "fvspec.kbfit-input/1"
OUTCOME_SCHEMA = "fvspec.kbfit-input-outcome/1"
MANIFEST_NAME = "kbfit-input.json"
OUTCOME_NAME = "outcome.json"
COVARIANCE_NAME = "ecm-covariance.h5"
CHECKS = ("loading", "level_selection", "normalization", "sample_alignment", "covariance")
ENERGY_TYPES = ("ecm", "elab", "delab")
#: The data group kbfit's ``[sampling_data.sources]`` entries name.
DATA_GROUP = "data"


# ----------------------------------------------------------------------- request
class ExportHeader(StrictModel):
    kind: Literal["fvspec.kbfit-input-request"]
    schema_version: Literal[1]
    name: str
    description: str | None = None


class SamplingSpec(StrictModel):
    """The sampling every exported array must carry, as stored in the sources."""

    method: Literal["bootstrap", "jackknife"]
    num_resamplings: int = Field(gt=0)
    seed: int = 0
    boot_skip: int = 0


class ReferenceSpec(StrictModel):
    particle: str
    psq: Literal[0] = 0


class UnitsSpec(StrictModel):
    #: Reference particle of every interacting energy (kbfit's ``*_ref`` arrays).
    interacting: str
    energy_types: list[Literal["ecm", "elab", "delab"]] = Field(min_length=1)
    #: The one absolute (lattice-unit) psq=0 single hadron: the reference scale.
    reference: ReferenceSpec

    @model_validator(mode="after")
    def _check(self):
        if len(set(self.energy_types)) != len(self.energy_types):
            raise ValueError("units.energy_types lists an energy type twice")
        if "ecm" not in self.energy_types:
            raise ValueError("units.energy_types must include 'ecm': the reference fit and "
                             "kbfit's auto-ranging both need it")
        if self.reference.particle != self.interacting:
            raise ValueError(f"units.reference.particle {self.reference.particle!r} must be the "
                             f"interacting reference particle {self.interacting!r}")
        return self


class SupportSet(StrictModel):
    particles: list[str] = Field(min_length=1)
    psq: list[int] = Field(min_length=1)


class SupportSpec(StrictModel):
    #: Single hadrons in reference-particle units (``PSQ<n>_<particle>_ref``).
    relative: SupportSet
    #: Single hadrons in lattice units (``PSQ<n>_<particle>``). Must include the reference.
    absolute: SupportSet


class ChecksSpec(StrictModel):
    """Tolerances of the replica-wise identities (normalization, kinematics)."""

    rtol: float = Field(default=1e-12, gt=0)
    atol: float = Field(default=1e-12, ge=0)


class EnsembleSpec(StrictModel):
    name: str
    source: str
    sha256: str
    #: HDF5 group of the source; ``None`` lets ``SigmondLoader`` find it.
    group: str | None = None
    #: Output file stem (``<output>.h5``); defaults to the ensemble name.
    output: str | None = None


class LevelBlock(StrictModel):
    """Explicitly assigned levels of one ``(ensemble, psq, irrep)`` block."""

    ensemble: str
    psq: int = Field(ge=0)
    irrep: str
    levels: list[int]
    #: Optional expected NI assignment per level, e.g. ``["phi(1)", "phi(2)"]``.
    ni: list[list[str]] | None = None
    #: Optional ROT identity per level (recorded only; never part of a key).
    rot_idx: list[int] | None = None

    @model_validator(mode="after")
    def _parallel(self):
        for field in ("ni", "rot_idx"):
            value = getattr(self, field)
            if value is not None and len(value) != len(self.levels):
                raise ValueError(f"levels block {self.ensemble} psq{self.psq} {self.irrep}: "
                                 f"{field} has {len(value)} entries for {len(self.levels)} levels")
        return self


class KbfitInputRequest(StrictModel):
    export: ExportHeader
    sampling: SamplingSpec
    units: UnitsSpec
    support: SupportSpec
    checks: ChecksSpec = ChecksSpec()
    ensembles: list[EnsembleSpec] = Field(min_length=1)
    levels: list[LevelBlock] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        names = [e.name for e in self.ensembles]
        if len(set(names)) != len(names):
            raise ValueError("an ensemble is listed twice")
        stems = [e.output or e.name for e in self.ensembles]
        if len(set(stems)) != len(stems):
            raise ValueError("two ensembles write the same output file")
        unknown = sorted({b.ensemble for b in self.levels} - set(names))
        if unknown:
            raise ValueError(f"levels name unlisted ensembles: {unknown}")
        ref = self.units.reference
        if ref.particle not in self.support.absolute.particles or ref.psq not in \
                self.support.absolute.psq:
            raise ValueError("support.absolute must include the reference particle at psq 0")
        return self


def load_request(path: str | Path) -> tuple[KbfitInputRequest, bytes]:
    path = Path(path)
    try:
        raw = path.read_bytes()
        return KbfitInputRequest.model_validate(load_toml_file(path)), raw
    except FileNotFoundError as exc:
        raise SpecError(f"kbfit input request {path} does not exist") from exc
    except ValidationError as exc:
        raise SpecError(f"kbfit input request {path} is invalid:\n{exc}") from exc


# ----------------------------------------------------------------------- checks
class _Check:
    """One stored check outcome: ``passed``, ``failed`` or ``not-run``."""

    def __init__(self, name: str):
        self.name = name
        self.failures: list[str] = []
        self.evidence: dict[str, Any] = {}
        self.ran = False

    def fail(self, message: str) -> None:
        self.failures.append(message)

    @property
    def passed(self) -> bool:
        return self.ran and not self.failures

    def record(self) -> dict[str, Any]:
        status = "not-run" if not self.ran else ("passed" if not self.failures else "failed")
        return {"status": status, "failures": self.failures, **self.evidence}


def _unit(info) -> str:
    return info.ref_particle or "lattice"


def _ni_label(particle) -> str:
    return f"{particle.name}({particle.psq})"


def _level_key(info) -> tuple[int, str, int]:
    return int(info.psq), str(info.irrep), int(info.level_index)


class _Ensemble:
    """The state of one ensemble as it moves through the checks."""

    def __init__(self, spec: EnsembleSpec, blocks: list[LevelBlock], base: Path):
        self.spec = spec
        self.blocks = blocks
        self.path = (base / spec.source).resolve() if not Path(spec.source).is_absolute() \
            else Path(spec.source)
        self.checks = {name: _Check(name) for name in CHECKS}
        self.observables: list = []
        self.ensemble_info = None
        self.levels: dict[tuple, Any] = {}       # (psq, irrep, level, energy_type) -> sampling
        self.support: dict[str, Any] = {}        # observable name -> sampling
        self.absolute: dict[tuple, Any] = {}     # absolute-unit counterparts (not exported)
        self.order: list[tuple[int, str, int]] = []
        self.covariance: np.ndarray | None = None

    @property
    def stem(self) -> str:
        return self.spec.output or self.spec.name

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks.values())

    def exported(self) -> list:
        return [*self.levels.values(), *self.support.values()]


def _load(ens: _Ensemble) -> None:
    check = ens.checks["loading"]
    check.ran = True
    check.evidence["source"] = str(ens.path)
    if not ens.path.is_file():
        check.fail(f"source {ens.path} does not exist")
        return
    digest = file_digest(ens.path)
    check.evidence["sha256"] = digest
    try:
        pinned = normalize_digest(ens.spec.sha256)
    except Exception as exc:  # noqa: BLE001 - reported as a check failure
        check.fail(f"pinned sha256 is malformed: {exc}")
        return
    if digest != pinned:
        check.fail(f"source digest {digest} differs from pinned {pinned}")
        return
    from sigmondsamplings import SigmondLoader

    try:
        kwargs = {"group": ens.spec.group} if ens.spec.group else {}
        ens.observables = list(SigmondLoader(str(ens.path), **kwargs).observables)
    except Exception as exc:  # noqa: BLE001
        check.fail(f"cannot read {ens.path}: {type(exc).__name__}: {exc}")
        return
    if not ens.observables:
        check.fail(f"{ens.path} holds no observables")
        return
    names = {s.ensemble_info.name for s in ens.observables}
    if names != {ens.spec.name}:
        check.fail(f"source ensemble(s) {sorted(names)} differ from requested {ens.spec.name!r}")
        return
    ens.ensemble_info = ens.observables[0].ensemble_info
    if not ens.ensemble_info.spatial_extent:
        check.fail("source ensemble info has no spatial extent L (needed for moving frames)")
    counts = Counter("single" if s.observable_info.is_single_hadron else "level"
                     for s in ens.observables)
    check.evidence.update({"observables": len(ens.observables), "by_kind": dict(counts),
                           "L": ens.ensemble_info.spatial_extent,
                           "T": ens.ensemble_info.temporal_extent})


def _select(ens: _Ensemble, req: KbfitInputRequest) -> None:
    """Exactly one source observable per requested key, energy type and unit."""
    check = ens.checks["level_selection"]
    check.ran = True
    units = req.units
    by_slot: dict[tuple, list] = {}
    single: dict[tuple, list] = {}
    for s in ens.observables:
        info = s.observable_info
        if info.is_single_hadron:
            single.setdefault((info.particle, int(info.psq), _unit(info)), []).append(s)
        else:
            if info.level_index is None or info.psq is None or info.irrep is None:
                check.fail(f"interacting observable {info.name} lacks psq/irrep/level_index")
                continue
            by_slot.setdefault((*_level_key(info), info.energy_type, _unit(info)), []).append(s)

    requested: list[tuple[int, str, int]] = []
    identity = []
    for block in ens.blocks:
        for i, level in enumerate(block.levels):
            key = (block.psq, block.irrep, level)
            if key in requested:
                check.fail(f"level psq{key[0]} {key[1]} #{key[2]} is requested twice")
                continue
            requested.append(key)
            identity.append({"psq": key[0], "irrep": key[1], "level_index": key[2],
                             "request_position": len(identity),
                             "rot_idx": None if block.rot_idx is None else block.rot_idx[i]})
            ni_seen = set()
            for et in units.energy_types:
                found = by_slot.get((*key, et, units.interacting), [])
                label = f"psq{key[0]} {key[1]} #{key[2]} {et} [{units.interacting}]"
                if not found:
                    check.fail(f"missing level {label}")
                    continue
                if len(found) > 1:
                    check.fail(f"duplicate level {label}: "
                               f"{sorted(s.observable_info.name for s in found)}")
                    continue
                (s,) = found
                ens.levels[(*key, et)] = s
                ni_seen.add(tuple(_ni_label(p) for p in s.observable_info.ni_particles))
                absolute = by_slot.get((*key, et, "lattice"), [])
                if len(absolute) == 1:
                    ens.absolute[(*key, et)] = absolute[0]
            if len(ni_seen) > 1:
                check.fail(f"psq{key[0]} {key[1]} #{key[2]}: energy types disagree on the NI "
                           f"assignment {sorted(ni_seen)}")
            elif ni_seen and block.ni is not None:
                (got,) = ni_seen
                want = tuple(block.ni[i])
                if got != want:
                    check.fail(f"psq{key[0]} {key[1]} #{key[2]}: NI assignment {list(got)} "
                               f"differs from the requested {list(want)}")
    if not requested:
        check.fail("empty selection: no levels requested for this ensemble")
    # Levels in the selected unit outside the request are left out; record how many.
    selected = set(requested)
    left_out = sorted({k[:3] for k in by_slot if k[4] == units.interacting} - selected)

    for kind, spec, unit in (("relative", req.support.relative, units.interacting),
                             ("absolute", req.support.absolute, "lattice")):
        for particle in spec.particles:
            for psq in spec.psq:
                found = single.get((particle, psq, unit), [])
                label = f"{kind} support {particle} psq{psq} [{unit}]"
                if not found:
                    check.fail(f"missing {label}")
                elif len(found) > 1:
                    check.fail(f"duplicate {label}")
                else:
                    ens.support[found[0].observable_info.name] = found[0]
    for (particle, psq, unit), found in single.items():
        if len(found) == 1 and unit == "lattice":
            ens.absolute.setdefault(("single", particle, psq), found[0])
    ens.order = _covariance_order(ens.blocks)
    check.evidence.update({
        "requested_levels": len(requested), "exported_level_arrays": len(ens.levels),
        "support_arrays": len(ens.support), "left_out_levels_in_unit": len(left_out),
        "identity": identity,
        "selected": [{"psq": k[0], "irrep": k[1], "level_index": k[2],
                      "ni_particles": [_ni_label(p) for p in
                                       ens.levels[(*k, "ecm")].observable_info.ni_particles]}
                     for k in requested if (*k, "ecm") in ens.levels]})


def _covariance_order(blocks: list[LevelBlock]) -> list[tuple[int, str, int]]:
    """kbfit's residual order: blocks in request order, levels ascending within each."""
    order: list[tuple[int, str, int]] = []
    seen: list[tuple[int, str]] = []
    for block in blocks:
        if (block.psq, block.irrep) not in seen:
            seen.append((block.psq, block.irrep))
    for psq, irrep in seen:
        levels = sorted({lv for b in blocks if (b.psq, b.irrep) == (psq, irrep) for lv in b.levels})
        order += [(psq, irrep, lv) for lv in levels]
    return order


# ----------------------------------------------------------------------- export
def _array(sampling) -> np.ndarray:
    return np.asarray(sampling.data, dtype=float)


def _ordered(ens: _Ensemble, req: KbfitInputRequest) -> list:
    """Interacting levels in covariance order (energy types in request order), then support."""
    out = [ens.levels[(*key, et)] for key in ens.order for et in req.units.energy_types
           if (*key, et) in ens.levels]
    return out + [ens.support[name] for name in sorted(ens.support)]


def _write_hdf5(path: Path, samplings: list) -> None:
    """Write *samplings* to ``path`` (group ``data``) via a private temporary file."""
    from sigmondsamplings.energy_level_collection import SingleEnsembleEnergyCollection

    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp.h5")
    os.close(fd)
    tmp = Path(name)
    try:
        tmp.unlink()
        SingleEnsembleEnergyCollection(samplings).to_hdf5(
            str(tmp), overwrite=True, group=DATA_GROUP, mode="w", create_backups=False)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _slot(info) -> tuple:
    if info.is_single_hadron:
        return ("support", info.name)
    return ("level", *_level_key(info), info.energy_type)


def _readback(path: Path, ens: _Ensemble, check: _Check) -> None:
    """Reopen the written file and require every slot bitwise and metadata-equal."""
    from sigmondsamplings import SigmondLoader

    written = {_slot(s.observable_info): s for s in
               SigmondLoader(str(path), group=DATA_GROUP).observables}
    expected = {_slot(s.observable_info): s for s in ens.exported()}
    if set(written) != set(expected):
        check.fail(f"{path.name}: written slots differ (missing "
                   f"{sorted(map(str, set(expected) - set(written)))}, extra "
                   f"{sorted(map(str, set(written) - set(expected)))})")
        return
    for key, s in expected.items():
        w = written[key]
        if not np.array_equal(_array(w), _array(s)):
            check.fail(f"{path.name}: {key} changed on write")
        if w.sampling_info != s.sampling_info:
            check.fail(f"{path.name}: {key} sampling changed on write")
        wi, si = w.observable_info, s.observable_info
        if (wi.name, wi.energy_type, wi.ref_particle) != (si.name, si.energy_type,
                                                          si.ref_particle) or \
                [_ni_label(p) for p in wi.ni_particles] != [_ni_label(p) for p in si.ni_particles]:
            check.fail(f"{path.name}: {key} metadata changed on write")
    check.evidence["readback"] = {"file": path.name, "slots": len(written), "bitwise": not
                                  any("changed" in f for f in check.failures)}


def _array_digest(sampling) -> str:
    return digest_bytes(np.ascontiguousarray(_array(sampling)).tobytes())


def _entry(sampling) -> dict[str, Any]:
    info = sampling.observable_info
    x = _array(sampling)
    out: dict[str, Any] = {"name": info.name, "psq": int(info.psq),
                           "energy_type": info.energy_type, "unit": _unit(info)}
    if info.is_single_hadron:
        out["particle"] = info.particle
    else:
        out.update({"irrep": info.irrep, "level_index": int(info.level_index),
                    "ni_particles": [_ni_label(p) for p in info.ni_particles]})
    out.update({"full_sample": float(x[0]), "num_samples": int(x.size),
                "replica_digest": _array_digest(sampling)})
    return out


def export_kbfit_input(request_path: str | Path, out: str | Path, *,
                       argv: list[str] | None = None) -> dict[str, Any]:
    """Check every ensemble, then write the kbfit input to the new directory *out*.

    Returns the outcome document. ``outcome["passed"]`` is false when any check
    failed; then no data files were written.
    """
    request_path = Path(request_path).resolve()
    req, raw = load_request(request_path)
    out = Path(out).resolve()
    if not out.parent.is_dir():
        raise SpecError(f"parent of the output directory {out.parent} does not exist")
    try:
        claim_dir(out)
    except FileExistsError as exc:
        raise SpecError(f"output directory {out} already exists; choose a new one") from exc

    base = request_path.parent
    ensembles = [_Ensemble(e, [b for b in req.levels if b.ensemble == e.name], base)
                 for e in req.ensembles]
    for ens in ensembles:
        _run_checks(ens, req)
    _check_across(ensembles, req)

    passed = all(e.passed for e in ensembles)
    outcome: dict[str, Any] = {
        "schema": OUTCOME_SCHEMA,
        "created": datetime.now(timezone.utc).isoformat(),
        "request": {"file": str(request_path), "sha256": digest_bytes(raw),
                    "name": req.export.name},
        "argv": argv,
        "passed": passed,
        "checks": {name: _summary(ensembles, name) for name in CHECKS},
        "ensembles": {e.spec.name: {name: c.record() for name, c in e.checks.items()}
                      for e in ensembles},
    }
    if not passed:
        publish_new(out / OUTCOME_NAME, dumps_json(_clean(outcome)))
        return outcome

    files = {}
    for ens in ensembles:
        path = out / f"{ens.stem}.h5"
        _write_hdf5(path, _ordered(ens, req))
        _readback(path, ens, ens.checks["sample_alignment"])
        files[ens.spec.name] = {"file": path.name, "group": DATA_GROUP,
                                "sha256": file_digest(path)}
    passed = all(e.passed for e in ensembles)
    outcome["passed"] = passed
    outcome["checks"] = {name: _summary(ensembles, name) for name in CHECKS}
    outcome["ensembles"] = {e.spec.name: {name: c.record() for name, c in e.checks.items()}
                            for e in ensembles}
    if not passed:
        for info in files.values():
            (out / info["file"]).unlink(missing_ok=True)
        publish_new(out / OUTCOME_NAME, dumps_json(_clean(outcome)))
        return outcome

    _write_covariance(out / COVARIANCE_NAME, ensembles, req.units.interacting)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        **{k: outcome[k] for k in ("created", "request", "argv", "passed", "checks")},
        "request_content": json.loads(req.model_dump_json()),
        "conventions": {
            "interacting_unit": req.units.interacting,
            "energy_types": req.units.energy_types,
            "reference": {"particle": req.units.reference.particle, "psq": 0,
                          "unit": "lattice (a*E)"},
            "keys": "(psq, irrep, level_index, energy_type) for levels; observable name for "
                    "support. ROT identity and request order are recorded under identity only.",
            "samples": "index 0 = full sample, 1..N = resamplings in the source order",
            "covariance": "np.cov(resamplings, ddof=1) * variance_scale of the selected ecm "
                          "levels; full sample excluded; blocks in request order, levels "
                          "ascending",
        },
        "sampling": req.sampling.model_dump(),
        "code": code_summary(code_identity()),
        "files": files,
        "covariance_file": {"file": COVARIANCE_NAME, "sha256": file_digest(out / COVARIANCE_NAME)},
        "ensembles": {},
    }
    for ens in ensembles:
        manifest["ensembles"][ens.spec.name] = {
            "file": files[ens.spec.name],
            "source": {"file": str(ens.path), "sha256": ens.checks["loading"].evidence["sha256"],
                       "group": ens.spec.group},
            "L": ens.ensemble_info.spatial_extent, "T": ens.ensemble_info.temporal_extent,
            "identity": ens.checks["level_selection"].evidence["identity"],
            "covariance_order": [list(k) for k in ens.order],
            "arrays": [_entry(s) for s in _ordered(ens, req)],
            "checks": {name: c.record() for name, c in ens.checks.items()},
        }
    manifest["digest"] = digest_value(_clean({k: v for k, v in manifest.items()
                                              if k not in ("created", "argv", "code")}))
    publish_new(out / MANIFEST_NAME, dumps_json(_clean(manifest)))
    return outcome


def _summary(ensembles: list[_Ensemble], name: str) -> str:
    records = [e.checks[name].record()["status"] for e in ensembles]
    if "failed" in records:
        return "failed"
    return "not-run" if "not-run" in records else "passed"


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    return value




def _close(a: np.ndarray, b: np.ndarray, req: KbfitInputRequest) -> tuple[bool, float]:
    diff = np.abs(a - b)
    ok = bool(np.all(diff <= req.checks.atol + req.checks.rtol * np.abs(b)))
    return ok, float(diff.max()) if diff.size else 0.0


def _normalize(ens: _Ensemble, req: KbfitInputRequest) -> None:
    """One absolute psq=0 reference; every relative array is its absolute one over it."""
    check = ens.checks["normalization"]
    check.ran = True
    ref = req.units.reference.particle
    absolute_psq0 = sorted({s.observable_info.particle for s in ens.support.values()
                            if s.observable_info.ref_particle is None
                            and int(s.observable_info.psq) == 0})
    if absolute_psq0 != [ref]:
        check.fail(f"exported absolute psq=0 single hadrons {absolute_psq0}: kbfit needs exactly "
                   f"one, the reference {ref!r}")
        return
    m = _array(ens.absolute[("single", ref, 0)])
    rel_ref = [s for s in ens.support.values() if s.observable_info.ref_particle and
               s.observable_info.particle == ref and int(s.observable_info.psq) == 0]
    if len(rel_ref) != 1:
        check.fail(f"no relative reference mass PSQ0_{ref}_ref [{req.units.interacting}]")
    else:
        ok, worst = _close(_array(rel_ref[0]), np.ones_like(m), req)
        check.evidence["relative_reference_max_abs_dev_from_1"] = worst
        if not ok:
            check.fail(f"wrong reference: {rel_ref[0].observable_info.name} deviates from 1 by "
                       f"{worst:.3g}; relative energies are not in {ref} units")
    worst_all, verified = 0.0, 0
    for key, s in [*ens.levels.items(),
                   *((("single", v.observable_info.particle, int(v.observable_info.psq)), v)
                     for v in ens.support.values() if v.observable_info.ref_particle)]:
        info = s.observable_info
        if info.ref_particle != req.units.interacting:
            check.fail(f"{info.name}: unit {_unit(info)!r}, expected {req.units.interacting!r}")
            continue
        absolute = ens.absolute.get(key)
        if absolute is None:
            check.fail(f"{info.name}: no absolute-unit counterpart in the source to verify its "
                       f"normalization")
            continue
        ok, worst = _close(_array(s) * m, _array(absolute), req)
        worst_all, verified = max(worst_all, worst), verified + 1
        if not ok:
            check.fail(f"{info.name}: relative x m_{ref} differs from "
                       f"{absolute.observable_info.name} by up to {worst:.3g} (replica-wise)")
    check.evidence.update({"reference": f"PSQ0_{ref}", "verified_arrays": verified,
                           "max_abs_diff_relative_times_reference_vs_absolute": worst_all,
                           "rtol": req.checks.rtol, "atol": req.checks.atol})


def _align(ens: _Ensemble, req: KbfitInputRequest) -> None:
    """One sampling, the requested one; replica-wise kinematics tie every array together.

    ``ecm = sqrt(elab^2 - P^2)`` and ``delab = elab - sum_NI sqrt(m_i^2 + p_i^2)``,
    in reference units with ``P^2 = (2 pi / L)^2 psq / m_ref^2`` per replica.
    A shuffled replica order in any one of a level's arrays, or in the
    reference mass, breaks these identities.
    """
    from sigmondsamplings.info import SamplingInfo

    check = ens.checks["sample_alignment"]
    check.ran = True
    want = SamplingInfo(req.sampling.method, req.sampling.num_resamplings,
                        seed=req.sampling.seed, boot_skip=req.sampling.boot_skip)
    seen = Counter(str(s.sampling_info) for s in ens.exported())
    check.evidence["sampling"] = dict(seen)
    if len(seen) > 1:
        check.fail(f"mixed sampling within the ensemble: {dict(seen)}")
    for s in ens.exported():
        if s.sampling_info != want:
            check.fail(f"{s.observable_info.name}: sampling {s.sampling_info} differs from the "
                       f"requested {want}")
            break
    for s in ens.exported():
        x = _array(s)
        if x.shape != (want.num_resamplings + 1,):
            check.fail(f"{s.observable_info.name}: {x.shape} samples, expected "
                       f"({want.num_resamplings + 1},)")
        elif not np.all(np.isfinite(x)):
            check.fail(f"{s.observable_info.name}: non-finite samples")
    if check.failures:
        return
    ref = req.units.reference.particle
    m = _array(ens.absolute[("single", ref, 0)])
    unit_p2 = (2 * np.pi / ens.ensemble_info.spatial_extent) ** 2 / m**2
    rel_mass = {s.observable_info.particle: _array(s) for s in ens.support.values()
                if s.observable_info.ref_particle and int(s.observable_info.psq) == 0}
    worst = {"ecm_vs_elab": 0.0, "delab_vs_elab": 0.0}
    tied = 0
    for key in ens.order:
        psq = key[0]
        elab = ens.levels.get((*key, "elab"))
        if elab is None:
            continue
        e = _array(elab)
        name = elab.observable_info.name
        if (*key, "ecm") in ens.levels:
            ok, d = _close(np.sqrt(e**2 - unit_p2 * psq), _array(ens.levels[(*key, "ecm")]), req)
            worst["ecm_vs_elab"] = max(worst["ecm_vs_elab"], d)
            tied += 1
            if not ok:
                check.fail(f"{name}: ecm != sqrt(elab^2 - P^2) replica-wise (max |diff| {d:.3g}); "
                           f"misaligned replicas or frame")
        if (*key, "delab") in ens.levels:
            ni = elab.observable_info.ni_particles
            missing = sorted({p.name for p in ni} - set(rel_mass))
            if missing:
                check.fail(f"{name}: no relative psq=0 mass for NI particle(s) {missing}")
                continue
            free = sum(np.sqrt(rel_mass[p.name] ** 2 + unit_p2 * p.psq) for p in ni)
            ok, d = _close(e - free, _array(ens.levels[(*key, "delab")]), req)
            worst["delab_vs_elab"] = max(worst["delab_vs_elab"], d)
            if not ok:
                check.fail(f"{name}: delab != elab - sum_NI E_free replica-wise "
                           f"(max |diff| {d:.3g}); misaligned replicas or NI assignment")
    check.evidence.update({"levels_tied_by_kinematics": tied,
                           **{f"max_abs_diff_{k}": v for k, v in worst.items()}})


def _covariance(ens: _Ensemble, req: KbfitInputRequest) -> None:
    """Selected-``ecm`` covariance in kbfit's residual order: finite, symmetric, full rank."""
    from sigmondsamplings.stats import analyzer_for

    check = ens.checks["covariance"]
    check.ran = True
    rows = [ens.levels[(*k, "ecm")] for k in ens.order]
    replicas = np.stack([_array(s)[1:] for s in rows])
    scale = analyzer_for(rows[0].sampling_info).variance_scale(replicas.shape[1])
    cov = np.atleast_2d(np.cov(replicas, ddof=1)) * scale
    check.evidence.update({"n": len(rows), "variance_scale": float(scale),
                           "estimator": "np.cov(resamplings, ddof=1) * variance_scale"})
    if not np.all(np.isfinite(cov)):
        check.fail("selected ecm covariance is not finite")
        return
    if not np.array_equal(cov, cov.T):
        check.fail("selected ecm covariance is not symmetric")
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        check.fail(f"selected ecm covariance ({len(rows)} levels) is not positive definite")
    eig = np.linalg.eigvalsh(cov)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    corr = cov / np.outer(sd, sd) if np.all(sd > 0) else cov
    blocks = {}
    for psq, irrep, lv in ens.order:
        blocks.setdefault(f"psq{psq}_{irrep}", []).append(
            float(_array(ens.levels[(psq, irrep, lv, "ecm")])[0]))
    check.evidence.update({
        "min_eigenvalue": float(eig.min()), "cond": float(eig.max() / eig.min())
        if eig.min() > 0 else float("inf"),
        "correlation_cond": float(np.linalg.cond(corr)),
        "digest": digest_bytes(np.ascontiguousarray(cov).tobytes()),
        "ecm_increasing_within_blocks": all(all(a < b for a, b in zip(v, v[1:]))
                                            for v in blocks.values()),
    })
    ens.covariance = cov


#: Checks after loading, in order. Each runs only if every earlier one passed.
_STEPS: dict[str, Callable[[_Ensemble, KbfitInputRequest], None]] = {
    "level_selection": _select,
    "normalization": _normalize,
    "sample_alignment": _align,
    "covariance": _covariance,
}


def _run_checks(ens: _Ensemble, req: KbfitInputRequest) -> None:
    _load(ens)
    for name, step in _STEPS.items():
        if not all(ens.checks[n].passed for n in CHECKS[:CHECKS.index(name)]):
            return
        step(ens, req)


def _check_across(ensembles: list[_Ensemble], req: KbfitInputRequest) -> None:
    """One sampling across ensembles (kbfit fits them jointly)."""
    seen = {}
    for ens in ensembles:
        if ens.observables:
            seen.setdefault(str(ens.observables[0].sampling_info), []).append(ens.spec.name)
    if len(seen) > 1:
        for ens in ensembles:
            check = ens.checks["sample_alignment"]
            check.ran = True
            check.fail(f"mixed sampling across ensembles: {seen}")


def _write_covariance(path: Path, ensembles: list[_Ensemble], unit: str) -> None:
    import h5py

    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp.h5")
    os.close(fd)
    tmp = Path(name)
    try:
        with h5py.File(tmp, "w") as h5:
            for ens in ensembles:
                g = h5.create_group(ens.spec.name)
                g.create_dataset("ecm_covariance", data=ens.covariance)
                g.create_dataset("order", data=np.array(
                    ens.order, dtype=[("psq", "i4"), ("irrep", "S16"), ("level_index", "i4")]))
                g["ecm_covariance"].attrs["unit"] = f"m_{unit}^2"
        os.chmod(tmp, 0o644)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
