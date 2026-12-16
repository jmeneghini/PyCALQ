"""The export stage: an SS-native spectroscopy artifact from reviewed choices.

Writes, for every chosen fit, the leading-energy sampling (all slots, in the
common replica order of the rotation) as an ``EnergyObsInfo`` keyed by its ROT
index, plus a JSON sidecar with conventions, choice status, qualifications,
display order and provenance, and a static HTML scan review. Validation reads
the HDF5 back with slat and reproduces every estimate and error.
"""

from __future__ import annotations

import html
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import InputIdentityError, PublicationConflict
from ..identity import file_digest
from ..paths import AttemptPaths
from ..runs import RunHandle
from .common import _Checks, _clean, _now, finish_report, run_attempt, validate_common
from .scan import jackknife_error, load_index, row_flags, values_key

METADATA_SCHEMA = "fvspec.spectrum-metadata/1"


def _verify_inputs(manifest: dict[str, Any]) -> None:
    for entry in manifest["inputs"]:
        digest = file_digest(Path(entry["locator"]))
        if digest != entry["sha256"]:
            raise InputIdentityError(f"export input {entry['role']} {entry['locator']} digest "
                                     f"{digest} differs from frozen {entry['sha256']}")


def _require_energy(science: dict[str, Any]) -> None:
    """Replay defense: every exported entry is the leading energy E, never A, B, gap or E1."""
    other = [(e["rot_idx"], e["estimate"]["parameter"]) for e in science["entries"]
             if e["estimate"]["parameter"] != "E"]
    if other:
        listed = ", ".join(f"rot {rot}: {param}" for rot, param in other)
        raise InputIdentityError(f"export entries are not energies ({listed}); the spectrum "
                                 f"holds only E")


def _review_html(run: RunHandle, science: dict[str, Any]) -> str:
    chosen = {(e["scan_run"], e["fit_id"]): e for e in science["entries"]}
    unselected = {e["rot_idx"]: e for e in science["unselected"]}
    scans = sorted({e["scan_run"] for e in science["entries"]})
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'>",
             f"<title>fvspec scan review: {html.escape(science['choices']['name'])}</title>",
             "<style>body{font-family:sans-serif;margin:1.5em}table{border-collapse:collapse;"
             "margin-bottom:1.5em}td,th{border:1px solid #bbb;padding:2px 6px;font-size:13px}"
             "tr.chosen{background:#dff0d8;font-weight:bold}tr.screened{color:#888}"
             "th{background:#eee}</style></head><body>",
             f"<h1>Scan review: {html.escape(science['choices']['name'])}</h1>",
             f"<p>Export run {html.escape(run.run_id)}; rotation "
             f"{html.escape(science['rotation']['run_id'])}; pivot "
             f"{html.escape(science['rotation']['pivot_id'][:16])}&hellip;. Energies in lattice "
             "units; errors are ordinary jackknife errors and are absent for windows that were "
             "screened or failed.</p>",
             "<h2>Chosen spectrum (display order)</h2><table><tr><th>order</th><th>ROT</th>"
             "<th>fit</th><th>aE</th><th>status</th><th>qualification</th><th>rationale</th>"
             "</tr>"]
    by_rot = {e["rot_idx"]: e for e in science["entries"]}
    for i, rot in enumerate(science["display_order"]):
        e = by_rot[rot]
        parts.append(f"<tr><td>{i}</td><td>{rot}</td><td>{html.escape(e['fit_id'])}</td>"
                     f"<td>{e['estimate']['value']:.6f} &plusmn; {e['estimate']['error']:.6f}</td>"
                     f"<td>{html.escape(e['status'])}</td>"
                     f"<td>{html.escape(e.get('qualification') or '')}</td>"
                     f"<td>{html.escape(e.get('rationale') or '')}</td></tr>")
    parts.append("</table>")
    if unselected:
        parts.append("<h2>Unselected ROT levels</h2><table><tr><th>ROT</th><th>rationale</th></tr>")
        for rot, e in sorted(unselected.items()):
            parts.append(f"<tr><td>{rot}</td><td>{html.escape(e.get('rationale') or '')}</td></tr>")
        parts.append("</table>")
    for scan_run in scans:
        index = load_index(run.project.run(scan_run))
        parts.append(f"<h2>All windows of scan {html.escape(scan_run)}</h2>")
        for level in sorted({r["level"] for r in index["rows"]}):
            note = (" (unselected)" if level in unselected else "")
            parts.append(f"<h3>ROT {level}{note}</h3><table><tr><th>fit</th><th>purpose</th>"
                         "<th>status</th><th>aE</th><th>chi2/dof</th><th>Q</th>"
                         "<th>flags</th><th>reason / origin</th></tr>")
            for r in (r for r in index["rows"] if r["level"] == level):
                central = r.get("central", {})
                e = r.get("parameters", {}).get("E")
                if e is not None and "error" in e:
                    energy = f"{e['value']:.6f} &plusmn; {e['error']:.6f}"
                elif central:
                    energy = f"{central['params']['E']:.6f} (central only)"
                else:
                    energy = ""
                flags = row_flags(r)
                diag = r.get("diagnostics", {})
                flags += [k for k in ("leading_candidate", "both_states_resolved") if diag.get(k)]
                origin = r.get("reason", "")
                if "reused_from" in r:
                    origin = f"reused from {r['reused_from']['run_id']}"
                cls = ("chosen" if (scan_run, r["fit_id"]) in chosen else
                       "screened" if r["status"] != "complete" else "")
                q = f"{central['Q']:.3g}" if central else ""
                chi = f"{central['chi2_per_dof']:.3f}" if central else ""
                parts.append(f"<tr class='{cls}'><td>{html.escape(r['fit_id'])}</td>"
                             f"<td>{html.escape(r.get('purpose', ''))}</td>"
                             f"<td>{html.escape(r['status'])}</td><td>{energy}</td>"
                             f"<td>{chi}</td><td>{q}</td><td>{', '.join(flags)}</td>"
                             f"<td>{html.escape(origin)}</td></tr>")
            parts.append("</table>")
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"


def _compute(run: RunHandle, attempt: AttemptPaths) -> tuple[list[dict], dict[str, Any]]:
    import h5py
    from slat.energy import EnergyObsInfo, SectorInfo, SingleEnsembleEnergyCollection
    from slat.io import SigmondLoader, SigmondWriter
    from slat.sampling import SamplingInfo, SigmondSampling

    manifest = run.manifest
    science = run.resolved()["science"]
    _require_energy(science)
    _verify_inputs(manifest)
    rotation = next(i for i in manifest["inputs"] if i["role"] == "rotation")
    params = {i["run_id"]: Path(i["locator"]) for i in manifest["inputs"]
              if i["role"] == "fit-parameters"}
    rot_index = SigmondLoader(rotation["locator"], group=rotation["group"]).correlators
    ens = rot_index.ensemble_info
    sampling_info = SamplingInfo.jackknife_for(ens)
    sector = SectorInfo(**science["sector"])
    checks = _Checks()
    checks.equal("ensemble", [ens.name, int(ens.spatial_extent), int(ens.temporal_extent)],
                 [science["ensemble"]["id"], science["ensemble"]["L"], science["ensemble"]["T"]])
    samplings, arrays = [], {}
    for e in science["entries"]:
        with h5py.File(params[e["scan_run"]], "r") as handle:
            data = handle[e["fit_id"]]["Values"][values_key("E")][:]
        arrays[e["rot_idx"]] = data
        checks.exact(f"rot{e['rot_idx']}:value_vs_choice", data[0], e["estimate"]["value"])
        checks.exact(f"rot{e['rot_idx']}:error_vs_choice", jackknife_error(data),
                     e["estimate"]["error"])
        checks.equal(f"rot{e['rot_idx']}:slots", int(data.size),
                     science["sampling"]["num_resamplings"] + 1)
        info = EnergyObsInfo(sector_info=sector, energy_type="elab", rot_idx=e["rot_idx"],
                             ensemble_info=ens)
        samplings.append(SigmondSampling(np.asarray(data, dtype=float), info, sampling_info))
    art = attempt.artifacts
    spectrum = art / "spectrum.hdf5"
    SigmondWriter(create_backups=False).write_hdf5(str(spectrum), samplings,
                                                   group=science["group"])
    metadata = {
        "schema": METADATA_SCHEMA, "run_id": run.run_id, "created": _now(),
        "hdf5": {"file": spectrum.name, "group": science["group"]},
        "ensemble": science["ensemble"], "channel": science["channel"],
        "sector": science["sector"], "sampling": science["sampling"],
        "rotation": science["rotation"], "choices": science["choices"],
        "conventions": science["conventions"],
        "levels": [{**e, "key": {"energy_type": "elab", "rot_idx": e["rot_idx"],
                                  "sector": science["sector"]}} for e in science["entries"]],
        "unselected": science["unselected"],
        "display_order": science["display_order"],
    }
    meta_file = art / "spectrum.json"
    meta_file.write_text(json.dumps(_clean(metadata), indent=2) + "\n")
    review = art / "scan_review.html"
    review.write_text(_review_html(run, science))

    # -- validation: read the closed HDF5 back with slat ----------------------
    loaded = SigmondLoader(str(spectrum), group=science["group"])
    observables = list(loaded.observables)
    by_rot = {s.observable_info.rot_idx: s for s in observables}
    checks.equal("roundtrip_rot_ids", sorted(by_rot), sorted(arrays))
    checks.equal("roundtrip_count", len(observables), len(arrays))
    for rot, data in arrays.items():
        s = by_rot.get(rot)
        if s is None:
            continue
        stored = np.asarray(s.data, dtype=float)
        checks.exact(f"rot{rot}:samples_roundtrip", stored, data)
        checks.exact(f"rot{rot}:error_from_stored_replicas", jackknife_error(stored),
                     jackknife_error(data))
        info = s.observable_info
        checks.equal(f"rot{rot}:metadata",
                     [info.energy_type, info.rot_idx, info.sector_info == sector,
                      info.ensemble_info.name, s.sampling_info == sampling_info],
                     ["elab", rot, True, ens.name, True])
    energies = loaded.energy_observables()
    checks.equal("energy_collection", isinstance(energies, SingleEnsembleEnergyCollection), True)
    reread = json.loads(meta_file.read_text())
    order = sorted(reread["levels"], key=lambda e: (e["estimate"]["value"], e["rot_idx"]))
    checks.equal("display_order", reread["display_order"], [e["rot_idx"] for e in order])
    checks.equal("display_order_separate_from_rot",
                 sorted(reread["display_order"]), sorted(arrays))

    upstream = [i["identity_digest"] for i in manifest["inputs"]]

    def artifact(kind, file, **extra):
        return {"kind": kind, "path": file.relative_to(run.paths.root).as_posix(),
                "sha256": file_digest(file), "bytes": file.stat().st_size, "upstream": upstream,
                **extra}

    artifacts = [artifact("spectrum", spectrum, group=science["group"],
                          format="sigmond-samplings-hdf5", levels=sorted(arrays)),
                 artifact("spectrum-metadata", meta_file, format="json", schema=METADATA_SCHEMA),
                 artifact("scan-review", review, format="html")]
    validation = {
        "schema_version": 1, "run_id": run.run_id, "attempt_id": attempt.id,
        "scope": "export: pinned fit samplings, SS-native HDF5 readback, estimates, metadata, "
                 "display order",
        "inputs": [{"name": i["name"], "sha256": i["sha256"],
                    "verified": "artifact-digest-at-execution"} for i in manifest["inputs"]],
        "counts": {"levels": len(arrays), "unselected": len(science["unselected"])},
        "checks": _clean(checks.items), "validated": _now(),
        "passed": checks.passed, "failed": checks.failures(),
    }
    return artifacts, validation


def execute(run: RunHandle, *, profile: dict[str, Any] | None = None,
            argv: list[str] | None = None,
            before_publish: Callable[[AttemptPaths], None] | None = None,
            accept_code_change: str | None = None) -> dict[str, Any]:
    return run_attempt(run, "export", _compute, profile=profile, argv=argv,
                       before_publish=before_publish,
                       accept_code_change=accept_code_change)


def link_export(run: RunHandle, name: str | None = None) -> Path:
    """Hard-link a published export into ``exports/<name>/`` (never overwrites)."""
    name = name or run.label or run.run_id
    dest = run.project.paths.exports / name
    if dest.exists():
        raise PublicationConflict(f"{dest} already exists")
    dest.mkdir(parents=True)
    for kind in ("spectrum", "spectrum-metadata", "scan-review"):
        src = run.artifact_path(kind)
        os.link(src, dest / src.name)
    (dest / "EXPORT").write_text(f"run_id = \"{run.run_id}\"\n"
                                 f"results_sha256 = \"{file_digest(run.paths.results)}\"\n")
    return dest


def validate_published(run: RunHandle) -> dict[str, Any]:
    report, check = validate_common(run)
    if not run.is_published:
        return finish_report(run, report)
    from slat.io import SigmondLoader

    meta = json.loads(run.artifact_path("spectrum-metadata").read_text())
    loaded = SigmondLoader(str(run.artifact_path("spectrum")), group=meta["hdf5"]["group"])
    by_rot = {s.observable_info.rot_idx: np.asarray(s.data, dtype=float)
              for s in loaded.observables}
    ok = sorted(by_rot) == sorted(e["rot_idx"] for e in meta["levels"])
    for e in meta["levels"]:
        data = by_rot.get(e["rot_idx"])
        ok = ok and data is not None and data[0] == e["estimate"]["value"] \
            and jackknife_error(data) == e["estimate"]["error"]
    check("spectrum_estimates", ok)
    return finish_report(run, report)
