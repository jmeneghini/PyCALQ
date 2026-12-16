"""Saved-results review: resolve a spectrum point, scan row or fit window to its evidence.

These loaders have no Dash imports. ``fvspec review``, notebooks and the Dash
app (:mod:`fvspec.app`) all call them, so every surface shows the same record.

Identities are immutable and explicit:

- a **fit key** is ``(scan_run, scan_index_sha256, fit_id)``: an exact run ID,
  the digest of the published scan index and the row's fit ID;
- a **spectrum point** carries the rotation artifact digest, pivot ID and typed
  observable key, plus the fit key of the choice it came from.

A loader verifies the published digest the first time it reads an artifact and
reads only the HDF5 group (one fit record, one rotated diagonal) it needs.
Small summaries are cached in a bounded LRU keyed by artifact digest and
selector, never by a user's or tab's selection, so concurrent viewers share
the cache without sharing state.

Saving goes through :mod:`fvspec.choices` (``make_choice``/``write_choices``),
the same policy as ``fvspec choose``; a save always writes a new file.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .errors import InputIdentityError, SelectionError, SpecError

FIT_SCHEMA = "fvspec.review-fit/1"
FAILED_STATUSES = ("replica-failures", "central-not-converged", "insufficient-dof",
                   "rejected-covariance", "nonpositive-normalization", "failed-central")


@dataclass(frozen=True)
class FitKey:
    """The immutable identity of one scan-index row."""

    scan_run: str
    scan_index_sha256: str
    fit_id: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> FitKey:
        return cls(value["scan_run"], value["scan_index_sha256"], value["fit_id"])


class BoundedCache:
    """A small thread-safe LRU of computed summaries."""

    def __init__(self, max_entries: int = 64):
        self.max_entries = max_entries
        self._items: OrderedDict[Hashable, Any] = OrderedDict()
        self._lock = threading.Lock()
        self.misses = 0

    def __len__(self) -> int:
        return len(self._items)

    def keys(self) -> list[Hashable]:
        with self._lock:
            return list(self._items)

    def get(self, key: Hashable, compute: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        value = compute()
        with self._lock:
            self.misses += 1
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
        return value


def snap(times: list[int], value: float) -> int:
    """The time coordinate nearest ``value`` (the earlier one on a tie)."""
    if not times:
        raise SelectionError("no time coordinates to snap to")
    return min(times, key=lambda t: (abs(t - value), t))


def snap_window(times: list[int], tmin: float, tmax: float) -> tuple[int, int]:
    """An inclusive window of actual time coordinates, endpoints ordered."""
    a, b = snap(times, tmin), snap(times, tmax)
    return (a, b) if a <= b else (b, a)


def category(status: str | None) -> str:
    """Display class of a window: complete, central-only, failed or untested."""
    if status is None:
        return "untested"
    if status in ("complete", "central-only"):
        return status
    return "failed"


def _estimate(row: dict[str, Any], name: str = "E") -> dict[str, Any]:
    p = (row.get("parameters") or {}).get(name)
    if p is not None:
        return {"parameter": name, "value": p["value"], "error": p.get("error")}
    central = (row.get("central") or {}).get("params") or {}
    return {"parameter": name, "value": central.get(name), "error": None}


def _flags(row: dict[str, Any]) -> list[str]:
    from .stages.scan import row_flags

    return row_flags(row)


class Review:
    """Read-only review of one project's published results (plus new choice files)."""

    def __init__(self, project, *, max_entries: int = 64):
        self.project = project
        self.cache = BoundedCache(max_entries)
        self._verified: set[tuple[str, str]] = set()
        self._lock = threading.Lock()

    # -- verified artifact access ------------------------------------------------

    def _exact_run(self, run_id: str, stage: str):
        run = self.project.run(run_id)
        if run.stage != stage or not run.is_published:
            raise SelectionError(f"{run_id!r} is not a published {stage} run")
        return run

    def _artifact(self, run, kind: str, *, expect_sha256: str | None = None):
        """The published path of ``kind``; its digest is checked once per process."""
        entry = run.artifact(kind)
        if expect_sha256 is not None and expect_sha256 != entry["sha256"]:
            raise InputIdentityError(f"run {run.run_id} {kind}: published digest "
                                     f"{entry['sha256']} is not the pinned {expect_sha256}")
        token = (str(run.paths.root / entry["path"]), entry["sha256"])
        with self._lock:
            done = token in self._verified
        path = run.artifact_path(kind, verify=not done)
        with self._lock:
            self._verified.add(token)
        return path, entry

    def _index(self, scan_run: str, expect_sha256: str | None = None):
        run = self._exact_run(scan_run, "scan")
        sha = run.artifact("scan-index")["sha256"]
        if expect_sha256 is not None and expect_sha256 != sha:
            raise InputIdentityError(f"scan {run.run_id}: scan index {sha} is not the pinned "
                                     f"{expect_sha256}")

        def load():
            path, _ = self._artifact(run, "scan-index")
            index = json.loads(path.read_text())
            return index, {r["fit_id"]: r for r in index["rows"]}
        index, by_id = self.cache.get(("scan-index", sha), load)
        return run, sha, index, by_id

    def fit_key(self, scan_selector: str, fit_id: str) -> FitKey:
        """The exact key of a row, from a scan selector (ID, label or prefix)."""
        run = self._exact_run(scan_selector, "scan")
        return FitKey(run.run_id, run.artifact("scan-index")["sha256"], fit_id)

    def _rotation(self, run_id: str):
        rotation = self._exact_run(run_id, "rotate")

        def load():
            science = rotation.resolved()["science"]
            entry = rotation.artifact("rotated-samplings")
            return {"run_id": rotation.run_id, "label": rotation.label,
                    "artifact_sha256": entry["sha256"], "pivot_id": entry["pivot_id"],
                    "file": str(rotation.paths.root / entry["path"]), "group": entry["group"],
                    "operators": list(entry["operators"]),
                    "times": [int(t) for t in entry["times"]],
                    "ensemble": dict(science["ensemble"]), "channel": dict(science["channel"]),
                    "pivot": {k: science["rotation"].get(k) for k in
                              ("td", "t0", "tN", "min_inv_condition")}}
        return rotation, self.cache.get(("rotation", rotation.run_id,
                                         rotation.artifact("rotated-samplings")["sha256"]), load)

    # -- fits ----------------------------------------------------------------------

    def fit_record(self, scan_run: str, fit_id: str) -> dict[str, Any] | None:
        """The fvspec fit record stored on one HDF5 group (only that group is read)."""
        import h5py

        from .stages.scan import RECORD_ATTR, REUSE_ATTR

        run = self._exact_run(scan_run, "scan")
        if not any(a["kind"] == "fit-parameters" for a in run.results["artifacts"]):
            return None
        sha = run.artifact("fit-parameters")["sha256"]

        def load():
            path, _ = self._artifact(run, "fit-parameters")
            with h5py.File(path, "r") as handle:
                if fit_id not in handle:
                    return None
                attrs = handle[fit_id].attrs
                out = {"record": json.loads(attrs[RECORD_ATTR])}
                if REUSE_ATTR in attrs:
                    out["reused_from"] = json.loads(attrs[REUSE_ATTR])
                return out
        return self.cache.get(("fit-record", sha, fit_id), load)

    def evidence(self, key: FitKey | dict[str, Any]) -> dict[str, Any]:
        """Everything a reviewer needs about one scan row, by its immutable key."""
        key = key if isinstance(key, FitKey) else FitKey.from_dict(key)
        run, sha, index, by_id = self._index(key.scan_run, key.scan_index_sha256)
        if run.run_id != key.scan_run:
            raise SelectionError(f"fit key scan_run {key.scan_run!r} is not an exact run ID "
                                 f"(it selects {run.run_id})")
        row = by_id.get(key.fit_id)
        if row is None:
            raise SelectionError(f"fit {key.fit_id!r} is not in scan {run.run_id}")
        rot = index["rotation"]
        _, rotation = self._rotation(rot["run_id"])
        if rotation["artifact_sha256"] != rot["sha256"] or rotation["pivot_id"] != rot["pivot_id"]:
            raise InputIdentityError(f"scan {run.run_id}: rotation {rot['run_id']} no longer "
                                     f"publishes {rot['sha256']}")
        stored = self.fit_record(run.run_id, key.fit_id) if "hdf5" in row else None
        params_entry = (run.artifact("fit-parameters")
                        if "hdf5" in row else None)
        records_entry = run.artifact("fit-records") if "hdf5" in row else None
        resampled = row.get("resampled")
        reuse = row.get("reuse_check")
        return {
            "schema": FIT_SCHEMA,
            "key": key.to_dict(),
            "scan": {"run_id": run.run_id, "label": run.label, "index_sha256": sha},
            "rotation": {k: rotation[k] for k in ("run_id", "label", "artifact_sha256",
                                                  "pivot_id", "file", "group", "pivot")},
            "ensemble": rotation["ensemble"], "channel": rotation["channel"],
            "observable": row["observable"], "level": row["level"],
            "component": row.get("component"), "kind": row.get("kind"),
            "model": row["model"], "params": row.get("params"), "tmin": row["tmin"],
            "tmax": row["tmax"], "times": row["times"], "purpose": row.get("purpose"),
            "settings_fingerprint": row.get("settings_fingerprint"),
            "covariance_policy": row.get("covariance_policy"), "covariance": row.get("covariance"),
            "normalization": row.get("normalization"),
            "status": row["status"], "category": category(row["status"]),
            "reason": row.get("reason"), "dof": row.get("dof"),
            "central": row.get("central"),
            "central_trials": len(row.get("central_trials") or []),
            "replicas": None if resampled is None else {
                k: resampled.get(k) for k in ("replicas", "failed_replicas", "error_available",
                                              "slot0_success", "slot0_chi2",
                                              "replica_messages")},
            "estimate": _estimate(row), "parameters": row.get("parameters"),
            "derived": row.get("derived"), "diagnostics": row.get("diagnostics"),
            "hdf5": None if "hdf5" not in row else {
                "parameters_file": str(run.paths.root / params_entry["path"]),
                "parameters_sha256": params_entry["sha256"],
                "records_file": str(run.paths.root / records_entry["path"]),
                "records_sha256": records_entry["sha256"], "group": row["hdf5"]["group"]},
            "fit_record": None if stored is None else stored["record"],
            "reused_from": row.get("reused_from"),
            "reuse_check": None if reuse is None else {
                k: reuse.get(k) for k in ("decision", "delta_chi2", "delta_E", "rule", "flags")},
            "flags": _flags(row), "ambiguity": row.get("ambiguity"),
            "choices": self.pinning_choices(key),
        }

    # -- choices -------------------------------------------------------------------

    def _choice_files(self) -> list[tuple[str, Any, str]]:
        """``(name, ChoicesFile, sha256)`` for every parseable choices file."""
        from .identity import file_digest
        from .specs import ChoicesFile, load_spec

        out = []
        directory = self.project.paths.choices
        for path in sorted(directory.glob("*.toml")) if directory.is_dir() else []:
            sha = file_digest(path)
            try:
                doc = self.cache.get(("choices-file", sha), lambda p=path: load_spec(ChoicesFile, p))
            except SpecError:
                continue
            out.append((path.stem, doc, sha))
        return out

    def choice_names(self) -> list[str]:
        return [name for name, _, _ in self._choice_files()]

    def pinning_choices(self, key: FitKey) -> list[dict[str, Any]]:
        """Choices files whose choice pins exactly this fit (scan run, index digest, fit ID)."""
        out = []
        for name, doc, sha in self._choice_files():
            for c in doc.choices:
                if c.scan_run == key.scan_run and c.fit_id == key.fit_id:
                    out.append({"name": name, "file_sha256": sha, "status": c.status,
                                "reviewer": c.reviewer, "qualification": c.qualification,
                                "acknowledged": list(c.acknowledged),
                                "index_pin_matches": c.scan_index_sha256 == key.scan_index_sha256})
        return out

    def level_choice(self, name: str, observable: str) -> dict[str, Any] | None:
        """The choice a file makes for one observable, unverified (for view state)."""
        for n, doc, sha in self._choice_files():
            if n == name:
                for c in doc.choices:
                    if c.observable == observable:
                        return {"name": n, "file_sha256": sha, **c.model_dump(exclude_none=True)}
                return None
        raise SelectionError(f"no choices file {name!r}")

    # -- spectra -------------------------------------------------------------------

    def sources(self) -> list[dict[str, Any]]:
        """Spectra to review: published exports and choices files, with ensemble/channel."""
        out = []
        for run in self.project.runs():
            if not (run.is_frozen and run.stage == "export" and run.is_published):
                continue
            meta = self._export_meta(run)
            out.append({"source": f"export:{run.run_id}", "kind": "export",
                        "label": run.label or run.run_id, "ensemble": meta["ensemble"]["id"],
                        "channel": _channel(meta["channel"])})
        for name, doc, _ in self._choice_files():
            try:
                _, rotation = self._rotation(doc.choices[0].rotation_run)
            except Exception:  # noqa: BLE001 - a broken file stays listed by name only
                out.append({"source": f"choices:{name}", "kind": "choices", "label": name,
                            "ensemble": None, "channel": None})
                continue
            out.append({"source": f"choices:{name}", "kind": "choices", "label": name,
                        "ensemble": rotation["ensemble"]["id"],
                        "channel": _channel(rotation["channel"])})
        return out

    def _export_meta(self, run) -> dict[str, Any]:
        sha = run.artifact("spectrum-metadata")["sha256"]

        def load():
            path, _ = self._artifact(run, "spectrum-metadata")
            return json.loads(path.read_text())
        return self.cache.get(("spectrum-metadata", sha), load)

    def spectrum(self, source: str) -> dict[str, Any]:
        """The points of a published export (``export:RUN``) or a choices file (``choices:NAME``).

        Each point's ``key`` is its immutable identity; ``fit`` is the fit key
        the app and CLI resolve on a click.
        """
        kind, _, selector = source.partition(":")
        if kind == "export":
            return self._export_spectrum(self._exact_run(selector, "export"))
        if kind == "choices":
            return self._choices_spectrum(selector)
        raise SelectionError(f"spectrum source {source!r}: use export:RUN or choices:NAME")

    def _export_spectrum(self, run) -> dict[str, Any]:
        meta = self._export_meta(run)
        rot = meta["rotation"]
        points = []
        for e in meta["levels"]:
            key = _point_key(rot["sha256"], rot["pivot_id"], e["observable"], e["scan_run"],
                             e["scan_index_sha256"], e["fit_id"])
            points.append({"key": key, "fit": FitKey(e["scan_run"], e["scan_index_sha256"],
                                                     e["fit_id"]).to_dict(),
                           "rot_idx": e["rot_idx"], "observable": e["observable"],
                           "status": e["status"], "estimate": e["estimate"],
                           "model": e["model"], "tmin": e["tmin"], "tmax": e["tmax"],
                           "qualification": e.get("qualification"),
                           "acknowledged": e.get("acknowledged", []),
                           "reused": "reused_from" in e})
        return {"source": {"kind": "export", "run_id": run.run_id, "label": run.label,
                           "metadata_sha256": run.artifact("spectrum-metadata")["sha256"],
                           "choices": meta["choices"]},
                "ensemble": meta["ensemble"], "channel": meta["channel"],
                "rotation": rot, "points": points,
                "unselected": [{"rot_idx": u["rot_idx"], "observable": u["observable"],
                                "rationale": u.get("rationale")} for u in meta["unselected"]],
                "display_order": meta["display_order"]}

    def _choices_spectrum(self, name: str) -> dict[str, Any]:
        from .choices import load_choices
        from .identity import file_digest

        path = self.project.paths.choice(name)
        sha = file_digest(path)
        loaded = self.cache.get(("choices-resolved", sha), lambda: load_choices(self.project, name))
        points, unselected, rotation = [], [], None
        for c in loaded["file"].choices:
            rotation = rotation or self._rotation(c.rotation_run)[1]
            if c.status == "unset":
                unselected.append({"rot_idx": c.level, "observable": c.observable,
                                   "rationale": c.rationale})
                continue
            key = _point_key(c.rotation_artifact_sha256, c.pivot_id, c.observable, c.scan_run,
                             c.scan_index_sha256, c.fit_id)
            points.append({"key": key,
                           "fit": FitKey(c.scan_run, c.scan_index_sha256, c.fit_id).to_dict(),
                           "rot_idx": c.level, "observable": c.observable, "status": c.status,
                           "estimate": c.estimate.model_dump(), "model": c.model,
                           "tmin": c.tmin, "tmax": c.tmax, "qualification": c.qualification,
                           "acknowledged": list(c.acknowledged),
                           "reused": "reused_from" in loaded["resolved"][c.observable].row,
                           "review_required": loaded["resolved"][c.observable].review_required})
        order = [p["rot_idx"] for p in sorted(points, key=lambda p: (p["estimate"]["value"],
                                                                     p["rot_idx"]))]
        return {"source": {"kind": "choices", "name": name, "file_sha256": sha,
                           "policy": loaded["file"].policy,
                           "review_required": loaded["review_required"]},
                "ensemble": rotation["ensemble"] if rotation else None,
                "channel": rotation["channel"] if rotation else None,
                "rotation": None if rotation is None else {
                    "run_id": rotation["run_id"], "sha256": rotation["artifact_sha256"],
                    "pivot_id": rotation["pivot_id"]},
                "points": points, "unselected": unselected, "display_order": order}

    def point_fit(self, spectrum: dict[str, Any], key: dict[str, Any]) -> FitKey:
        """The fit key of the point whose immutable ``key`` was clicked."""
        hits = [p for p in spectrum["points"] if p["key"] == key]
        if len(hits) != 1:
            raise SelectionError(f"{len(hits)} points match {key}")
        return FitKey.from_dict(hits[0]["fit"])

    # -- correlator diagonal and effective energy ---------------------------------------

    def diagonal(self, rotation_run: str, observable: str) -> dict[str, Any]:
        """Central values, errors and forward effective energy of one rotated diagonal.

        Reads only that diagonal's cells from the rotated HDF5. Times where any
        sample of the effective energy fails are returned in ``failed_times``
        and have no error.
        """
        rotation_handle, rotation = self._rotation(rotation_run)

        def load():
            from sigmondsamplings.correlators import effective_energy, effective_time_offset
            from slat.correlators import parse_operator
            from slat.io import SigmondLoader

            path, entry = self._artifact(rotation_handle, "rotated-samplings")
            op = parse_operator(observable)
            if str(op) not in entry["operators"]:
                raise SelectionError(f"{observable!r} is not a rotated level of "
                                     f"{rotation_handle.run_id}")
            # Building the file's index is the slow step (~10 s for the 15 MB MDWF file);
            # keep one per artifact digest. Reads through it are serialized.
            index, lock = self.cache.get(
                ("rotated-index", entry["sha256"]),
                lambda: (SigmondLoader(str(path), group=entry["group"]).correlators,
                         threading.Lock()))
            with lock:
                view = index.matrix([op]).correlator(op, op).to_real().ts
            stored = np.asarray(view.times)
            ts = view.window(stored.min(), stored.max())
            times = [int(t) for t in np.asarray(ts.coords["time"])]
            eff = effective_energy(ts, kind="forward", step=1, on_fail="nan")
            samples = np.asarray(eff.data, dtype=float)
            failed = np.isnan(samples).any(axis=-1)
            with np.errstate(invalid="ignore"):
                err = np.asarray(eff.error, dtype=float)
            eff_times = [int(t) for t in np.asarray(eff.coords["time"])]
            return {
                "rotation_run": rotation_handle.run_id, "artifact_sha256": entry["sha256"],
                "observable": str(op), "times": times,
                "correlator": {"value": _floats(ts.full_sample_value),
                               "error": _floats(ts.error)},
                "effective_energy": {
                    "times": eff_times, "value": _floats(samples[:, 0]),
                    "error": _floats(np.where(failed, np.nan, err)),
                    "failed_times": [t for t, f in zip(eff_times, failed, strict=True) if f],
                    "convention": {"kind": "forward", "step": 1,
                                   "plot_offset": effective_time_offset("forward", 1),
                                   "definition": "log(C(t)/C(t+1)), drawn at t + 1/2",
                                   "T": int(rotation["ensemble"]["T"])}},
            }
        return self.cache.get(("diagonal", rotation["artifact_sha256"], observable), load)

    # -- window scans ----------------------------------------------------------------

    def scan_grid(self, scan_run: str, level: int, model: str | None = None) -> dict[str, Any]:
        """Every tested window of one level (and model) in a published scan."""
        run, sha, index, _ = self._index(scan_run)
        _, rotation = self._rotation(index["rotation"]["run_id"])
        rows = [r for r in index["rows"] if r["level"] == level]
        if not rows:
            raise SelectionError(f"scan {run.run_id} has no rows for level {level}")
        models = sorted({r["model"] for r in rows})
        model = model or models[0]
        cells = []
        for r in rows:
            if r["model"] != model:
                continue
            est = _estimate(r)
            central = r.get("central") or {}
            cells.append({"fit_id": r["fit_id"], "tmin": r["tmin"], "tmax": r["tmax"],
                          "status": r["status"], "category": category(r["status"]),
                          "E": est["value"], "E_error": est["error"], "Q": central.get("Q"),
                          "chi2_per_dof": central.get("chi2_per_dof"),
                          "flags": _flags(r), "reused": "reused_from" in r,
                          "purpose": r.get("purpose"), "reason": r.get("reason")})
        return {"scan_run": run.run_id, "scan_index_sha256": sha, "level": level,
                "observable": rows[0]["observable"], "model": model, "models": models,
                "rotation_run": rotation["run_id"], "times": rotation["times"],
                "tmins": sorted({c["tmin"] for c in cells}),
                "tmaxs": sorted({c["tmax"] for c in cells}), "cells": cells}

    def window_state(self, grid: dict[str, Any], tmin: float, tmax: float, *,
                     choices: str | None = None) -> dict[str, Any]:
        """Snap a candidate window and report saved-vs-untested and the choice state."""
        a, b = snap_window(grid["times"], tmin, tmax)
        cell = next((c for c in grid["cells"] if c["tmin"] == a and c["tmax"] == b), None)
        state: dict[str, Any] = {"tmin": a, "tmax": b, "model": grid["model"],
                                 "tested": cell is not None,
                                 "category": category(cell and cell["status"]),
                                 "fit": None if cell is None else FitKey(
                                     grid["scan_run"], grid["scan_index_sha256"],
                                     cell["fit_id"]).to_dict(),
                                 "cell": cell, "choice": None, "choice_state": "none"}
        if choices:
            current = self.level_choice(choices, grid["observable"])
            if current is not None:
                same = (current.get("scan_run") == grid["scan_run"]
                        and current.get("fit_id") == (cell or {}).get("fit_id"))
                state["choice"] = current
                state["choice_state"] = (current["status"] if same or current["status"] == "unset"
                                         else f"other-window ({current['status']})")
        return state

    # -- stability -----------------------------------------------------------------

    def stability(self, compare_selector: str) -> dict[str, Any]:
        """The published stability comparison, with matches, overlaps and missing modes."""
        from .stages import compare

        run = self._exact_run(compare_selector, "compare")
        sha = run.artifact("comparison")["sha256"]

        def load():
            path, _ = self._artifact(run, "comparison")
            doc = json.loads(path.read_text())
            out = compare.view(doc)
            out["comparison_sha256"] = sha
            for item, c in zip(out["candidates"], doc["candidates"], strict=True):
                item["matching"] = c.get("matching", [])
                item["missing_reasons"] = c.get("missing_reasons")
                item["warnings"] = c.get("warnings")
                item["pivot_id"] = c.get("pivot_id")
                for f, raw in zip(item["fits"], c.get("fits", []), strict=True):
                    f["paired"] = raw.get("paired")
                    f["baseline_fit"] = _side_key(raw.get("baseline"))
                    f["candidate_fit"] = _side_key(raw.get("candidate"))
            return out
        return self.cache.get(("comparison", sha), load)

    def compare_runs(self) -> list[dict[str, Any]]:
        return [{"run_id": r.run_id, "label": r.label} for r in self.project.runs()
                if r.is_frozen and r.stage == "compare" and r.is_published]

    # -- saving ----------------------------------------------------------------------

    def save_choice(self, name: str, *, reviewer: str, fit: FitKey | dict | None = None,
                    unset_level: int | None = None, scan_run: str | None = None,
                    status: str = "chosen", rationale: str | None = None,
                    qualification: str | None = None, acknowledge: list[str] | None = None,
                    base: str | None = None) -> dict[str, Any]:
        """Write a NEW ``choices/<name>.toml`` through the ``fvspec choose`` policy.

        The new file holds ``base``'s other choices (each re-validated under the
        current policy) plus this one, replacing ``base``'s choice for the same
        observable. An existing name is refused; nothing is overwritten. Returns
        the written path and the choice as the CLI resolves it from the file.
        """
        from .choices import (
            POLICY,
            load_choices,
            make_choice,
            make_unset_choice,
            validate_choice,
            write_choices,
        )

        if not name or "/" in name or name.endswith(".toml"):
            raise SpecError(f"choices name {name!r}: give a plain name")
        if self.project.paths.choice(name).exists():
            raise SpecError(f"{self.project.paths.choice(name)} already exists; write a new "
                            f"choices file")
        if not (reviewer or "").strip():
            raise SpecError("a reviewer is required")
        if fit is not None:
            fit = fit if isinstance(fit, FitKey) else FitKey.from_dict(fit)
            run, sha, _, _ = self._index(fit.scan_run, fit.scan_index_sha256)
            if run.run_id != fit.scan_run:
                raise SelectionError(f"fit key scan_run {fit.scan_run!r} is not an exact run ID")
            new = make_choice(self.project, fit.scan_run, fit.fit_id, reviewer=reviewer,
                              status=status, rationale=rationale or None,
                              qualification=qualification or None, acknowledge=acknowledge)
            if new.scan_index_sha256 != fit.scan_index_sha256:
                raise InputIdentityError(f"scan index changed while saving {fit.fit_id}")
        elif unset_level is not None and scan_run is not None:
            if not (rationale or "").strip():
                raise SpecError("an unset choice needs a rationale")
            new = make_unset_choice(self.project, scan_run, unset_level, reviewer=reviewer,
                                    rationale=rationale)
        else:
            raise SpecError("give a fit key, or an unset level with its scan run")
        others = []
        if base:
            _, doc = self.project.load("choices", base)
            for c in doc.choices:
                if c.observable == new.observable:
                    continue
                try:
                    validate_choice(self.project, c, policy=POLICY)
                except Exception as exc:  # noqa: BLE001 - reported with the observable
                    raise SpecError(f"base {base!r}: choice {c.observable} does not pass the "
                                    f"current policy ({exc}); review it first") from exc
                others.append(c)
        path = write_choices(self.project, name, sorted([*others, new], key=lambda c: c.level))
        loaded = load_choices(self.project, name)
        resolved = loaded["resolved"][new.observable]
        return {"written": str(path), "name": name, "observable": new.observable,
                "choice": new.model_dump(exclude_none=True),
                "resolved": None if resolved is None else resolved.to_dict(),
                "review_required": loaded["review_required"], "base": base,
                "count": len(loaded["file"].choices)}


# -- pure helpers used by the app and CLI ------------------------------------------------


def _floats(values) -> list[float | None]:
    arr = np.atleast_1d(np.asarray(values, dtype=float))
    return [None if not np.isfinite(x) else float(x) for x in arr]


def _channel(channel: dict[str, Any]) -> str:
    return (f"{channel.get('isospin')} S={channel.get('strangeness')} "
            f"P^2={channel.get('momentum_squared')} {channel.get('irrep')}")


def _point_key(rotation_sha256, pivot_id, observable, scan_run, index_sha256, fit_id):
    return {"rotation_artifact_sha256": rotation_sha256, "pivot_id": pivot_id,
            "observable": observable, "scan_run": scan_run, "scan_index_sha256": index_sha256,
            "fit_id": fit_id}


def _side_key(side: dict[str, Any] | None) -> dict[str, Any] | None:
    if not side:
        return None
    return {k: side.get(k) for k in ("scan_run", "fit_id", "rotation_run", "pivot_id")}


def fit_curve(evidence: dict[str, Any], diagonal: dict[str, Any]) -> dict[str, Any] | None:
    """The central model on the window, its effective energy, and residuals.

    The scan fits ``C(t)/C(tmin)``; the model is scaled back by the recorded
    normalization. Residuals are ``(C - model)/sigma_C`` at the window's times.
    Returns None when the fit has no parameters (failed before a central fit).
    """
    from .models import exponential

    names = evidence.get("params") or []
    params = evidence.get("parameters") or {}
    central = (evidence.get("central") or {}).get("params") or {}
    values = [params[n]["value"] if n in params else central.get(n) for n in names]
    norm = evidence.get("normalization") or {}
    if not names or any(v is None for v in values) or not norm.get("scale"):
        return None
    T = diagonal["effective_energy"]["convention"]["T"]
    times = np.asarray(evidence["times"], dtype=float)
    model = norm["scale"] * exponential(times, np.asarray(values), form=evidence["model"],
                                        start=evidence["tmin"], T=T)
    data_t = diagonal["times"]
    corr = dict(zip(data_t, diagonal["correlator"]["value"], strict=True))
    err = dict(zip(data_t, diagonal["correlator"]["error"], strict=True))
    residuals = [None if corr.get(int(t)) is None or not err.get(int(t))
                 else (corr[int(t)] - m) / err[int(t)] for t, m in zip(times, model, strict=True)]
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = np.log(model[:-1] / model[1:])
    return {"times": [int(t) for t in times], "model": _floats(model),
            "effective_times": [int(t) for t in times[:-1]], "effective": _floats(eff),
            "residuals": residuals, "parameters": dict(zip(names, values, strict=True))}
