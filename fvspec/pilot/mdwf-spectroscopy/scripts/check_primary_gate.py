"""Gates 3-4: the full fvspec primary scan, choices and export vs the archived study.

Compares, row by row (keyed by ROT, start, stop, form):

* the fvspec early-grid scan vs ``early_two_exp/scan.json`` (140 rows);
* the fvspec primary scan vs ``two_exp_primary/scan.json`` (408 rows):
  status (complete / screened), reuse origin, central fit (chi2, Q, params,
  all seed chi2 and energies, success, competing minima, boundary, rank, dof,
  condition, normalization), five-seed check of reused rows, parameter values
  and errors, E1, diagnostics, every sampling slot against the archived HDF5
  group in its original storage, and the per-replica records;
* every row of ``chosen_energies.csv`` against the choices file and the export;
* the export: SS-native readback, samples, estimates, display order, metadata.

Tolerance: relative 1e-12 for every number (the same arithmetic is expected to
reproduce bitwise); measured maxima are recorded per level.

Usage (inside a job, from the project root):
    python scripts/check_primary_gate.py EARLY PRIMARY CHOICES EXPORT_RUN --out FILE
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from fvspec import Project
from fvspec.stages import scan

ARCHIVE = Path("/latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/analysis/a12m375/"
               "fit_scans")
TOL = 1e-12
CENTRAL_KEYS = ("chi2", "Q")
DIAG_KEYS = ("energy_constrained", "leading_candidate", "both_states_resolved",
             "replica_boundary_count", "identifiable")


class Ledger:
    def __init__(self):
        self.checks: dict[str, dict] = {}
        self.rows: dict[str, list[dict]] = defaultdict(list)
        self.level_max: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        self.origin_differences: list[dict] = []

    def num(self, scope, level, name, measured, expected):
        m = np.asarray(measured, dtype=float)
        e = np.asarray(expected, dtype=float)
        if m.shape != e.shape:
            self.fail(scope, level, name, f"shape {m.shape} != {e.shape}")
            return
        if not m.size:
            return
        diff = np.abs(m - e)
        scale = np.maximum(np.abs(e), np.finfo(float).tiny)
        rel = float(np.max(diff / scale))
        self.level_max[scope][level] = max(self.level_max[scope][level], rel)
        if not rel <= TOL:
            self.fail(scope, level, name, f"max relative difference {rel:.3e}")

    def eq(self, scope, level, name, measured, expected):
        if measured != expected:
            self.fail(scope, level, name, f"{measured!r} != {expected!r}")

    def fail(self, scope, level, name, detail):
        self.rows[scope].append({"level": level, "check": name, "detail": detail})


def archived_rows(sub: str) -> dict[tuple, dict]:
    rows = json.loads((ARCHIVE / sub / "scan.json").read_text())
    return {(r["level"], r["start"], r["stop"], r["form"]): r for r in rows}


def fv_rows(run) -> dict[tuple, dict]:
    return {(r["level"], r["tmin"], r["tmax"], r["model"]): r
            for r in scan.load_index(run)["rows"]}


def compare_central(led, scope, level, tag, ours, theirs):
    c = ours["central"]
    for k in CENTRAL_KEYS:
        led.num(scope, level, f"{tag}:{k}", c[k], theirs[k])
    led.num(scope, level, f"{tag}:chi2_dof", c["chi2_per_dof"], theirs["chi2_dof"])
    names = sorted(theirs["params"])
    led.num(scope, level, f"{tag}:params", [c["params"][n] for n in names],
            [theirs["params"][n] for n in names])
    led.num(scope, level, f"{tag}:seed_chi2", c["seed_chi2"], theirs["seed_chi2"])
    led.num(scope, level, f"{tag}:seed_energies", c["seed_energies"], theirs["seed_energies"])
    led.eq(scope, level, f"{tag}:success", c["success"], theirs["success"])
    led.eq(scope, level, f"{tag}:competing", c["competing_minima"], theirs["competing_minima"])
    led.eq(scope, level, f"{tag}:boundary", c["boundary"], theirs["boundary"])


def compare_row(led, scope, key, ours, theirs, params_path, records_path, diag_keys, storage):
    level = key[0]
    tag = "/".join(map(str, key))
    if ours is None:
        led.fail(scope, level, tag, "missing in fvspec")
        return "missing"
    led.eq(scope, level, f"{tag}:dof", ours["dof"], theirs["dof"])
    led.eq(scope, level, f"{tag}:rank", ours["covariance"]["rank"], theirs["rank"])
    led.eq(scope, level, f"{tag}:whitening", ours["covariance"]["whitening_source"],
           theirs["whitening"])
    led.num(scope, level, f"{tag}:condition", ours["covariance"]["correlation_condition"],
            theirs["condition"])
    led.num(scope, level, f"{tag}:scale", ours["normalization"]["scale"], theirs["scale"])
    compare_central(led, scope, level, tag, ours, theirs)
    if "five_seed_check" in theirs:
        archived_origin = Path(theirs["storage"]).name
        if "reuse_check" in ours:
            led.eq(scope, level, f"{tag}:reuse_origin", archived_origin, "early_two_exp")
            compare_central(led, scope, level, f"{tag}:five_seed", {"central": ours[
                "reuse_check"]["central"]}, theirs["five_seed_check"])
        else:
            # The archive reused this row from its initial one-state study
            # (fit_scans/scan.json), which fvspec does not reproduce as a run. fvspec
            # refits it; every value, error, slot and record is still compared below,
            # and this run's central must also equal the archived five-seed check.
            led.eq(scope, level, f"{tag}:reuse_origin", archived_origin, "fit_scans")
            led.origin_differences.append({"row": tag, "archived_origin": archived_origin,
                                           "archived_group": theirs["group"],
                                           "fvspec": "refit"})
            compare_central(led, scope, level, f"{tag}:five_seed", ours,
                            theirs["five_seed_check"])
    archived_complete = "group" in theirs
    if not archived_complete:
        led.eq(scope, level, f"{tag}:status", ours["status"], "central-only")
        led.eq(scope, level, f"{tag}:no_error", "parameters" in ours, False)
        return "screened"
    led.eq(scope, level, f"{tag}:status", ours["status"], "complete")
    if ours["status"] != "complete":
        return "status-mismatch"
    names = list(theirs["parameters"])
    led.num(scope, level, f"{tag}:values", [ours["parameters"][n]["value"] for n in names],
            [theirs["parameters"][n]["value"] for n in names])
    led.num(scope, level, f"{tag}:errors", [ours["parameters"][n]["error"] for n in names],
            [theirs["parameters"][n]["error"] for n in names])
    led.num(scope, level, f"{tag}:library_errors",
            [ours["parameters"][n]["library_error"] for n in names],
            [theirs["parameters"][n]["error"] for n in names])
    if "derived_parameters" in theirs:
        e1, a1 = ours["derived"]["E1"], theirs["derived_parameters"]["E1"]
        led.num(scope, level, f"{tag}:E1", [e1["value"], e1["error"]], [a1["value"], a1["error"]])
    if "bound_counts" in theirs:
        led.eq(scope, level, f"{tag}:bound_counts", ours["diagnostics"]["bound_counts"],
               theirs["bound_counts"])
    for k in diag_keys:
        if k in theirs:
            led.eq(scope, level, f"{tag}:{k}", ours["diagnostics"][k], theirs[k])
    src = Path(theirs.get("storage") or storage)
    group = theirs["group"]
    with (h5py.File(params_path, "r") as fv,
          h5py.File(src / "fit_parameters.hdf5", "r") as ar):
        for n in names:
            a = fv[ours["fit_id"]]["Values"][scan.values_key(n)][:]
            b = ar[group]["Values"][scan.values_key(n)][:]
            led.eq(scope, level, f"{tag}:{n}_slots_bitwise",
                   bool(a.shape == b.shape and np.array_equal(a, b)), True)
            if not np.array_equal(a, b):
                led.num(scope, level, f"{tag}:{n}_slots", a, b)
    with (h5py.File(records_path, "r") as fv,
          h5py.File(src / "fit_records.hdf5", "r") as ar):
        o, t = fv[ours["fit_id"]], ar[group]
        led.eq(scope, level, f"{tag}:records_success", [bool(x) for x in o["Success"][:]],
               [bool(x) for x in t["Success"][:]])
        led.num(scope, level, f"{tag}:records_params", o["Params"][:], t["Params"][:])
        led.num(scope, level, f"{tag}:records_chi2", o["Chi2"][:], t["Chi2"][:])
    return "reused" if "reused_from" in ours else "refit"


def compare_scan(led, scope, run, sub, diag_keys):
    ours, theirs = fv_rows(run), archived_rows(sub)
    params = run.artifact_path("fit-parameters")
    records = run.artifact_path("fit-records")
    led.eq(scope, -1, "row_keys", sorted(ours), sorted(theirs))
    outcome = defaultdict(int)
    origins = defaultdict(int)
    for key, a in sorted(theirs.items()):
        kind = compare_row(led, scope, key, ours.get(key), a, params, records, diag_keys,
                           ARCHIVE / sub)
        outcome[kind] += 1
        if a.get("reused"):
            origin = Path(a["storage"]).name
            got = "reused" if "reused_from" in (ours.get(key) or {}) else "refit"
            origins[f"archive reused from {origin} -> fvspec {got}"] += 1
    return {"rows": len(theirs), "fvspec_rows": len(ours), "outcomes": dict(outcome),
            "reuse_origins": dict(origins)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("early")
    ap.add_argument("primary")
    ap.add_argument("choices")
    ap.add_argument("export")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    project = Project.discover()
    led = Ledger()
    early, primary = project.run(args.early), project.run(args.primary)
    summary = {
        "early": compare_scan(led, "early", early, "early_two_exp",
                              ("replica_boundary_count", "identifiable")),
        "primary": compare_scan(led, "primary", primary, "two_exp_primary", DIAG_KEYS),
    }
    # replica failures anywhere (the archive has none)
    failures = [r["fit_id"] for run in (early, primary) for r in scan.load_index(run)["rows"]
                if r.get("resampled", {}).get("failed_replicas")]
    summary["replica_failures"] = failures
    led.eq("primary", -1, "no_failed_replicas_as_archived", failures, [])

    # chosen energies -> choices -> export
    chosen = list(csv.DictReader((ARCHIVE / "two_exp_primary" / "chosen_energies.csv").open()))
    loaded = project.choices(args.choices)
    by_level = {c.level: c for c in loaded["file"].choices}
    export = project.run(args.export)
    meta = json.loads(export.artifact_path("spectrum-metadata").read_text())
    from slat.io import SigmondLoader

    exported = {s.observable_info.rot_idx: np.asarray(s.data, dtype=float)
                for s in SigmondLoader(str(export.artifact_path("spectrum")),
                                       group=meta["hdf5"]["group"]).observables}
    rows_out = []
    pindex = fv_rows(primary)
    for c in chosen:
        level = int(c["level"])
        key = (level, int(c["start"]), int(c["stop"]), c["form"])
        row = pindex[key]
        choice = by_level[level]
        resolved = loaded["resolved"][choice.observable]
        e = row["parameters"]["E"]
        led.num("chosen", level, "energy", e["value"], float(c["energy"]))
        led.num("chosen", level, "error", e["error"], float(c["error"]))
        led.num("chosen", level, "chi2", row["central"]["chi2"], float(c["chi2"]))
        led.eq("chosen", level, "dof", row["dof"], int(c["dof"]))
        led.num("chosen", level, "chi2_dof", row["central"]["chi2_per_dof"], float(c["chi2_dof"]))
        led.num("chosen", level, "Q", row["central"]["Q"], float(c["Q"]))
        led.eq("chosen", level, "choice_fit", choice.fit_id, row["fit_id"])
        led.eq("chosen", level, "choice_row", resolved.row == row, True)
        led.eq("chosen", level, "qualification", choice.qualification, c["status"])
        led.eq("chosen", level, "rationale", choice.rationale, c["rationale"])
        led.eq("chosen", level, "choice_estimate", [choice.estimate.value, choice.estimate.error],
               [e["value"], e["error"]])
        data = exported.get(level)
        led.eq("export", level, "present", data is not None, True)
        if data is not None:
            led.num("export", level, "energy", data[0], float(c["energy"]))
            led.num("export", level, "error", scan.jackknife_error(data), float(c["error"]))
            with h5py.File(primary.artifact_path("fit-parameters"), "r") as handle:
                src = handle[row["fit_id"]]["Values"][scan.values_key("E")][:]
            led.eq("export", level, "samples_bitwise", bool(np.array_equal(data, src)), True)
        rows_out.append({"level": level, "window": [key[1], key[2]], "form": key[3],
                         "fvspec_E": e["value"], "archived_E": float(c["energy"]),
                         "fvspec_error": e["error"], "archived_error": float(c["error"]),
                         "reused_from": (row.get("reused_from") or {}).get("run_id"),
                         "status": choice.status})
    unset = sorted(c.level for c in loaded["file"].choices if c.status == "unset")
    led.eq("chosen", -1, "unselected_levels", unset, [5, 6, 7, 8])
    led.eq("export", -1, "levels", sorted(exported), sorted(int(c["level"]) for c in chosen))
    led.eq("export", -1, "unselected", [u["rot_idx"] for u in meta["unselected"]], [5, 6, 7, 8])
    order = [int(c["level"]) for c in sorted(chosen, key=lambda c: (float(c["energy"]),
                                                                    int(c["level"])))]
    led.eq("export", -1, "display_order", meta["display_order"], order)

    passed = not any(led.rows.values())
    report = {
        "gate": "mdwf-primary-fits-choices-export", "tolerance_relative": TOL,
        "early_scan": early.run_id, "primary_scan": primary.run_id,
        "choices": str(loaded["path"]), "export_run": export.run_id,
        "summary": summary, "chosen": rows_out,
        "max_relative_difference_by_level": {k: {str(lv): v for lv, v in sorted(d.items())}
                                             for k, d in led.level_max.items()},
        "reuse_origin_differences": led.origin_differences,
        "failures": dict(led.rows), "passed": passed,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "summary",
                                             "max_relative_difference_by_level")}, indent=2))
    for scope, items in led.rows.items():
        print(f"{scope}: {len(items)} failed checks; first: {items[:5]}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
