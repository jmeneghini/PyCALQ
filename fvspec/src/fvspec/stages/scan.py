"""The scan stage worker: correlated fits of rotated diagonals over windows.

For each observable, window and model the worker reproduces the archived MDWF
recipe through the shared slat fitting machinery:

1. take the real diagonal on the inclusive window and divide every sample by
   the full-sample value at the window start;
2. build ``SamplingFit.from_data`` with the frozen model, bounds, minimizer and
   correlated covariance, and **reject before minimizing** unless the
   objective's whitening is a full-rank Cholesky;
3. run every central seed, keep failures, rank returned trials by raw chi^2;
4. screen (per the preset's rules): screened windows stay central-only, with
   a status and point estimate but no jackknife error;
5. reuse a complete fit of an earlier scan, copied bitwise with its origin,
   when the frozen reuse rule accepts this run's central optimum; otherwise
6. fit the full sample from the best seed (slot 0) and every replica from it
   (``prepare_resampled`` → ``fit_indices`` → ``assemble_resampled``),
   keeping each replica's success flag and message;
7. write the slat parameter samplings and per-replica records, plus fvspec's
   own fit record (central success, covariance policy, per-replica status) as
   a group attribute, and a compact scan index with recorded diagnostics.

A replica failure keeps its slot and cause and withholds the jackknife error.
Fit records never rely on ``FitResult.from_hdf5`` counts.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import InputIdentityError
from ..identity import digest_value, file_digest, stabilize_revision
from ..paths import AttemptPaths
from ..runs import RunHandle
from .common import _Checks, _clean, _now, finish_report, run_attempt, validate_common

INDEX_SCHEMA = "fvspec.scan-index/1"
RECORD_ATTR = "fvspec_fit_record"
REUSE_ATTR = "fvspec_reused_from"
STATUSES = ("complete", "replica-failures", "central-not-converged", "central-only",
            "insufficient-dof", "rejected-covariance", "nonpositive-normalization",
            "failed-central")
ELIGIBLE = ("complete",)


def fit_id(level: int, model: str, tmin: int, tmax: int) -> str:
    return f"rot{level}-{model}-{tmin}-{tmax}"


def values_key(name: str) -> str:
    return f"<MCObservable><Info>{name} 0 n re<|Info><|MCObservable>"


def settings_fingerprint(preset: dict[str, Any], model: str) -> str:
    keys = ("normalization", "covariance", "minimizer", "screening", "diagnostics", "resampling",
            "q_definition")
    return digest_value({"model": preset["models"][model],
                         **{k: preset.get(k) for k in keys}})


def reuse_fingerprint(preset: dict[str, Any], model: str) -> str:
    """Settings a reused fit must share: everything that shapes a replica fit but seeds."""
    spec = {k: v for k, v in preset["models"][model].items() if k != "seeds"}
    return digest_value({"model": spec, **{k: preset[k] for k in ("normalization", "covariance",
                                                                   "minimizer")}})


def jackknife_error(values: np.ndarray) -> float:
    """Ordinary delete-one jackknife error from replica slots 1..N (independent of slat)."""
    replicas = np.asarray(values[1:], dtype=float)
    n = replicas.size
    return float(np.sqrt((n - 1) / n * np.sum((replicas - replicas.mean()) ** 2)))


def _fit_replicas(fit, central, n: int):
    """Fit replicas 1..n serially; a seam tests use to inject replica failures."""
    return fit.fit_indices(range(1, n + 1), central=central, keep="summary", backend="serial",
                           num_workers=1, blas_threads=1, omp_threads=1, progress=False,
                           error_policy="record")


def _central_trial(fit, x0: dict[str, float]) -> dict[str, Any]:
    """One central minimization from ``x0``; a seam tests use to inject competitors."""
    result = fit.fit_one(x0=x0)
    return {"chi2": float(fit.objective.chi2(result.params)), "success": bool(result.success),
            "params": {n: float(result.params[n]) for n in x0},
            "message": str(getattr(result, "message", ""))}


FLAGS = {"competing-minima": "competing_minima", "central-boundary": "boundary"}
"""Review flags of a central search (flag name → key in a row's ``central`` record)."""


def central_flags(central: dict[str, Any] | None) -> list[str]:
    return [name for name, key in FLAGS.items() if (central or {}).get(key)]


def row_flags(row: dict[str, Any]) -> list[str]:
    """Review flags of a row: for a reused fit, the union of its source fit's flags
    and this run's own central search (kept in ``reuse_check``)."""
    if "ambiguity" in row:
        return list(row["ambiguity"]["flags"])
    flags = set(central_flags(row.get("central")))
    if "reuse_check" in row:
        flags |= set(central_flags(row["reuse_check"].get("central")))
    return [name for name in FLAGS if name in flags]


def _flagged(row: dict[str, Any], name: str) -> bool:
    return name in row_flags(row)


def _whitening(fit):
    """The objective's whitening (source, rank); a seam for covariance-policy tests."""
    return fit.objective.whitening


def _hits(params: dict[str, float], below: dict[str, float], above: dict[str, float]) -> list[str]:
    hits = [f"{k}<{v}" for k, v in below.items() if k in params and params[k] < v]
    hits += [f"{k}>{v}" for k, v in above.items() if k in params and params[k] > v]
    return hits


def _screen_reasons(row: dict[str, Any], preset: dict[str, Any]) -> list[str]:
    rules = preset["screening"]
    if rules.get("apply_to") is not None and row["model"] not in rules["apply_to"]:
        return []
    central = row["central"]
    reasons = []
    points = len(row["times"])
    if points < rules.get("min_points", 0):
        reasons.append(f"{points} points < {rules['min_points']}")
    hits = _hits(central["params"], rules.get("reject_below", {}), rules.get("reject_above", {}))
    if hits:
        reasons.append(f"central bound {hits}")
    if central["Q"] < rules["min_Q"]:
        reasons.append(f"Q={central['Q']:.3g} < {rules['min_Q']}")
    return reasons


def diagnostics(row: dict[str, Any], arrays: dict[str, np.ndarray],
                preset: dict[str, Any]) -> dict[str, Any]:
    """Recorded post-fit diagnostics of a resampled row (archived MDWF definitions)."""
    d = preset.get("diagnostics") or {}
    spec = preset["models"][row["model"]]
    names = spec["params"]
    margin = d.get("bound_margin", 1e-5)
    sig = d.get("significance", 2.0)
    params = row["parameters"]
    central = row["central"]["params"]
    complete = row["status"] == "complete"
    out: dict[str, Any] = {}
    out["bound_counts"] = {n: int(np.sum((arrays[n][1:] < spec["bounds"][n][0] + margin)
                                         | (arrays[n][1:] > spec["bounds"][n][1] - margin)))
                           for n in names}
    out["replica_boundary_count"] = int(sum(
        bool(np.any(arrays[n][1:] < v))
        for n, v in d.get("replica_boundary_below", {}).get(row["model"], {}).items()
        if n in arrays))

    def err(n):
        return params[n].get("error")

    def resolved(n):
        return err(n) is not None and params[n]["value"] > sig * err(n)

    e_err = err("E")
    out["energy_constrained"] = bool(
        complete and row["central"]["success"] and out["bound_counts"]["E"] == 0
        and e_err is not None and e_err < d.get("energy_max_relative_error", .5)
        * params["E"]["value"])
    out["leading_candidate"] = bool(
        out["energy_constrained"] and not _flagged(row, "competing-minima") and resolved("A")
        and row["central"]["Q"] > d.get("leading_min_Q", .05))
    identifiable = (not _flagged(row, "central-boundary")
                    and not _flagged(row, "competing-minima")
                    and complete and out["replica_boundary_count"] == 0
                    and all(err(n) is not None and np.isfinite(err(n)) for n in names)
                    and e_err < params["E"]["value"])
    if "gap" in names:
        out["both_states_resolved"] = bool(out["leading_candidate"]
                                           and not any(out["bound_counts"].values())
                                           and resolved("B") and resolved("gap"))
        identifiable = bool(identifiable and err("gap") < central["gap"]
                            and err("B") < central["B"])
    out["identifiable"] = bool(identifiable)
    return out


class ReuseSources:
    """Complete fits of earlier published scans, keyed by observable and window."""

    def __init__(self, run: RunHandle, entries: list[dict[str, Any]]):
        self.rows: dict[tuple, list[tuple[dict, dict]]] = {}
        for entry in entries:
            for kind, a in entry["artifacts"].items():
                digest = file_digest(Path(a["path"]))
                if digest != a["sha256"]:
                    raise InputIdentityError(f"reuse source {entry['run_id']} {kind} digest "
                                             f"{digest} differs from frozen {a['sha256']}")
            # The source preset was verified against the frozen pins before compute
            # (stages.common.verify_frozen); its fingerprints must be the frozen ones.
            source = run.project.run(entry["run_id"])
            preset = source.resolved()["science"]["preset"]
            settings = {m: reuse_fingerprint(preset, m) for m in preset["models"]}
            if settings != entry["fit_settings"]:
                raise InputIdentityError(f"reuse source {entry['run_id']}: fit settings differ "
                                         f"from the frozen {entry['fit_settings']}")
            index = json.loads(Path(entry["artifacts"]["scan-index"]["path"]).read_text())
            for row in index["rows"]:
                if row["status"] != "complete" or "hdf5" not in row:
                    continue
                key = (row["observable"], row["tmin"], row["tmax"], row["model"],
                       settings[row["model"]])
                self.rows.setdefault(key, []).append((entry, row))

    def find(self, row: dict[str, Any], preset: dict[str, Any],
             rule: dict[str, Any]) -> tuple[dict, dict] | None:
        key = (row["observable"], row["tmin"], row["tmax"], row["model"],
               reuse_fingerprint(preset, row["model"]))
        central = row["central"]
        for entry, source in self.rows.get(key, []):
            dchi2 = abs(source["central"]["chi2"] - central["chi2"])
            de = abs(source["central"]["params"]["E"] - central["params"]["E"])
            if dchi2 < rule["delta_chi2"] and de < rule["delta_E"]:
                return entry, source
        return None


def fit_window(series, *, level: int, key: str, model: str, preset: dict[str, Any],
               tmin: int, tmax: int, T: int, n_resamplings: int, purpose: str = "main",
               reuse: tuple[ReuseSources, dict[str, Any]] | None = None,
               params_file: Path | None = None,
               records_file: Path | None = None) -> tuple[dict[str, Any], dict | None]:
    """Fit one window; return its index row and (for resampled fits) the arrays."""
    from scipy.stats import chi2 as chi2_dist
    from slat.fitting import MinimizerConfig, ParamSetSpec, ParamSpec, SamplingFit

    from ..models import callable_model

    spec = preset["models"][model]
    names = list(spec["params"])
    times = list(range(tmin, tmax + 1))
    fid = fit_id(level, model, tmin, tmax)
    row: dict[str, Any] = {
        "fit_id": fid, "level": level, "observable": key, "component": "real",
        "kind": "diagonal", "model": model, "tmin": tmin, "tmax": tmax, "times": times,
        "purpose": purpose, "params": names, "dof": len(times) - len(names),
        "settings_fingerprint": settings_fingerprint(preset, model),
        "covariance_policy": {"kind": preset["covariance"]["kind"],
                              "whitening": preset["covariance"]["whitening"]},
        "synthetic": False,
    }
    if row["dof"] < 1:
        row.update(status="insufficient-dof", reason=f"{len(times)} points for {len(names)} params")
        return row, None
    data = series.ts.window(tmin, tmax)
    stored = [int(t) for t in np.asarray(data.coords["time"])]
    if stored != times:
        raise ValueError(f"{fid}: data times {stored} are not the window {times}")
    scale = float(data.full_sample_value[0])
    row["normalization"] = {"kind": preset["normalization"]["kind"], "time": tmin, "scale": scale}
    if not scale > 0:
        row.update(status="nonpositive-normalization",
                   reason="nonpositive starting correlator; positive spectral ansatz unsupported")
        return row, None
    data = data / scale
    lo_hi = spec["bounds"]
    values = {n: ParamSpec(initial=spec["initial"][n], lower=lo_hi[n][0], upper=lo_hi[n][1])
              for n in names}
    minimizer = MinimizerConfig(algorithm=preset["minimizer"]["algorithm"],
                                options=dict(preset["minimizer"]["options"]))
    fit = SamplingFit.from_data(data, callable_model(model, start=tmin, T=T),
                                ParamSetSpec(values=values).resolve(), minimizer=minimizer,
                                use_correlation=True)
    whitening = _whitening(fit)
    cov = np.asarray(fit.objective.stats.cov_matrix)
    sd = np.sqrt(np.diag(cov))
    eig = np.linalg.eigvalsh(cov / np.outer(sd, sd))
    row["covariance"] = {"whitening_source": str(whitening.source), "rank": int(whitening.rank),
                         "points": len(times), "correlation_condition": float(eig[-1] / eig[0])}
    if whitening.source != "cholesky" or whitening.rank != len(times):
        row.update(status="rejected-covariance",
                   reason=f"whitening {whitening.source} rank {whitening.rank}; policy requires "
                          f"full-rank Cholesky ({len(times)})")
        return row, None

    trials = []
    for i, seed in enumerate(spec["seeds"]):
        x0 = {n: float(seed[n]) for n in names}
        try:
            trials.append({"seed": i, "x0": x0, **_central_trial(fit, x0)})
        except Exception as exc:  # noqa: BLE001 - recorded; the archived recipe skips raising seeds
            trials.append({"seed": i, "x0": x0, "error": f"{type(exc).__name__}: {exc}"})
    returned = sorted((t for t in trials if "chi2" in t), key=lambda t: t["chi2"])
    row["central_trials"] = trials
    if not returned:
        row.update(status="failed-central", reason="all central seeds raised")
        return row, None
    best = returned[0]
    diag = preset.get("diagnostics") or {}
    q = float(chi2_dist.sf(best["chi2"], row["dof"]))
    competing_models = diag.get("competing_models")
    checks_competing = competing_models is None or model in competing_models
    competing = [t["seed"] for t in returned[1:] if checks_competing
                 and t["chi2"] - best["chi2"] < diag.get("competing_delta_chi2", 1.0)
                 and abs(t["params"]["E"] - best["params"]["E"])
                 > diag.get("competing_delta_E", .05)]
    boundary = _hits(best["params"], diag.get("boundary_below", {}),
                     diag.get("boundary_above", {}))
    row["central"] = {"best_seed": best["seed"], "chi2": best["chi2"],
                      "chi2_per_dof": best["chi2"] / row["dof"], "Q": q,
                      "success": best["success"], "params": best["params"],
                      "seed_chi2": [t["chi2"] for t in returned],
                      "seed_energies": [t["params"]["E"] for t in returned],
                      "competing_minima": bool(competing), "competing_seeds": competing,
                      "boundary": bool(boundary), "boundary_hits": boundary}
    reasons = _screen_reasons(row, preset)
    if reasons:
        row.update(status="central-only", reason="; ".join(reasons) + "; no jackknife error")
        return row, None

    if reuse is not None:
        sources, rule = reuse
        found = sources.find(row, preset, rule)
        if found is not None:
            return _reuse_row(row, found, preset, rule, params_file, records_file)

    central = fit.prepare_resampled(x0=best["params"], blas_threads=1, omp_threads=1)
    n = int(n_resamplings)
    batch = _fit_replicas(fit, central, n)
    result = fit.assemble_resampled(central, [batch], n_resamplings=n, keep="summary")
    success = np.asarray(batch.success, dtype=bool)
    failed = [int(i) for i, ok in zip(batch.indices, success, strict=True) if not ok]
    arrays = {name: np.asarray(result.param(name).data, dtype=float) for name in names}
    complete = bool(central.success) and not failed
    parameters = {}
    for name in names:
        estimate = {"value": float(arrays[name][0])}
        if complete:
            estimate["error"] = jackknife_error(arrays[name])
            estimate["library_error"] = float(result.param(name).error)
        parameters[name] = estimate
    row["resampled"] = {
        "slot0_chi2": float(central.chi2), "slot0_success": bool(central.success),
        "slot0_message": str(central.message), "replicas": n, "failed_replicas": failed,
        "replica_success": [bool(x) for x in success],
        "replica_messages": {str(int(i)): m for i, m, ok in
                             zip(batch.indices, batch.messages, success, strict=True) if not ok},
        "error_available": complete,
    }
    row["parameters"] = parameters
    row["status"] = ("complete" if complete else
                     "central-not-converged" if not central.success else "replica-failures")
    if row["status"] != "complete":
        row["reason"] = ("slot-0 fit did not converge" if not central.success else
                         f"{len(failed)} replica fit(s) failed: jackknife error withheld")
    _derive(row, arrays, preset)
    fit_record = {"schema": "fvspec.fit-record/1", "fit_id": fid, "status": row["status"],
                  "central_success": bool(best["success"]), "slot0_success": bool(central.success),
                  "covariance_policy": row["covariance_policy"],
                  "whitening": row["covariance"], "synthetic": False,
                  "replica_success": row["resampled"]["replica_success"],
                  "failed_replicas": failed, "error_available": complete,
                  "settings_fingerprint": row["settings_fingerprint"]}
    if params_file is not None:
        import h5py

        result.write_params(str(params_file), group=fid)
        result.write_records(str(records_file), group=fid)
        with h5py.File(params_file, "a") as handle:
            handle[fid].attrs[RECORD_ATTR] = json.dumps(fit_record)
        row["hdf5"] = {"parameters": params_file.name, "records": records_file.name,
                       "group": fid}
    return row, {"arrays": arrays, "success": success, "batch_params": np.asarray(batch.params),
                 "fit_record": fit_record}


def _derive(row: dict[str, Any], arrays: dict[str, np.ndarray], preset: dict[str, Any]) -> None:
    row["derived"] = {}
    if "gap" in arrays:
        upper = arrays["E"] + arrays["gap"]
        row["derived"]["E1"] = {"value": float(upper[0]),
                                **({"error": jackknife_error(upper)}
                                   if row["status"] == "complete" else {})}
    row["diagnostics"] = diagnostics(row, arrays, preset)


def _init_like(src, dst) -> None:
    """Give a new destination file the source's file-level metadata (Sigmond ``Info``)."""
    if len(dst.keys()) or len(dst.attrs):
        return
    for name, value in src.attrs.items():
        dst.attrs[name] = value
    if "Info" in src:
        src.copy(src["Info"], dst, name="Info")


def _reuse_row(row: dict[str, Any], found: tuple[dict, dict], preset: dict[str, Any],
               rule: dict[str, Any], params_file: Path | None, records_file: Path | None):
    """Copy a complete source fit bitwise into this run, keeping both searches.

    The row's parameters, replica slots, fit record, settings, ``central`` and
    ``central_trials`` are the source's, with its origin. This run's own search
    (all trials, its best central and flags), the reuse thresholds and the
    decision are kept apart under ``reuse_check``. Review uses the union of the
    two searches' flags (``ambiguity``).
    """
    import h5py

    entry, source = found
    out = copy.deepcopy(source)
    this_central = row["central"]
    fid = row["fit_id"]
    origin = {"run_id": entry["run_id"], "fit_id": source["fit_id"],
              "group": source["hdf5"]["group"],
              "scan_index_sha256": entry["artifacts"]["scan-index"]["sha256"],
              "fit_parameters_sha256": entry["artifacts"]["fit-parameters"]["sha256"],
              "fit_records_sha256": entry["artifacts"]["fit-records"]["sha256"]}
    source_flags, current_flags = row_flags(source), central_flags(this_central)
    out.pop("ambiguity", None)
    out.update(fit_id=fid, purpose=row["purpose"],
               settings_fingerprint=row["settings_fingerprint"], reused_from=origin,
               reuse_check={"central": this_central,
                            "central_trials": row["central_trials"],
                            "rule": {"delta_chi2": rule["delta_chi2"], "delta_E": rule["delta_E"],
                                     "comparison": "strict"},
                            "delta_chi2": abs(source["central"]["chi2"] - this_central["chi2"]),
                            "delta_E": abs(source["central"]["params"]["E"]
                                           - this_central["params"]["E"]),
                            "decision": "reused", "flags": current_flags},
               ambiguity={"flags": [f for f in FLAGS if f in {*source_flags, *current_flags}],
                          "reused_fit": source_flags, "current_search": current_flags})
    group = source["hdf5"]["group"]
    with (h5py.File(entry["artifacts"]["fit-parameters"]["path"], "r") as src,
          h5py.File(params_file, "a") as dst):
        _init_like(src, dst)
        src.copy(src[group], dst, name=fid)
        dst[fid].attrs[REUSE_ATTR] = json.dumps(origin)
        record = json.loads(dst[fid].attrs[RECORD_ATTR])
        arrays = {n: dst[fid]["Values"][values_key(n)][:] for n in out["params"]}
    with (h5py.File(entry["artifacts"]["fit-records"]["path"], "r") as src,
          h5py.File(records_file, "a") as dst):
        _init_like(src, dst)
        src.copy(src[group], dst, name=fid)
        success = dst[fid]["Success"][:]
        batch_params = dst[fid]["Params"][:]
    out["hdf5"] = {"parameters": params_file.name, "records": records_file.name, "group": fid}
    _derive(out, {n: np.asarray(v, dtype=float) for n, v in arrays.items()}, preset)
    return out, {"arrays": arrays, "success": success, "batch_params": batch_params,
                 "fit_record": record, "reused": origin}


def _settings_record(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    elif not isinstance(value, dict) and hasattr(value, "__dict__"):
        value = dict(vars(value))
    try:
        return json.loads(json.dumps(_clean(value)))
    except TypeError:
        return repr(value)


def _compute(run: RunHandle, attempt: AttemptPaths) -> tuple[list[dict], dict[str, Any]]:
    import h5py
    from slat.correlators import parse_operator
    from slat.fitting import algorithm_settings
    from slat.io import SigmondLoader

    manifest = run.manifest
    science = run.resolved()["science"]
    entry = next(i for i in manifest["inputs"] if i["role"] == "rotation")
    reuse_entries = [i for i in manifest["inputs"] if i["role"] == "reuse"]
    path = Path(entry["locator"])
    digest = file_digest(path)
    if digest != entry["sha256"]:
        raise InputIdentityError(f"rotation artifact {path} digest {digest} differs from frozen "
                                 f"{entry['sha256']}")
    preset = science["preset"]
    T = int(science["ensemble"]["T"])
    n_res = int(science["sampling"]["num_resamplings"])
    reuse = None
    if science.get("reuse"):
        reuse = (ReuseSources(run, reuse_entries), science["reuse"]["rule"])
    art = attempt.artifacts
    params_file, records_file = art / "fit_parameters.hdf5", art / "fit_records.hdf5"
    index = SigmondLoader(str(path), group=entry["group"]).correlators
    checks = _Checks()
    rows, arrays = [], {}
    for obs in science["observables"]:
        op = parse_operator(obs["key"])
        matrix = index.matrix([op])
        checks.equal(f"rot{obs['level']}_pivot_binding",
                     matrix.bindings[op.coordinate].pivot_id, entry["pivot_id"])
        series = matrix.correlator(op, op).to_real()
        for f in obs["fits"]:
            row, extra = fit_window(series, level=obs["level"], key=obs["key"], model=f["model"],
                                    preset=preset, tmin=f["tmin"], tmax=f["tmax"], T=T,
                                    n_resamplings=n_res, purpose=f["purpose"], reuse=reuse,
                                    params_file=params_file, records_file=records_file)
            rows.append(row)
            if extra is not None:
                arrays[row["fit_id"]] = extra
    # Writers stamp a random revision ID; make it content-derived so identical
    # scans publish byte-identical HDF5 (validation below reads the final bytes).
    for file in (params_file, records_file):
        if file.exists():
            stabilize_revision(file)
    defaults = algorithm_settings(preset["minimizer"]["algorithm"])
    index_doc = {
        "schema": INDEX_SCHEMA, "run_id": run.run_id, "created": _now(),
        "rotation": dict(science["rotation"]),
        "minimizer": {"algorithm": preset["minimizer"]["algorithm"],
                      "options": preset["minimizer"]["options"],
                      "library_defaults": _settings_record(defaults)},
        "q_definition": preset["q_definition"],
        "reuse": science.get("reuse"),
        "rows": _clean(rows),
    }
    index_file = art / "scan_index.json"
    index_file.write_text(json.dumps(index_doc, indent=2) + "\n")

    # -- validation on closed files ------------------------------------------
    reread = json.loads(index_file.read_text())
    checks.equal("index_roundtrip", reread["rows"], index_doc["rows"])
    checks.equal("statuses_known", sorted({r["status"] for r in rows} - set(STATUSES)), [])
    checks.equal("fit_ids_unique", len({r["fit_id"] for r in rows}), len(rows))
    for row in rows:
        fid = row["fit_id"]
        if "covariance" in row and row["status"] != "rejected-covariance":
            checks.equal(f"{fid}:strict_cholesky",
                         [row["covariance"]["whitening_source"], row["covariance"]["rank"]],
                         ["cholesky", len(row["times"])])
        if fid not in arrays:
            checks.equal(f"{fid}:no_error_without_replicas", "parameters" in row, False)
            continue
        extra = arrays[fid]
        with h5py.File(params_file, "r") as handle:
            group = handle[fid]
            for name, values in extra["arrays"].items():
                checks.exact(f"{fid}:{name}_params_roundtrip", group["Values"][values_key(name)][:],
                             values)
            checks.equal(f"{fid}:param_order", [str(x) for x in group.attrs["ParamOrder"]],
                         row["params"])
            checks.equal(f"{fid}:fit_record_attr", json.loads(group.attrs[RECORD_ATTR]),
                         extra["fit_record"])
            if "reused" in extra:
                checks.equal(f"{fid}:reuse_attr", json.loads(group.attrs[REUSE_ATTR]),
                             extra["reused"])
        with h5py.File(records_file, "r") as handle:
            group = handle[fid]
            checks.exact(f"{fid}:records_success", group["Success"][:], extra["success"])
            checks.exact(f"{fid}:records_params", group["Params"][:], extra["batch_params"])
            checks.equal(f"{fid}:records_indices", [int(i) for i in group["ResampIdx"][:]],
                         list(range(1, len(extra["success"]) + 1)))
        for name, estimate in row["parameters"].items():
            if "error" in estimate:
                checks.close(f"{fid}:{name}_jackknife_error", jackknife_error(
                    np.asarray(extra["arrays"][name], dtype=float)), estimate["error"], tol=0.0)
                checks.close(f"{fid}:{name}_jackknife_error_vs_library", estimate["error"],
                             estimate["library_error"], tol=1e-10)
        checks.equal(f"{fid}:error_iff_complete",
                     row["status"] == "complete",
                     all("error" in e for e in row["parameters"].values()))

    upstream = [i["identity_digest"] for i in manifest["inputs"]]

    def artifact(kind, file, **extra):
        return {"kind": kind, "path": file.relative_to(run.paths.root).as_posix(),
                "sha256": file_digest(file), "bytes": file.stat().st_size, "upstream": upstream,
                **extra}

    artifacts = [artifact("scan-index", index_file, format="json", schema=INDEX_SCHEMA,
                          rows=len(rows))]
    if params_file.exists():
        artifacts += [artifact("fit-parameters", params_file, format="sigmond-samplings-hdf5",
                               groups=sorted(arrays)),
                      artifact("fit-records", records_file,
                               format="sigmondsamplings-fit-records-v1", groups=sorted(arrays))]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    counts["reused"] = sum("reused_from" in r for r in rows)
    validation = {
        "schema_version": 1, "run_id": run.run_id, "attempt_id": attempt.id,
        "scope": "scan: strict covariance, central trials, replica fits, reuse, HDF5 and index "
                 "round trip",
        "inputs": [{"name": i["name"], "sha256": i["sha256"],
                    "verified": "artifact-digest-at-execution"} for i in manifest["inputs"]],
        "counts": counts,
        "checks": _clean(checks.items),
        "validated": _now(),
        "passed": checks.passed,
        "failed": checks.failures(),
    }
    return artifacts, validation


def execute(run: RunHandle, *, profile: dict[str, Any] | None = None,
            argv: list[str] | None = None,
            before_publish: Callable[[AttemptPaths], None] | None = None,
            accept_code_change: str | None = None) -> dict[str, Any]:
    """Run one new attempt of a frozen scan run; return its outcome record."""
    return run_attempt(run, "scan", _compute, profile=profile, argv=argv,
                       before_publish=before_publish,
                       accept_code_change=accept_code_change)


def load_index(run: RunHandle, *, expect_sha256: str | None = None) -> dict[str, Any]:
    path = run.artifact_path("scan-index", expect_sha256=expect_sha256)
    return json.loads(path.read_text())


def find_row(index: dict[str, Any], fid: str) -> dict[str, Any]:
    rows = [r for r in index["rows"] if r["fit_id"] == fid]
    if len(rows) != 1:
        from ..errors import SelectionError

        raise SelectionError(f"fit {fid!r}: {len(rows)} rows in scan index "
                             f"(first available: {[r['fit_id'] for r in index['rows']][:10]})")
    return rows[0]


def validate_published(run: RunHandle) -> dict[str, Any]:
    """Re-check a published scan run from its files alone."""
    import h5py

    report, check = validate_common(run)
    if not run.is_published:
        return finish_report(run, report)
    index = load_index(run)
    entry = next(i for i in run.manifest["inputs"] if i["role"] == "rotation")
    check("index_rotation", index["rotation"]["sha256"] == entry["sha256"]
          and index["rotation"]["pivot_id"] == entry["pivot_id"])
    resampled = [r for r in index["rows"] if "resampled" in r]
    if resampled:
        params = run.artifact_path("fit-parameters")
        bad = []
        with h5py.File(params, "r") as handle:
            for row in resampled:
                group = handle[row["fit_id"]]
                record = json.loads(group.attrs[RECORD_ATTR])
                e = group["Values"][values_key("E")][:]
                ok = (record["status"] == row["status"]
                      and record["replica_success"] == row["resampled"]["replica_success"]
                      and e[0] == row["parameters"]["E"]["value"])
                if row["status"] == "complete":
                    ok = ok and jackknife_error(e) == row["parameters"]["E"]["error"]
                if "reused_from" in row:
                    ok = ok and json.loads(group.attrs[REUSE_ATTR]) == row["reused_from"]
                if not ok:
                    bad.append(row["fit_id"])
        check("fit_records", not bad, rows=len(resampled), mismatched=bad)
    return finish_report(run, report)
