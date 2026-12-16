"""The scan stage worker: correlated fits of rotated diagonals over windows.

For each observable, window and model the worker reproduces the archived MDWF
recipe through the shared slat fitting machinery:

1. take the real diagonal on the inclusive window and divide every sample by
   the full-sample value at the window start;
2. build ``SamplingFit.from_data`` with the frozen model, bounds, minimizer and
   correlated covariance, and **reject before minimizing** unless the
   objective's whitening is a full-rank Cholesky;
3. run every central seed, keep failures, rank returned trials by raw chi^2;
4. screen: no dof, failed seeds, boundary hits or ``Q < min_Q`` stay
   central-only (status and point estimate, no jackknife error);
5. otherwise fit the full sample from the best seed (slot 0) and every replica
   from it (``prepare_resampled`` → ``fit_indices`` → ``assemble_resampled``),
   keeping each replica's success flag and message;
6. write the slat parameter samplings and per-replica records, plus fvspec's
   own fit record (central success, covariance policy, per-replica status) as
   a group attribute, and a compact scan index.

A replica failure keeps its slot and cause and withholds the jackknife error.
Fit records never rely on ``FitResult.from_hdf5`` counts.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import InputIdentityError
from ..identity import digest_value, file_digest
from ..paths import AttemptPaths
from ..runs import RunHandle
from .common import _Checks, _clean, _now, finish_report, run_attempt, validate_common

INDEX_SCHEMA = "fvspec.scan-index/1"
RECORD_ATTR = "fvspec_fit_record"
STATUSES = ("complete", "replica-failures", "central-not-converged", "central-only",
            "insufficient-dof", "rejected-covariance", "nonpositive-normalization",
            "failed-central")
ELIGIBLE = ("complete",)


def fit_id(level: int, model: str, tmin: int, tmax: int) -> str:
    return f"rot{level}-{model}-{tmin}-{tmax}"


def settings_fingerprint(preset: dict[str, Any], model: str) -> str:
    return digest_value({"model": preset["models"][model],
                         **{k: preset[k] for k in ("normalization", "covariance", "minimizer",
                                                   "screening", "resampling", "q_definition")}})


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


def _whitening(fit):
    """The objective's whitening (source, rank); a seam for covariance-policy tests."""
    return fit.objective.whitening


def _boundary(params: dict[str, float], screening: dict[str, Any]) -> list[str]:
    hits = [f"{k}<{v}" for k, v in screening["boundary_below"].items()
            if k in params and params[k] < v]
    hits += [f"{k}>{v}" for k, v in screening["boundary_above"].items()
             if k in params and params[k] > v]
    return hits


def fit_window(series, *, level: int, key: str, model: str, preset: dict[str, Any],
               tmin: int, tmax: int, T: int, n_resamplings: int, params_file: Path | None = None,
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
        "params": names, "dof": len(times) - len(names),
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
            result = fit.fit_one(x0=x0)
            chisq = float(fit.objective.chi2(result.params))
            trials.append({"seed": i, "x0": x0, "chi2": chisq, "success": bool(result.success),
                           "params": {n: float(result.params[n]) for n in names},
                           "message": str(getattr(result, "message", ""))})
        except Exception as exc:  # noqa: BLE001 - recorded; the archived recipe skips raising seeds
            trials.append({"seed": i, "x0": x0, "error": f"{type(exc).__name__}: {exc}"})
    returned = sorted((t for t in trials if "chi2" in t), key=lambda t: t["chi2"])
    row["central_trials"] = trials
    if not returned:
        row.update(status="failed-central", reason="all central seeds raised")
        return row, None
    best = returned[0]
    screen = preset["screening"]
    q = float(chi2_dist.sf(best["chi2"], row["dof"]))
    competing = [t["seed"] for t in returned[1:]
                 if t["chi2"] - best["chi2"] < screen["competing_delta_chi2"]
                 and abs(t["params"]["E"] - best["params"]["E"]) > screen["competing_delta_E"]]
    boundary = _boundary(best["params"], screen)
    row["central"] = {"best_seed": best["seed"], "chi2": best["chi2"],
                      "chi2_per_dof": best["chi2"] / row["dof"], "Q": q,
                      "success": best["success"], "params": best["params"],
                      "competing_seeds": competing, "boundary": boundary}
    reasons = []
    if boundary:
        reasons.append(f"boundary {boundary}")
    if q < screen["min_Q"]:
        reasons.append(f"Q={q:.3g} < {screen['min_Q']}")
    if reasons:
        row.update(status="central-only", reason="; ".join(reasons) + "; no jackknife error")
        return row, None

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
    row["derived"] = {}
    if "gap" in names:
        upper = arrays["E"] + arrays["gap"]
        row["derived"]["E1"] = {"value": float(upper[0]),
                                **({"error": jackknife_error(upper)} if complete else {})}
    row["status"] = ("complete" if complete else
                     "central-not-converged" if not central.success else "replica-failures")
    if row["status"] != "complete":
        row["reason"] = ("slot-0 fit did not converge" if not central.success else
                         f"{len(failed)} replica fit(s) failed: jackknife error withheld")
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
    (entry,) = manifest["inputs"]
    path = Path(entry["locator"])
    digest = file_digest(path)
    if digest != entry["sha256"]:
        raise InputIdentityError(f"rotation artifact {path} digest {digest} differs from frozen "
                                 f"{entry['sha256']}")
    preset = science["preset"]
    T = int(science["ensemble"]["T"])
    n_res = int(science["sampling"]["num_resamplings"])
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
        for tmin, tmax in obs["windows"]:
            for model in science["models"]:
                row, extra = fit_window(series, level=obs["level"], key=obs["key"], model=model,
                                        preset=preset, tmin=tmin, tmax=tmax, T=T,
                                        n_resamplings=n_res,
                                        params_file=params_file, records_file=records_file)
                rows.append(row)
                if extra is not None:
                    arrays[row["fit_id"]] = extra
    defaults = algorithm_settings(preset["minimizer"]["algorithm"])
    index_doc = {
        "schema": INDEX_SCHEMA, "run_id": run.run_id, "created": _now(),
        "rotation": dict(science["rotation"]),
        "minimizer": {"algorithm": preset["minimizer"]["algorithm"],
                      "options": preset["minimizer"]["options"],
                      "library_defaults": _settings_record(defaults)},
        "q_definition": preset["q_definition"],
        "rows": _clean(rows),
    }
    index_file = art / "scan_index.json"
    index_file.write_text(json.dumps(index_doc, indent=2) + "\n")

    # -- validation on closed files ------------------------------------------
    reread = json.loads(index_file.read_text())
    checks.equal("index_roundtrip", reread["rows"], index_doc["rows"])
    checks.equal("statuses_known", sorted({r["status"] for r in rows} - set(STATUSES)), [])
    for row in rows:
        fid = row["fit_id"]
        if "covariance" in row and row["status"] not in ("rejected-covariance",):
            checks.equal(f"{fid}:strict_cholesky",
                         [row["covariance"]["whitening_source"], row["covariance"]["rank"]],
                         ["cholesky", len(row["times"])])
        if fid not in arrays:
            checks.equal(f"{fid}:no_error_without_replicas", "error" in json.dumps(
                row.get("parameters", {})), False)
            continue
        extra = arrays[fid]
        with h5py.File(params_file, "r") as handle:
            group = handle[fid]
            for name, values in extra["arrays"].items():
                stored = group["Values"][f"<MCObservable><Info>{name} 0 n re<|Info><|MCObservable>"][:]
                checks.exact(f"{fid}:{name}_params_roundtrip", stored, values)
            checks.equal(f"{fid}:param_order", [str(x) for x in group.attrs["ParamOrder"]],
                         row["params"])
            checks.equal(f"{fid}:fit_record_attr", json.loads(group.attrs[RECORD_ATTR]),
                         extra["fit_record"])
        with h5py.File(records_file, "r") as handle:
            group = handle[fid]
            checks.exact(f"{fid}:records_success", group["Success"][:], extra["success"])
            checks.exact(f"{fid}:records_params", group["Params"][:], extra["batch_params"])
            checks.equal(f"{fid}:records_indices", [int(i) for i in group["ResampIdx"][:]],
                         list(range(1, len(extra["success"]) + 1)))
        for name, estimate in row["parameters"].items():
            if "error" in estimate:
                checks.close(f"{fid}:{name}_jackknife_error_vs_library", estimate["error"],
                             estimate["library_error"], tol=1e-10)
        checks.equal(f"{fid}:error_iff_complete",
                     row["status"] == "complete",
                     all("error" in e for e in row["parameters"].values()))

    upstream = [entry["identity_digest"]]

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
    validation = {
        "schema_version": 1, "run_id": run.run_id, "attempt_id": attempt.id,
        "scope": "scan: strict covariance, central trials, replica fits, HDF5 and index round trip",
        "inputs": [{"name": entry["name"], "sha256": digest,
                    "verified": "artifact-digest-at-execution"}],
        "counts": counts,
        "checks": _clean(checks.items),
        "validated": _now(),
        "passed": checks.passed,
        "failed": checks.failures(),
    }
    return artifacts, validation


def execute(run: RunHandle, *, profile: dict[str, Any] | None = None,
            argv: list[str] | None = None,
            before_publish: Callable[[AttemptPaths], None] | None = None) -> dict[str, Any]:
    """Run one new attempt of a frozen scan run; return its outcome record."""
    return run_attempt(run, "scan", _compute, profile=profile, argv=argv,
                       before_publish=before_publish)


def load_index(run: RunHandle, *, expect_sha256: str | None = None) -> dict[str, Any]:
    path = run.artifact_path("scan-index", expect_sha256=expect_sha256)
    return json.loads(path.read_text())


def find_row(index: dict[str, Any], fid: str) -> dict[str, Any]:
    rows = [r for r in index["rows"] if r["fit_id"] == fid]
    if len(rows) != 1:
        from ..errors import SelectionError

        raise SelectionError(f"fit {fid!r}: {len(rows)} rows in scan index "
                             f"(available: {[r['fit_id'] for r in index['rows']]})")
    return rows[0]


def validate_published(run: RunHandle) -> dict[str, Any]:
    """Re-check a published scan run from its files alone."""
    import h5py

    report, check = validate_common(run)
    if not run.is_published:
        return finish_report(run, report)
    index = load_index(run)
    entry = run.manifest["inputs"][0]
    check("index_rotation", index["rotation"]["sha256"] == entry["sha256"]
          and index["rotation"]["pivot_id"] == entry["pivot_id"])
    resampled = [r for r in index["rows"] if "resampled" in r]
    if resampled:
        params = run.artifact_path("fit-parameters")
        with h5py.File(params, "r") as handle:
            for row in resampled:
                record = json.loads(handle[row["fit_id"]].attrs[RECORD_ATTR])
                values = handle[row["fit_id"]]["Values"]
                e = values["<MCObservable><Info>E 0 n re<|Info><|MCObservable>"][:]
                ok = (record["status"] == row["status"]
                      and record["replica_success"] == row["resampled"]["replica_success"]
                      and e[0] == row["parameters"]["E"]["value"])
                if row["status"] == "complete":
                    ok = ok and abs(jackknife_error(e) - row["parameters"]["E"]["error"]) <= 1e-14
                check(f"{row['fit_id']}:record", ok)
    return finish_report(run, report)
