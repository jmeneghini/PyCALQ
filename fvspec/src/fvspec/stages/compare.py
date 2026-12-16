"""The compare stage worker: pivot, subspace and window stability of a reviewed baseline.

Inputs are published artifacts only (see :mod:`fvspec.resolve_compare`). The
worker

1. takes the full-sample correlator matrix at ``metric_time`` from the
   baseline rotation's own input (the common metric ``M``);
2. for every candidate rotation, matches its states to the baseline's in ``M``
   (overlaps, one-to-one assignment, ambiguity, missing counterparts) and
   compares the configured clusters as subspaces;
3. pairs each chosen or provisional baseline fit with the candidate scan's fit
   of the **matched** level on the same window and model, and forms paired
   differences only when both replica orders are recorded and identical;
4. records a failed candidate rotation (e.g. the negative-eigenvalue alarm)
   with its message, eigenvalue and the unchanged cut;
5. tabulates start-time and endpoint dependence of the baseline scan (plus
   endpoint-extension scans), with paired differences and the replica slots
   at each parameter bound (which side);
6. records the choice statuses it read. It writes no choice and promotes
   nothing; review flags only name what a reviewer must look at.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .. import stability as numerics
from ..errors import InputIdentityError
from ..identity import file_digest
from ..paths import AttemptPaths
from ..runs import RunHandle
from .common import _Checks, _clean, _now, finish_report, run_attempt, validate_common
from .scan import jackknife_error, row_flags, values_key

COMPARISON_SCHEMA = "fvspec.comparison/1"
REFERENCE_CHECK = "jackknife_vs_reference_all_replicas"


def _verified(entry: dict[str, Any], kind: str | None = None) -> Path:
    item = entry["artifacts"][kind] if kind else entry
    path = Path(item["path"] if kind else item["locator"])
    digest = file_digest(path)
    if digest != item["sha256"]:
        raise InputIdentityError(f"{entry['name']} {kind or entry['role']}: {path} digest "
                                 f"{digest} differs from frozen {item['sha256']}")
    return path


def _metric(science: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    from slat.correlators import parse_operator
    from slat.io import SigmondLoader
    from slat.sampling import SamplingInfo

    m = science["metric"]
    ops = [parse_operator(op) for op in science["baseline"]["settings"]["basis"]]
    index = SigmondLoader(m["locator"], group=m["group"]).correlators
    plan = SamplingInfo.jackknife_for(index.ensemble_info) if m["data"] == "bins" else None
    matrix = index.matrix(ops, [m["time"]], hermitian=True, subtract_vev=False,
                          key_form=m.get("key_form"), sampling_info=plan)
    return (np.asarray(matrix.values.full_sample_value)[0],
            [str(op) for op in matrix.operators])


def _pivot(entry: dict[str, Any], project) -> tuple[Any, dict[str, Any]]:
    from slat.correlators import SinglePivot

    run = project.run(entry["run_id"])
    group = run.artifact("pivot")["group"]
    pivot = SinglePivot.read(_verified(entry, "pivot"), group=group)
    summary = json.loads(_verified(entry, "pivot-summary").read_text())
    validation = json.loads(run.paths.validation.read_text())
    return pivot, {"summary": summary, "validation": validation,
                   "order": json.loads(_verified(entry, "replica-order").read_text())}


class _Scan:
    """A published scan's index rows and parameter samplings (verified digests)."""

    def __init__(self, entry: dict[str, Any], project):
        self.run_id = entry["run_id"]
        self.index = json.loads(_verified(entry, "scan-index").read_text())
        self.params = _verified(entry, "fit-parameters")
        self.preset = project.run(self.run_id).resolved()["science"]["preset"]
        self.rows = self.index["rows"]

    def find(self, level: int, tmin: int, tmax: int, model: str) -> dict[str, Any] | None:
        hits = [r for r in self.rows if (r["level"], r["tmin"], r["tmax"], r["model"])
                == (level, tmin, tmax, model)]
        return hits[0] if hits else None

    def by_id(self, fid: str) -> dict[str, Any]:
        (row,) = [r for r in self.rows if r["fit_id"] == fid]
        return row

    def arrays(self, row: dict[str, Any]) -> dict[str, np.ndarray] | None:
        import h5py

        if "hdf5" not in row:
            return None
        with h5py.File(self.params, "r") as handle:
            group = handle[row["hdf5"]["group"]]
            return {n: np.asarray(group["Values"][values_key(n)][:], dtype=float)
                    for n in row["params"]}

    def summary(self, row: dict[str, Any], *, sides: bool = False) -> dict[str, Any]:
        central = row.get("central") or {}
        params = row.get("parameters") or {}
        e = params.get("E") or {}
        out = {"scan_run": self.run_id, "fit_id": row["fit_id"], "level": row["level"],
               "observable": row["observable"], "window": [row["tmin"], row["tmax"]],
               "tmin": row["tmin"], "tmax": row["tmax"],
               "model": row["model"], "purpose": row["purpose"], "status": row["status"],
               "E": ({"value": e["value"], **({"error": e["error"]} if "error" in e else {})}
                     if e else ({"value": central["params"]["E"]} if central else None)),
               "chi2": central.get("chi2"), "dof": row.get("dof"), "Q": central.get("Q"),
               "central_params": central.get("params"),
               "n_failed": (len(row["resampled"]["failed_replicas"])
                            if "resampled" in row else None),
               "competing_minima": central.get("competing_minima"),
               "central_boundary": central.get("boundary"),
               "flags": row_flags(row)}
        if row.get("reason"):
            out["reason"] = row["reason"]
        if row.get("reused_from"):
            out["reused_from"] = {k: row["reused_from"][k] for k in ("run_id", "fit_id")}
        if "diagnostics" in row:
            d = row["diagnostics"]
            out["bound_counts"] = d["bound_counts"]
            out["identifiable"] = d.get("identifiable")
            out["energy_constrained"] = d.get("energy_constrained")
        if central:
            spec = self.preset["models"][row["model"]]
            margin = (self.preset.get("diagnostics") or {}).get("bound_margin", 1e-5)
            out["central_at_bound"] = numerics.central_at_bound(central["params"], spec["bounds"],
                                                                margin)
            if sides:
                arrays = self.arrays(row)
                if arrays is not None:
                    out["bound_hits"] = numerics.bound_hits(arrays, spec["bounds"], margin)
        return out


def _order(record: dict[str, Any], rotation: dict[str, Any] | None) -> dict[str, Any]:
    """Replica-order evidence of one rotation: frozen record plus its published files."""
    out = dict(record)
    if rotation is not None:
        stored = rotation["order"]
        checks = rotation["validation"].get("checks", {})
        out["replicas_json_sample_ids_sha256"] = stored.get("sample_ids_sha256")
        out["replica_slots"] = stored.get("replica_slots")
        ref = checks.get(REFERENCE_CHECK)
        out["reference_check"] = (None if ref is None else
                                  {"name": REFERENCE_CHECK, "passed": bool(ref.get("passed"))})
        if stored.get("sample_ids_sha256") != record.get("sample_ids_sha256"):
            out["sample_ids_sha256"] = None  # contradictory evidence: not established
    return out


def _compute(run: RunHandle, attempt: AttemptPaths) -> tuple[list[dict], dict[str, Any]]:
    from ..specs import ChoicesFile, load_spec

    project = run.project
    science = run.resolved()["science"]
    entries = run.manifest["inputs"]
    by_role: dict[str, list[dict]] = {}
    for e in entries:
        by_role.setdefault(e["role"], []).append(e)
    checks = _Checks()
    review = science["review"]
    rule = science["matching"]

    choices_entry = by_role["choices"][0]
    choices = load_spec(ChoicesFile, _verified(choices_entry))
    picked = [c for c in choices.choices if c.status != "unset"]

    metric, metric_ops = _metric(science)
    checks.equal("metric_basis_order", metric_ops, science["baseline"]["settings"]["basis"])
    checks.close("metric_hermitian", metric, metric.conj().T, tol=1e-12)

    base_entry = by_role["baseline-rotation"][0]
    base_pivot, base_info = _pivot(base_entry, project)
    base_T = np.asarray(base_pivot.transformation)
    checks.equal("baseline_pivot_basis", [str(op) for op in base_pivot.operators], metric_ops)
    checks.close("baseline_metric_identity", base_T.conj().T @ metric @ base_T,
                 np.eye(base_T.shape[1]), tol=1e-10)
    base_order = _order(science["baseline"]["replica_order"], base_info)
    base_scan = _Scan(by_role["baseline-scan"][0], project)
    base_rows = {c.level: base_scan.by_id(c.fit_id) for c in picked}
    base_arrays = {lv: base_scan.arrays(r) for lv, r in base_rows.items()}
    for lv, row in base_rows.items():
        if row["status"] == "complete":
            checks.close(f"baseline_rot{lv}_E_error", jackknife_error(base_arrays[lv]["E"]),
                         row["parameters"]["E"]["error"], tol=0.0)

    rotations = {e["run_id"]: e for e in by_role.get("candidate", [])}
    failures = {e["failed_run_id"]: e for e in by_role.get("candidate-failure", [])}
    scans = {e["run_id"]: e for e in by_role.get("candidate-scan", [])}
    candidates, orders = [], {}
    for cand in science["candidates"]:
        record = {"index": cand["index"], "role": cand.get("role", ""),
                  "rotation_run": cand["run_id"], "label": cand.get("label"),
                  "settings": cand["settings"], "status": cand["status"],
                  "td": cand["settings"]["td"], "t0": cand["settings"]["t0"],
                  "tN": cand["settings"]["tN"]}
        base_set = science["baseline"]["settings"]
        record["cut_unchanged"] = all(cand["settings"][k] == base_set[k]
                                      for k in ("min_inv_condition", "negative_eigenvalue_alarm"))
        checks.equal(f"cand{cand['index']}_cut_unchanged", record["cut_unchanged"], True)
        if cand["status"] == "failed":
            outcome = json.loads(_verified(failures[cand["run_id"]]).read_text())
            record["failure"] = outcome.get("error", "")
            record["attempt_id"] = outcome.get("attempt_id")
            alarm = numerics.alarm_eigenvalue(record["failure"])
            record["alarm"] = (None if alarm is None else
                               {"eigenvalue": alarm[0], "alarm": alarm[1]})
            record["fits"] = []
            candidates.append(record)
            continue
        entry = rotations[cand["run_id"]]
        pivot, info = _pivot(entry, project)
        T = np.asarray(pivot.transformation)
        checks.equal(f"cand{cand['index']}_basis", [str(op) for op in pivot.operators], metric_ops)
        order = _order(cand["replica_order"], info)
        orders[cand["run_id"]] = order
        overlaps = numerics.overlap_matrix(base_T, T, metric)
        checks.equal(f"cand{cand['index']}_overlaps_in_range",
                     bool(np.all(overlaps >= 0) and np.all(overlaps <= 1 + 1e-10)), True)
        match = numerics.match_states(overlaps, ambiguous_overlap_below=rule["ambiguous_overlap_below"],
                                      ambiguous_gap_below=rule["ambiguous_gap_below"])
        mapping = {m["baseline"]: m["candidate"] for m in match["matching"]}
        checks.equal(f"cand{cand['index']}_one_to_one", len(set(mapping.values())), len(mapping))
        pv = info["validation"].get("pivot", {})
        record.update(
            pivot_id=pivot.identifier, rank=int(T.shape[1]),
            metric_rank=pv.get("metric_rank"), warnings=pv.get("warnings", []),
            summary=info["summary"], overlaps_squared=overlaps.tolist(), **match,
            first_pair_subspace_cosines_squared=numerics.subspace_record(
                base_T, T, metric, cluster=[0, 1], mapping=mapping)["cosines_squared"],
            subspaces=[numerics.subspace_record(base_T, T, metric, cluster=c, mapping=mapping)
                       for c in science["subspaces"]])
        record["replica_order"] = order
        cand_scan = _Scan(scans[cand["scan_run"]], project) if cand.get("scan_run") else None
        record["scan_run"] = cand.get("scan_run")
        fits = []
        for choice in picked:
            lv = choice.level
            base_row = base_rows[lv]
            item: dict[str, Any] = {
                "level": lv, "choice_status": choice.status,
                "baseline": {**base_scan.summary(base_row), "rotation_run":
                             science["baseline"]["rotation_run"],
                             "pivot_id": base_pivot.identifier}}
            m = next((m for m in match["matching"] if m["baseline"] == lv), None)
            if m is None:
                item.update(match=None, candidate=None,
                            paired={"status": "refused", "reason": "missing counterpart"},
                            review_flags=["missing-counterpart"],
                            missing_reason=match["missing_reasons"][str(lv)])
                fits.append(item)
                continue
            item["match"] = {k: m[k] for k in ("candidate", "overlap_squared", "second_best",
                                                "ambiguous", "is_row_best")}
            cand_row = None if cand_scan is None else cand_scan.find(
                m["candidate"], choice.tmin, choice.tmax, choice.model)
            if cand_row is None:
                fit = {"level": m["candidate"], "status": "not-fitted",
                       "window": [choice.tmin, choice.tmax], "model": choice.model,
                       "reason": ("no candidate scan" if cand_scan is None else
                                  f"scan {cand_scan.run_id} has no {choice.model} fit of level "
                                  f"{m['candidate']} on [{choice.tmin},{choice.tmax}]")}
                paired = {"status": "refused", "reason": "no candidate fit"}
            else:
                fit = {**cand_scan.summary(cand_row), "rotation_run": cand["run_id"],
                       "pivot_id": pivot.identifier}
                if base_row["status"] == "complete" and cand_row["status"] == "complete":
                    paired = numerics.paired_difference(
                        base_arrays[lv]["E"], cand_scan.arrays(cand_row)["E"], base_order, order)
                else:
                    paired = {"status": "refused",
                              "reason": f"fit status baseline {base_row['status']!r}, candidate "
                                        f"{cand_row['status']!r}: no complete replica set"}
            item["candidate"] = fit
            item["paired"] = paired
            item["review_flags"] = numerics.review_flags(
                m, fit, paired, min_q=review["min_Q"], paired_z=review["paired_z"])
            fits.append(item)
        record["fits"] = fits
        candidates.append(record)

    verified = [numerics.same_replica_order(base_order, o) for o in orders.values()]
    replica = {"baseline": base_order, "candidates": orders,
               "verified": all(ok for ok, _ in verified),
               "reasons": sorted({why for _, why in verified}),
               "rule": "paired differences only when sample-ID digest, replica count and "
                       "full-sample slot agree (slot k deletes bin k-1 in input order)"}

    windows = None
    if science.get("windows"):
        windows = _windows(science, base_scan, by_role, project, picked, base_rows, base_arrays,
                           base_order)

    statuses = {str(c.level): c.status for c in choices.choices}
    after = file_digest(_verified(choices_entry))
    checks.equal("choices_unchanged", after, science["choices"]["sha256"])
    selection = {"choices": science["choices"]["name"], "sha256": after, "statuses": statuses,
                 "unset_levels": sorted(c.level for c in choices.choices if c.status == "unset"),
                 "provisional_levels": sorted(c.level for c in choices.choices
                                              if c.status == "provisional"),
                 "qualifications": {str(c.level): c.qualification for c in choices.choices
                                    if c.qualification},
                 "promotes": False,
                 "note": "a comparison reads choices and never writes, promotes or demotes one"}

    doc = {
        "schema": COMPARISON_SCHEMA, "run_id": run.run_id, "created": _now(),
        "matching_method": {
            **rule, "metric": {k: science["metric"][k] for k in ("time", "source", "locator",
                                                                  "sha256")},
            "overlap": "|v_r^H M v_c|^2 / ((v_r^H M v_r)(v_c^H M v_c))",
            "assignment_impl": "scipy.optimize.linear_sum_assignment(-overlaps)",
            "ambiguity": "overlap < ambiguous_overlap_below or best - second_best < "
                         "ambiguous_gap_below (baseline row)",
            "subspaces": "squared singular values of A^H M B of metric-orthonormalised baseline "
                         "cluster and matched candidate columns (squared principal cosines)"},
        "review_rules": {**review, "flags": "ambiguous-identity, missing-counterpart, "
                         "not-fitted, fit-<status>, low-Q (Q < min_Q), paired-shift "
                         "(|z| >= paired_z); recorded only"},
        "baseline": {**science["baseline"], "pivot_id": base_pivot.identifier,
                     "rank": int(base_T.shape[1]), "summary": base_info["summary"]},
        "candidates": candidates,
        "replica_order": replica,
        "windows": windows,
        "selection": selection,
    }
    doc = _clean(doc)
    out = attempt.artifacts / "comparison.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    checks.equal("comparison_roundtrip", json.loads(out.read_text()), doc)

    upstream = [e["identity_digest"] for e in entries]
    artifacts = [{"kind": "comparison", "path": out.relative_to(run.paths.root).as_posix(),
                  "sha256": file_digest(out), "bytes": out.stat().st_size, "upstream": upstream,
                  "format": "json", "schema": COMPARISON_SCHEMA}]
    validation = {
        "schema_version": 1, "run_id": run.run_id, "attempt_id": attempt.id,
        "scope": "compare: metric, pivots, matching, paired orders, choices untouched",
        "inputs": [{"name": e["name"], "role": e["role"], "sha256": e["sha256"],
                    "verified": "digest-at-execution"} for e in entries],
        "checks": _clean(checks.items), "validated": _now(),
        "passed": checks.passed, "failed": checks.failures(),
    }
    return artifacts, validation


def _windows(science, base_scan: _Scan, by_role, project, picked, base_rows, base_arrays,
             base_order) -> dict[str, Any]:
    model = science["windows"]["model"]
    extra = [_Scan(e, project) for e in by_role.get("window-scan", [])]
    start_time = [base_scan.summary(r, sides=True) for r in base_scan.rows
                  if r["purpose"] == "main"]
    pairs = []
    levels = sorted({r["level"] for r in base_scan.rows})
    for lv in levels:
        rows = sorted((r for r in base_scan.rows if r["level"] == lv and r["purpose"] == "main"
                       and r["model"] == model and r["status"] == "complete"),
                      key=lambda r: r["tmin"])
        for a, b in zip(rows, rows[1:]):
            p = numerics.paired_difference(base_scan.arrays(a)["E"], base_scan.arrays(b)["E"],
                                           base_order, base_order)
            pairs.append({"level": lv, "first": a["tmin"], "second": b["tmin"],
                          "tmax": [a["tmax"], b["tmax"]], **p})
    endpoint = []
    for choice in picked:
        lv = choice.level
        seen = {}
        for scan in [base_scan, *extra]:
            for r in scan.rows:
                if (r["level"], r["tmin"], r["model"]) == (lv, choice.tmin, model) \
                        and r["tmax"] not in seen:
                    seen[r["tmax"]] = (scan, r)
        for tmax in sorted(seen):
            scan, r = seen[tmax]
            item = {**scan.summary(r, sides=True), "tmin": r["tmin"], "tmax": tmax,
                    "chosen_fit": base_rows[lv]["fit_id"]}
            if r["status"] == "complete" and base_rows[lv]["status"] == "complete":
                p = numerics.paired_difference(base_arrays[lv]["E"], scan.arrays(r)["E"],
                                               base_order, base_order)
                item.update(delta_from_primary=p.get("delta"), paired_error=p.get("paired_error"),
                            paired_z=p.get("z"), paired_status=p["status"])
            else:
                item.update(delta_from_primary=None, paired_error=None, paired_z=None,
                            paired_status="refused: fit not complete")
            endpoint.append(item)
    return {"model": model, "scans": [base_scan.run_id, *[s.run_id for s in extra]],
            "start_time": start_time, "paired_start_differences": pairs, "endpoint": endpoint,
            "bound_hits_rule": "replica slot k (1..N) within bound_margin of the fit bound; "
                               "lower/upper says which side"}


def execute(run: RunHandle, *, profile: dict[str, Any] | None = None,
            argv: list[str] | None = None,
            before_publish: Callable[[AttemptPaths], None] | None = None,
            accept_code_change: str | None = None) -> dict[str, Any]:
    return run_attempt(run, "compare", _compute, profile=profile, argv=argv,
                       before_publish=before_publish, accept_code_change=accept_code_change)


def load_comparison(run: RunHandle) -> dict[str, Any]:
    return json.loads(run.artifact_path("comparison").read_text())


def validate_published(run: RunHandle) -> dict[str, Any]:
    report, check = validate_common(run)
    if not run.is_published:
        return finish_report(run, report)
    doc = load_comparison(run)
    check("comparison_schema", doc.get("schema") == COMPARISON_SCHEMA
          and doc.get("run_id") == run.run_id)
    check("promotes_nothing", doc["selection"]["promotes"] is False)
    entry = next(e for e in run.manifest["inputs"] if e["role"] == "choices")
    path = Path(entry["locator"])
    check("choices_unchanged", path.is_file() and file_digest(path) == entry["sha256"],
          locator=str(path))
    return finish_report(run, report)


def view(doc: dict[str, Any]) -> dict[str, Any]:
    """A compact review of a comparison: one line per candidate and fit."""
    out = {"run_id": doc["run_id"], "baseline": {k: doc["baseline"][k] for k in
                                                 ("rotation_run", "scan_run", "pivot_id", "rank")},
           "replica_order_verified": doc["replica_order"]["verified"], "candidates": []}
    for c in doc["candidates"]:
        item = {k: c.get(k) for k in ("rotation_run", "scan_run", "role", "td", "t0", "tN",
                                      "status", "rank", "missing_matches", "alarm",
                                      "cut_unchanged")}
        item["fits"] = [{
            "level": f["level"], "status": f["choice_status"],
            "candidate_level": (f.get("match") or {}).get("candidate"),
            "overlap_squared": (f.get("match") or {}).get("overlap_squared"),
            "ambiguous": (f.get("match") or {}).get("ambiguous"),
            "window": f["baseline"]["window"],
            "E_baseline": f["baseline"]["E"],
            "E_candidate": (f.get("candidate") or {}).get("E"),
            "Q_candidate": (f.get("candidate") or {}).get("Q"),
            "z": f["paired"].get("z"), "flags": f["review_flags"]} for f in c["fits"]]
        item["subspaces"] = [{k: s[k] for k in ("baseline_modes", "candidate_modes",
                                                  "missing_modes", "cosines_squared")}
                             for s in c.get("subspaces", [])]
        out["candidates"].append(item)
    out["selection"] = doc["selection"]
    if doc.get("windows"):
        w = doc["windows"]
        out["windows"] = {"scans": w["scans"], "start_time_rows": len(w["start_time"]),
                          "endpoint_rows": len(w["endpoint"]),
                          "paired_start_differences": len(w["paired_start_differences"])}
    return out


def format_view(v: dict[str, Any]) -> str:
    def num(x, f="{:.5f}"):
        return "-" if x is None else f.format(x)

    lines = [f"comparison {v['run_id']}",
             f"baseline rotation {v['baseline']['rotation_run']} (rank {v['baseline']['rank']}), "
             f"scan {v['baseline']['scan_run']}; replica order verified: "
             f"{v['replica_order_verified']}"]
    for c in v["candidates"]:
        head = f"\n(td,t0,tN)=({c['td']},{c['t0']},{c['tN']}) {c['rotation_run']} [{c['role']}]"
        if c["status"] == "failed":
            lines.append(head + f": FAILED, alarm {c['alarm']}, cut unchanged {c['cut_unchanged']}")
            continue
        lines.append(head + f": rank {c['rank']}, missing {c['missing_matches']}, "
                            f"scan {c['scan_run']}")
        lines.append("  lvl status       cand  ovl^2   amb  window   E_base     E_cand     Q_cand"
                     "    z      flags")
        for f in c["fits"]:
            eb, ec = f["E_baseline"] or {}, f["E_candidate"] or {}
            lines.append(f"  {f['level']:>3} {f['status']:<12} {str(f['candidate_level']):>4} "
                         f"{num(f['overlap_squared'], '{:.4f}'):>6} {str(f['ambiguous']):>5} "
                         f"{str(f['window']):<8} {num(eb.get('value')):>9} "
                         f"{num(ec.get('value')):>9} {num(f['Q_candidate'], '{:.3g}'):>8} "
                         f"{num(f['z'], '{:+.2f}'):>6}  {','.join(f['flags'])}")
        for s in c["subspaces"]:
            lines.append(f"  subspace {s['baseline_modes']} -> {s['candidate_modes']} "
                         f"missing {s['missing_modes']}: cos^2 "
                         f"{[round(x, 4) for x in s['cosines_squared']]}")
    sel = v["selection"]
    lines.append(f"\nselection {sel['choices']}: unset {sel['unset_levels']}, provisional "
                 f"{sel['provisional_levels']}; promotes nothing")
    if "windows" in v:
        lines.append(f"windows: {v['windows']}")
    return "\n".join(lines)
