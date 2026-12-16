"""MDWF fit and review gate: fvspec ROT 0 fits vs the archived a12m375 fit scans.

Compares, for the published scans planned against a rotate run:

* early3 scan, ``rot0-forward2-5-14`` vs ``early_two_exp`` group
  ``early_m0_forward2_5_14``: screening chi2/Q/seed chi2, strict Cholesky
  (rank 10, dof 6), all 72 slots of A, E, B, gap, the per-replica records,
  aE0 = 0.501993658431556 and SE 0.005709672134569708;
* primary scan, ``rot0-forward2-5-14`` (five seeds) vs the archived
  ``five_seed_check`` and its reuse rule (dchi2 < .01, dE < .005);
* primary scan, ``rot0-forward2-3-14`` vs the archived screened [3,14] row
  (central-only, Q = 4.33e-8);
* a choices file reloads to the same scan-index row and HDF5 fit record.

Usage (inside a job, from the project root):
    python scripts/check_fit_gate.py EARLY_SCAN PRIMARY_SCAN CHOICES --out gates/fit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from fvspec import Project
from fvspec.stages import scan

ARCHIVE = Path("/latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/analysis/a12m375/"
               "fit_scans")
EARLY_GROUP = "early_m0_forward2_5_14"
NAMES = ("A", "E", "B", "gap")
REFERENCE = {"E": 0.501993658431556, "E_error": 0.005709672134569708,
             "chi2": 4.377415400557839, "Q": 0.6257432364451287}
REL_EXACT = 1e-12
"""Relative tolerance for a same-recipe reproduction (bitwise expected; allow last-ulp drift)."""


def values_key(name: str) -> str:
    return f"<MCObservable><Info>{name} 0 n re<|Info><|MCObservable>"


def archived_row(sub: str, start: int, tag: str | None = None) -> dict:
    for row in json.loads((ARCHIVE / sub / "scan.json").read_text()):
        if (row.get("level") == 0 and row.get("form") == "forward2" and row.get("start") == start
                and row.get("stop") == 14 and (tag is None or row.get("tag") == tag)):
            return row
    raise KeyError(f"{sub}: no ROT0 forward2 [{start},14] row")


class Gate:
    def __init__(self):
        self.checks: dict[str, dict] = {}

    def rel(self, name, measured, expected, tol=REL_EXACT):
        m, e = np.asarray(measured, dtype=float), np.asarray(expected, dtype=float)
        ok = m.shape == e.shape
        diff = float(np.max(np.abs(m - e))) if ok and m.size else None
        rel = diff / max(float(np.max(np.abs(e))), np.finfo(float).tiny) if ok and m.size else None
        self.checks[name] = {"max_abs_diff": diff, "max_rel_diff": rel, "tolerance_rel": tol,
                             "passed": bool(ok and rel is not None and rel <= tol),
                             **({"measured": float(m), "expected": float(e)} if m.ndim == 0
                                else {"shape": list(m.shape)})}

    def eq(self, name, measured, expected):
        self.checks[name] = {"measured": measured, "expected": expected,
                             "passed": measured == expected}

    def true(self, name, value, **detail):
        self.checks[name] = {"passed": bool(value), **detail}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("early")
    ap.add_argument("primary")
    ap.add_argument("choices")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    project = Project.discover()
    g = Gate()
    info: dict[str, dict] = {}

    # -- early3 scan: the stored fit ------------------------------------------
    early = project.run(args.early)
    index = scan.load_index(early)
    row = scan.find_row(index, "rot0-forward2-5-14")
    arch = archived_row("early_two_exp", 5)
    central = row["central"]
    g.eq("early:status", row["status"], "complete")
    g.eq("early:whitening", [row["covariance"]["whitening_source"], row["covariance"]["rank"],
                             row["dof"]], ["cholesky", arch["rank"], arch["dof"]])
    g.rel("early:correlation_condition", row["covariance"]["correlation_condition"],
          arch["condition"], tol=1e-9)
    g.rel("early:normalization_scale", row["normalization"]["scale"], arch["scale"])
    g.rel("early:screening_chi2", central["chi2"], REFERENCE["chi2"])
    g.rel("early:screening_Q", central["Q"], REFERENCE["Q"])
    seed_chi2 = sorted(t["chi2"] for t in row["central_trials"] if "chi2" in t)
    g.rel("early:seed_chi2", seed_chi2, arch["seed_chi2"])
    g.rel("early:screening_params", [central["params"][n] for n in NAMES],
          [arch["params"][n] for n in NAMES])
    g.eq("early:central_success", central["success"], arch["success"])
    e = row["parameters"]["E"]
    g.rel("early:aE0_slot0", e["value"], REFERENCE["E"])
    g.rel("early:aE0_jackknife_error", e["error"], REFERENCE["E_error"])
    g.rel("early:aE0_library_error", e["library_error"], REFERENCE["E_error"])
    for n in NAMES:
        g.rel(f"early:{n}_value_error", [row["parameters"][n]["value"],
                                         row["parameters"][n]["error"]],
              [arch["parameters"][n]["value"], arch["parameters"][n]["error"]])
    g.rel("early:E1_derived", [row["derived"]["E1"]["value"], row["derived"]["E1"]["error"]],
          [arch["derived_parameters"]["E1"]["value"], arch["derived_parameters"]["E1"]["error"]])
    fid = row["fit_id"]
    with (h5py.File(early.artifact_path("fit-parameters"), "r") as ours,
          h5py.File(ARCHIVE / "early_two_exp" / "fit_parameters.hdf5", "r") as theirs):
        g.eq("early:param_order", [str(x) for x in ours[fid].attrs["ParamOrder"]],
             [str(x) for x in theirs[EARLY_GROUP].attrs["ParamOrder"]])
        for n in NAMES:
            a = ours[fid]["Values"][values_key(n)][:]
            b = theirs[EARLY_GROUP]["Values"][values_key(n)][:]
            g.rel(f"early:{n}_all_72_slots", a, b)
            g.true(f"early:{n}_slots_bitwise", a.shape == b.shape == (72,)
                   and bool(np.array_equal(a, b)))
        record = json.loads(ours[fid].attrs[scan.RECORD_ATTR])
    g.eq("early:fit_record", [record["status"], record["central_success"],
                              record["covariance_policy"], len(record["replica_success"]),
                              all(record["replica_success"]), record["failed_replicas"]],
         ["complete", True, {"kind": "fixed-full-jackknife-per-window",
                             "whitening": "full-rank-cholesky"}, 71, True, []])
    with (h5py.File(early.artifact_path("fit-records"), "r") as ours,
          h5py.File(ARCHIVE / "early_two_exp" / "fit_records.hdf5", "r") as theirs):
        o, t = ours[fid], theirs[EARLY_GROUP]
        g.eq("early:records_resamp_idx", [int(x) for x in o["ResampIdx"][:]],
             [int(x) for x in t["ResampIdx"][:]])
        g.eq("early:records_success", [bool(x) for x in o["Success"][:]],
             [bool(x) for x in t["Success"][:]])
        g.rel("early:records_params", o["Params"][:], t["Params"][:])
        g.rel("early:records_chi2", o["Chi2"][:], t["Chi2"][:])
        g.eq("early:records_n_iterations", [int(x) for x in o["NIterations"][:]],
             [int(x) for x in t["NIterations"][:]])

    # -- primary scan: five seeds and the screened [3,14] window -------------
    primary = project.run(args.primary)
    pindex = scan.load_index(primary)
    five = archived_row("two_exp_primary", 5)["five_seed_check"]
    p5 = scan.find_row(pindex, "rot0-forward2-5-14")
    g.eq("primary5:status", p5["status"], "complete")
    g.rel("primary5:best_chi2", p5["central"]["chi2"], five["chi2"])
    g.rel("primary5:best_E", p5["central"]["params"]["E"], five["params"]["E"], tol=1e-9)
    g.rel("primary5:Q", p5["central"]["Q"], five["Q"])
    g.rel("primary5:seed_chi2", sorted(t["chi2"] for t in p5["central_trials"] if "chi2" in t),
          five["seed_chi2"], tol=1e-9)
    dchi2 = abs(p5["central"]["chi2"] - central["chi2"])
    de = abs(p5["central"]["params"]["E"] - central["params"]["E"])
    g.true("primary5:reuse_rule_vs_early3", dchi2 < .01 and de < .005, delta_chi2=dchi2,
           delta_E=de)
    g.rel("primary5:slot0_E_vs_early3", p5["parameters"]["E"]["value"], e["value"], tol=1e-7)
    # Informational: the archive never resampled the five-seed optimum (it reused
    # the early3 JK result under the rule above), so there is no archived value.
    # Replica fits start from a different x0 and stop within the minimizer tolerance.
    info["primary5_vs_early3_E_error"] = {
        "five_seed": p5["parameters"]["E"]["error"], "early3": e["error"],
        "relative_difference": abs(p5["parameters"]["E"]["error"] - e["error"]) / e["error"]}
    a3 = archived_row("two_exp_primary", 3)
    p3 = scan.find_row(pindex, "rot0-forward2-3-14")
    g.eq("primary3:status_central_only", p3["status"], "central-only")
    g.true("primary3:archived_screened", bool(a3.get("screened")) and a3.get("parameters") is None,
           screened=a3.get("screened"))
    g.rel("primary3:Q", p3["central"]["Q"], a3["Q"], tol=1e-6)
    g.rel("primary3:chi2", p3["central"]["chi2"], a3["chi2"], tol=1e-9)
    g.true("primary3:no_error", "parameters" not in p3 and "resampled" not in p3,
           reason=p3.get("reason"))

    # -- the reviewed choice reloads to the same fit record -------------------
    loaded = project.choices(args.choices)
    (resolved,) = loaded["resolved"].values()
    g.eq("choice:row_is_early_row", resolved.row == row, True)
    g.eq("choice:fit_record", resolved.fit_record == record, True)
    g.eq("choice:pins", [resolved.choice.scan_run, resolved.choice.fit_id,
                         resolved.choice.fit_parameters_sha256],
         [early.run_id, fid, early.artifact("fit-parameters")["sha256"]])
    g.eq("choice:estimate", [resolved.choice.estimate.value, resolved.choice.estimate.error],
         [e["value"], e["error"]])

    passed = all(c["passed"] for c in g.checks.values())
    report = {"gate": "mdwf-fit-and-review", "early_scan": early.identities(),
              "primary_scan": primary.identities(), "choices": str(loaded["path"]),
              "archive": str(ARCHIVE), "reference": REFERENCE, "checks": g.checks, "informational": info,
              "passed": passed, "failed": [k for k, c in g.checks.items() if not c["passed"]]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "failed")}, indent=2))
    for k, c in g.checks.items():
        print(f"{'ok ' if c['passed'] else 'FAIL'} {k}: "
              + json.dumps({x: c[x] for x in c if x != "passed"}, default=str)[:200])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
