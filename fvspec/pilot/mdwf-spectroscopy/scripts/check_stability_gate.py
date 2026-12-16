"""Plan step 5 gate: compare a published fvspec stability comparison with the archive.

    python scripts/check_stability_gate.py COMPARE_RUN --reference DIR --out gates/X.json \
        [--choices-sha256 SHA] [--perturb]

``DIR`` is the read-only oracle folder (``expected.json``, ``acceptance_cases.json``).
Every check records its tolerance class, expected and measured values and the
difference. The exit status is 1 when any check fails, so a harness propagates
failures. ``--perturb`` shifts one expected value (ROT 0 at td 9) by 1e-6
relative before checking: a negative control that must exit 1.

Plan-vs-archive discrepancies are reported in ``flags`` (never resolved here).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path

TOL = {
    "discrete": {"kind": "exact"},
    "linear_algebra": {"kind": "abs", "abs": 1e-10},
    "fit_central": {"kind": "rel", "rel": 1e-8, "Q_abs": 1e-8},
    "paired": {"kind": "rel", "rel": 1e-8},
    "alarm_text": {"kind": "abs", "abs": 1e-6},
    "plan_rounded": {"kind": "abs", "abs": "half a unit of the last quoted digit"},
    "reuse_rule": {"kind": "abs", "E": 0.005, "chi2": 0.01,
                   "applies": "(8,4,4) refits of baseline rows the archive reused from its early "
                              "scan (archived reuse rule); other quantities reported"},
}
FLOOR = 1e-14
"""Absolute floor of relative comparisons (expected values that are exactly zero)."""


class Gate:
    def __init__(self):
        self.checks: list[dict] = []
        self.flags: list[dict] = []
        self.reported: list[dict] = []

    def report(self, case, name, expected, measured, note):
        """A measured difference with no archived tolerance: recorded, never a pass."""
        diff = None if expected is None or measured is None else abs(measured - expected)
        self.reported.append({"case": case, "name": name, "expected": expected,
                              "measured": measured, "abs_diff": diff,
                              "rel_diff": None if not diff or not expected else diff / abs(expected),
                              "note": note})

    def _add(self, case, name, cls, expected, measured, passed, **extra):
        item = {"case": case, "name": name, "class": cls, "expected": expected,
                "measured": measured, "passed": bool(passed), **extra}
        self.checks.append(item)
        return passed

    def exact(self, case, name, expected, measured):
        return self._add(case, name, "discrete", expected, measured, expected == measured)

    def close(self, case, name, expected, measured, cls, *, abs_tol=None, rel=None):
        if expected is None or measured is None:
            return self._add(case, name, cls, expected, measured, expected is measured,
                             note="missing value")
        diff = abs(float(measured) - float(expected))
        rel_diff = diff / abs(expected) if expected else (0.0 if diff == 0 else math.inf)
        if abs_tol is not None:
            ok, tol = diff <= abs_tol, {"abs": abs_tol}
        else:
            ok, tol = diff <= max(rel * abs(float(expected)), FLOOR), {"rel": rel, "floor": FLOOR}
        return self._add(case, name, cls, expected, measured, ok, abs_diff=diff,
                         rel_diff=rel_diff, tolerance=tol)

    def fit(self, case, name, expected, measured, *, rel=1e-8):
        """E value/error and chi2 relative, Q absolute (archive row vs fvspec summary)."""
        exp_e = expected.get("parameters", {}).get("E") or {"value": expected["params"]["E"]}
        if expected.get("n_failed") not in (0, None):
            exp_e = {"value": exp_e["value"]}
        me = measured.get("E") or {}
        self.close(case, f"{name}:E", exp_e["value"], me.get("value"), "fit_central", rel=rel)
        if exp_e.get("error") is not None or me.get("error") is not None:
            self.close(case, f"{name}:E_error", exp_e.get("error"), me.get("error"),
                       "fit_central", rel=rel)
        self.close(case, f"{name}:chi2", expected["chi2"], measured["chi2"], "fit_central", rel=rel)
        self.close(case, f"{name}:Q", expected["Q"], measured["Q"], "fit_central", abs_tol=1e-8)
        if "n_failed" in expected:
            self.exact(case, f"{name}:n_failed", expected["n_failed"], measured["n_failed"])
        if isinstance(expected.get("bound_counts"), dict):
            self.exact(case, f"{name}:bound_counts", expected["bound_counts"],
                       measured.get("bound_counts"))


def _key(c):
    return (c["td"], c["t0"], c["tN"])


def check(doc: dict, ref: Path, *, choices_sha256: str | None, perturb: bool) -> dict:
    expected = json.loads((ref / "expected.json").read_text())
    cases = json.loads((ref / "acceptance_cases.json").read_text())
    g = Gate()
    cands = {_key(c): c for c in doc["candidates"]}
    by_setting = {(p["td"], p["t0"], p["tN"]): p for p in expected["pivot_settings"]}
    if perturb:
        p = by_setting[(9, 4, 4)]["fits"][0]["parameters"]["E"]
        p["value"] *= 1 + 1e-6

    # -- frozen inputs ---------------------------------------------------------
    fixed = expected["fixed_settings"]["gevp_config"]
    base = doc["baseline"]["settings"]
    g.exact("inputs", "basis_indices", fixed["basis"],
            [int(op.rsplit(" ", 1)[1]) for op in base["basis"]])
    g.exact("inputs", "min_inv_condition", fixed["min_inv_condition"], base["min_inv_condition"])
    g.exact("inputs", "negative_eigenvalue_alarm", fixed["negative_eigenvalue_alarm"],
            base["negative_eigenvalue_alarm"])
    g.exact("inputs", "baseline_rank", fixed["rotation_rank"], doc["baseline"]["rank"])
    g.exact("inputs", "baseline_td_t0_tN", [fixed["td"], fixed["t0"], fixed["tN"]],
            [base["td"], base["t0"], base["tN"]])
    g.flags.append({"case": "inputs", "flag": "IDENTITY: the archive's pivot id "
                    f"{fixed['pivot_id'][:12]}... and rotated-jackknife SHA-256 are sigmondsamplings "
                    "archive identities; fvspec identifies its pivot as "
                    f"{doc['baseline']['pivot_id'][:12]}... and writes its own files. Equality of "
                    "the transformation and every rotated sampling with the archive is the "
                    "Gate 2 evidence (gates/rotation-retained20-retained20-r1.json), not "
                    "re-checked here."})

    # -- replica ordering before any paired difference -------------------------
    ro = doc["replica_order"]
    g.exact("replica-order", "verified", True, ro["verified"])
    for run_id, order in {"baseline": ro["baseline"], **ro["candidates"]}.items():
        g.exact("replica-order", f"{run_id}:reference_check",
                {"name": "jackknife_vs_reference_all_replicas", "passed": True},
                order.get("reference_check"))
        g.exact("replica-order", f"{run_id}:slots", [71, 0],
                [order["num_resamplings"], order["full_sample_slot"]])

    # -- pivots -----------------------------------------------------------------
    for setting in ((8, 4, 4), (9, 4, 4), (10, 5, 5), (10, 5, 4)):
        case = f"pivot{setting}"
        exp, got = by_setting[setting], cands.get(setting)
        if not g.exact(case, "present_and_published", "published",
                       None if got is None else got["status"]):
            continue
        g.exact(case, "rank", exp["rank"], got["rank"])
        g.exact(case, "missing_matches", exp.get("missing_matches", []), got["missing_matches"])
        em = {m["baseline"]: m for m in exp["matching"]}
        gm = {m["baseline"]: m for m in got["matching"]}
        g.exact(case, "matching", {b: m["candidate"] for b, m in em.items()},
                {b: m["candidate"] for b, m in gm.items()})
        g.exact(case, "ambiguous", {b: m["ambiguous"] for b, m in em.items()},
                {b: m["ambiguous"] for b, m in gm.items()})
        g.exact(case, "is_row_best", {b: m["is_row_best"] for b, m in em.items()},
                {b: m["is_row_best"] for b, m in gm.items()})
        for b, m in em.items():
            if b in gm:
                for k in ("overlap_squared", "second_best"):
                    g.close(case, f"rot{b}:{k}", m[k], gm[b][k], "linear_algebra", abs_tol=1e-10)
        fp = got["first_pair_subspace_cosines_squared"]
        for i, v in enumerate(exp["first_pair_subspace_cosines_squared"]):
            g.close(case, f"first_pair_cos2[{i}]", v, fp[i] if i < len(fp) else None,
                    "linear_algebra", abs_tol=1e-10)
        gs = {tuple(s["baseline_modes"]): s for s in got["subspaces"]}
        for s in exp["subspaces"]:
            k = tuple(s["baseline_modes"])
            mine = gs.get(k)
            if not g.exact(case, f"subspace{list(k)}:present", True, mine is not None):
                continue
            for f in ("candidate_modes", "missing_modes", "same_dimension"):
                g.exact(case, f"subspace{list(k)}:{f}", s[f], mine[f])
            for i, v in enumerate(s["cosines_squared"]):
                c = mine["cosines_squared"]
                g.close(case, f"subspace{list(k)}:cos2[{i}]", v, c[i] if i < len(c) else None,
                        "linear_algebra", abs_tol=1e-10)
        # Fits on the matched candidate, same window and form.
        gf = {f["level"]: f for f in got["fits"]}
        reused_levels: set[int] = set()
        for f in exp["fits"]:
            lv, mine = f["level"], gf.get(f["level"])
            name = f"rot{lv}"
            if not g.exact(case, f"{name}:fit_present", True,
                           mine is not None and mine.get("candidate") is not None):
                continue
            c = mine["candidate"]
            g.exact(case, f"{name}:candidate_level", f["candidate"], c["level"])
            g.exact(case, f"{name}:window_form", [f["start"], f["stop"], f["form"]],
                    [*c["window"], c["model"]])
            g.exact(case, f"{name}:window_matches_baseline", mine["baseline"]["window"],
                    c["window"])
            if setting == (8, 4, 4) and mine["baseline"].get("reused_from"):
                # The archive did not refit (8,4,4): its row is the scan.json row, here a
                # complete early fit reused under the archived rule. fvspec refits with five
                # seeds, so only that rule applies; other differences are reported.
                src = mine["baseline"]["reused_from"]
                note = (f"archive (8,4,4) row is a reused early fit ({src['run_id']} "
                        f"{src['fit_id']}); fresh five-seed refit")
                g.close(case, f"{name}:E (reuse rule)", f["parameters"]["E"]["value"],
                        c["E"]["value"], "reuse_rule", abs_tol=0.005)
                g.close(case, f"{name}:chi2 (reuse rule)", f["chi2"], c["chi2"], "reuse_rule",
                        abs_tol=0.01)
                g.exact(case, f"{name}:n_failed", f["n_failed"], c["n_failed"])
                for k, a, b in (("E", f["parameters"]["E"]["value"], c["E"]["value"]),
                                ("E_error", f["parameters"]["E"]["error"], c["E"].get("error")),
                                ("chi2", f["chi2"], c["chi2"]), ("Q", f["Q"], c["Q"])):
                    g.report(case, f"{name}:{k}", a, b, note)
                pr = mine.get("paired") or {}
                for k in ("delta", "paired_error"):
                    g.report(case, f"{name}:paired_{k}", 0.0, pr.get(k), note)
                reused_levels.add(lv)
                continue
            g.fit(case, name, f, c)
        for p in exp["paired_energy_differences_vs_baseline"]:
            lv, mine = p["level"], gf.get(p["level"])
            if lv in reused_levels:
                continue
            pr = (mine or {}).get("paired") or {}
            for k in ("delta", "paired_error", "z"):
                g.close(case, f"rot{lv}:paired_{k}", p[k], pr.get(k), "paired", rel=1e-8)
        for lv in exp.get("missing_matches", []):
            mine = gf.get(lv) or {}
            g.exact(case, f"rot{lv}:missing_reason_recorded", True,
                    bool(mine.get("missing_reason")) and mine.get("candidate") is None)

    # -- ambiguity is flagged regardless of fit quality -------------------------
    for setting in ((10, 5, 5), (10, 5, 4)):
        f3 = next((f for f in cands[setting]["fits"] if f["level"] == 3), None)
        g.exact("rot3-identity", f"{setting}:ambiguous-identity_flag", True,
                f3 is not None and "ambiguous-identity" in f3["review_flags"])
    f3 = next(f for f in cands[(9, 4, 4)]["fits"] if f["level"] == 3)
    g.exact("rot3-identity", "(9, 4, 4):paired-shift_flag_without_ambiguity",
            [False, True], [f3["match"]["ambiguous"], "paired-shift" in f3["review_flags"]])

    # -- alarms -------------------------------------------------------------------
    for alarm in expected["alarms"]:
        setting = (alarm["td"], alarm["t0"], alarm["tN"])
        case = f"alarm{setting}"
        got = cands.get(setting)
        if not g.exact(case, "failed", "failed", None if got is None else got["status"]):
            continue
        import re

        m = re.search(r"eigenvalue (-?[0-9.]+) below alarm (-?[0-9.]+)", alarm["failure"])
        g.close(case, "eigenvalue", float(m.group(1)), (got.get("alarm") or {}).get("eigenvalue"),
                "alarm_text", abs_tol=1e-6)
        g.close(case, "alarm", float(m.group(2)), (got.get("alarm") or {}).get("alarm"),
                "alarm_text", abs_tol=1e-6)
        g.exact(case, "cut_unchanged", True, got["cut_unchanged"])
        g.exact(case, "no_fits", [], got["fits"])

    # -- windows: start time, paired starts, endpoints -----------------------------
    w = doc["windows"]
    mine = {(r["level"], *r["window"], r["model"]): r for r in w["start_time"]}
    rows = expected["start_time_scan"]["rows"]
    g.exact("start-time", "row_count", len(rows), len(mine))
    for r in rows:
        k = (r["level"], r["start"], r["stop"], r["form"])
        if g.exact("start-time", f"{k}:present", True, k in mine):
            g.fit("start-time", str(k), r, mine[k])
    pairs = {(p["level"], p["first"], p["second"]): p for p in w["paired_start_differences"]}
    g.exact("start-time", "paired_count", len(expected["paired_window_differences"]), len(pairs))
    for p in expected["paired_window_differences"]:
        k = (p["level"], p["first"], p["second"])
        got = pairs.get(k, {})
        for f in ("delta", "paired_error", "z"):
            g.close("start-time", f"paired{k}:{f}", p[f], got.get(f), "paired", rel=1e-8)

    r4 = mine.get((4, 6, 14, "forward2"), {})
    g.exact("rot4-gap-bound-start6", "bound_counts.gap", 68, (r4.get("bound_counts") or {}).get("gap"))
    g.exact("rot4-gap-bound-start6", "n_failed", 0, r4.get("n_failed"))
    g.exact("rot4-gap-bound-start6", "central_gap", 2.9999999999999996,
            (r4.get("central_params") or {}).get("gap"))
    g.exact("rot4-gap-bound-start6", "central_at_bound", {"gap": "upper"}, r4.get("central_at_bound"))
    hits = (r4.get("bound_hits") or {}).get("gap", {})
    g.exact("rot4-gap-bound-start6", "replica_sides", [0, 68],
            [len(hits.get("lower", [])), len(hits.get("upper", []))])
    g.exact("rot4-gap-bound-start6", "identifiable", False, r4.get("identifiable"))

    end = {(r["level"], r["tmin"], r["tmax"]): r for r in w["endpoint"]}
    erows = expected["endpoint_results"]["rows"]
    g.exact("endpoint-dependence", "row_count", len(erows), len(end))
    for r in erows:
        k = (r["level"], r["tmin"], r["tmax"])
        got = end.get(k)
        if not g.exact("endpoint-dependence", f"{k}:present", True, got is not None):
            continue
        ge = got.get("E") or {}
        g.close("endpoint-dependence", f"{k}:energy", r["energy"], ge.get("value"), "fit_central",
                rel=1e-8)
        if r["error"] is not None or ge.get("error") is not None:
            g.close("endpoint-dependence", f"{k}:error", r["error"], ge.get("error"),
                    "fit_central", rel=1e-8)
        g.close("endpoint-dependence", f"{k}:chi2", r["chi2"], got["chi2"], "fit_central", rel=1e-8)
        g.exact("endpoint-dependence", f"{k}:dof", r["dof"], got["dof"])
        g.close("endpoint-dependence", f"{k}:Q", r["Q"], got["Q"], "fit_central", abs_tol=1e-8)
        for f, mf in (("delta_from_primary", "delta_from_primary"),
                      ("paired_error", "paired_error"), ("paired_z", "paired_z")):
            # endpoint_results.csv writes an undefined value (z with zero paired error,
            # the chosen fit against itself) as an empty cell; the oracle keeps ''.
            want = None if r[f] == "" else r[f]
            g.close("endpoint-dependence", f"{k}:{f}", want, got.get(mf), "paired", rel=1e-8)
        g.exact("endpoint-dependence", f"{k}:n_failed", r["n_failed"], got["n_failed"])
        g.exact("endpoint-dependence", f"{k}:bound_counts", ast.literal_eval(r["bound_counts"]),
                got.get("bound_counts"))
        g.exact("endpoint-dependence", f"{k}:competing_minima", r["competing_minima"] == "True"
                if isinstance(r["competing_minima"], str) else r["competing_minima"],
                got["competing_minima"])
        g.exact("endpoint-dependence", f"{k}:failure", r["failure"] or "", got.get("failure", ""))

    # -- selection untouched ----------------------------------------------------------
    sel = doc["selection"]
    g.exact("rot5-8-unset", "unset_levels", [5, 6, 7, 8], sel["unset_levels"])
    g.exact("rot5-8-unset", "promotes", False, sel["promotes"])
    arch = {str(s["level"]): s["status"] for s in expected["baseline_choices"]["selection"]}
    g.exact("rot5-8-unset", "qualifications_equal_archived_statuses", arch, sel["qualifications"])
    if choices_sha256:
        g.exact("rot5-8-unset", "choices_digest_before_equals_after",
                choices_sha256.removeprefix("sha256:"), sel["sha256"].removeprefix("sha256:"))
    g.exact("rot5-8-unset", "scan_rows_for_rot5-8_present", [5, 6, 7, 8],
            sorted({r["level"] for r in w["start_time"] if r["level"] in (5, 6, 7, 8)}))

    # -- plan quotes ---------------------------------------------------------------------
    for item in cases["plan_vs_archive"]:
        if "flag" in item:
            g.flags.append({"case": item["case"], "flag": item["flag"]})
            continue
        if not isinstance(item.get("plan"), (int, float)):
            continue
        quoted = repr(item["plan"])
        digits = len(quoted.split(".")[1]) if "." in quoted else 0
        half = 0.5 * 10 ** -digits
        g.close(f"plan:{item['case']}", f"quote {item['quote']}", item["plan"], item["archive"],
                "plan_rounded", abs_tol=half * (1 + 1e-12))

    failed = [c for c in g.checks if not c["passed"]]
    by_case: dict[str, dict] = {}
    for c in g.checks:
        s = by_case.setdefault(c["case"], {"checks": 0, "failed": 0, "max_rel_diff": 0.0,
                                           "max_abs_diff": 0.0})
        s["checks"] += 1
        s["failed"] += not c["passed"]
        if "rel_diff" in c and math.isfinite(c["rel_diff"]):
            s["max_rel_diff"] = max(s["max_rel_diff"], c["rel_diff"])
        if "abs_diff" in c:
            s["max_abs_diff"] = max(s["max_abs_diff"], c["abs_diff"])
    return {"schema": "fvspec.stability-gate/1", "comparison": doc["run_id"],
            "reference": str(ref), "tolerance_classes": TOL, "perturbed": perturb,
            "passed": not failed, "n_checks": len(g.checks), "n_failed": len(failed),
            "cases": by_case, "failed": failed, "flags": g.flags, "reported": g.reported,
            "checks": g.checks}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--project", default=".")
    ap.add_argument("--choices-sha256")
    ap.add_argument("--perturb", action="store_true")
    args = ap.parse_args(argv)
    from fvspec import Project
    from fvspec.stages import compare

    run = Project(args.project).run(args.run)
    report = check(compare.load_comparison(run), Path(args.reference),
                   choices_sha256=args.choices_sha256, perturb=args.perturb)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("comparison", "passed", "n_checks", "n_failed",
                                             "cases")}, indent=1, default=str))
    for c in report["failed"][:40]:
        print("FAILED", c["case"], c["name"], "expected", c["expected"], "measured",
              c["measured"], file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
