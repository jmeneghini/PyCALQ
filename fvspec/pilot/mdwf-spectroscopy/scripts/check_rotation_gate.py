"""Gate 2 (MDWF rotation) check for a published fvspec rotate run.

Usage (on a compute node, lqcd-ernest)::

    python scripts/check_rotation_gate.py RUN [--repeat RUN2] [--out gates/...json]

Opens the run through the fvspec API (no input recomputation), then compares it
with the archived sigmondsamplings retained20 rotation listed in
``historical/references.toml``:

* 71 bins / 72 sampling slots, operator order and time coverage;
* 16 metric modes and 14 rotated correlators (full sample and every replica);
* pivot transformation and every rotated sampling and bin after aligning one
  constant phase per state (``T_new = T_arch diag(p)``);
* independent ``T† C T`` with the archived transform on the archived jackknife;
* effective-energy failure masks exactly, finite values to a declared tolerance.

With ``--repeat`` the measured difference between two runs of the same pinned
inputs is recorded too (the repeat-run tolerance evidence of section 8).
Every tolerance and measured difference is written to the report.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

TOL = {
    "archive_transformation_rel": 1e-10,
    "archive_rotated_rel": 1e-10,
    "archive_contraction_rel": 5e-12,
    "effective_energy_abs": 1e-9,
    "repeat_rel": 0.0,
}


def rel_diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    scale = max(float(np.max(np.abs(b))), np.finfo(float).tiny)
    return float(np.max(np.abs(a - b))) / scale, float(np.max(np.abs(a - b)))


def main() -> int:
    from sigmondsamplings.correlators import effective_energy
    from slat.correlators import SinglePivot, parse_operator
    from slat.io import SigmondLoader
    from slat.toml_config import load_toml_file

    from fvspec import Project

    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--repeat")
    ap.add_argument("--project", default=".")
    ap.add_argument("--out")
    args = ap.parse_args()

    project = Project(args.project)
    run = project.run(args.run)
    refs = load_toml_file(project.paths.historical / "references.toml")
    rot_refs = refs["rotation"]
    report = {"run_id": run.run_id, "identities": run.identities(), "tolerances": TOL,
              "host": platform.node(), "job_id": os.environ.get("SLURM_JOB_ID"),
              "checked": datetime.now(UTC).isoformat(timespec="seconds"), "checks": {}}
    checks = report["checks"]

    def record(name, passed, **detail):
        checks[name] = {"passed": bool(passed), **detail}
        print(f"{'PASS' if passed else 'FAIL'} {name} {json.dumps(detail, default=str)[:300]}",
              flush=True)

    science = run.resolved()["science"]
    pivot = run.open_pivot()
    rotated = run.open_rotated("rotated-samplings")
    rotated_bins = run.open_rotated("rotated-bins")
    data, bins = rotated.values.data, rotated_bins.values.data

    # -- axes, order, coverage, ranks ----------------------------------------
    record("bins_axis", bins.shape[-1] == 71, bins=bins.shape[-1])
    record("sampling_slots", data.shape[-1] == 72 and rotated.sampling_info.num_resamplings == 71,
           slots=data.shape[-1], plan=repr(rotated.sampling_info))
    expected_ops = [f"isotriplet S=0 P=(0,0,0) T1up MDWF {i}" for i in [*range(12), *range(18, 26)]]
    record("operator_order", [str(op) for op in pivot.operators] == expected_ops,
           operators=[str(op) for op in pivot.operators])
    record("time_coverage", list(rotated.times) == list(range(48)) == science["times"],
           times=[int(t) for t in rotated.times])
    record("metric_modes", pivot.gevp.metric_rank == 16, metric_rank=int(pivot.gevp.metric_rank))
    record("rot_correlators", pivot.gevp.rank == 14 and len(rotated.operators) == 14
           and data.shape[1:3] == (14, 14) and bins.shape[1:3] == (14, 14),
           rank=int(pivot.gevp.rank), shape=list(data.shape))
    record("all_replicas_finite", bool(np.all(np.isfinite(data))) and bool(np.all(np.isfinite(bins))))
    validation = json.loads(run.paths.validation.read_text())
    record("run_validation_passed", validation["passed"], failed=validation["failed"],
           roundtrip=validation["checks"]["rotated_samplings_roundtrip"],
           contraction=validation["checks"]["rotation_vs_independent_contraction"],
           reference_jackknife=validation["checks"].get("jackknife_vs_reference_all_replicas"))

    # -- HDF5 round trip (re-read here, bit for bit, against a second read) ----
    entry = run.artifact("rotated-samplings")
    again = SigmondLoader(str(run.paths.root / entry["path"]), group=entry["group"]).correlators \
        .matrix([parse_operator(op) for op in entry["operators"]])
    record("hdf5_roundtrip_equal", np.array_equal(again.values.data, data))

    # -- archived pivot and rotation -----------------------------------------
    archived = SinglePivot.read(rot_refs["pivot_hdf5"]["path"], group="pivot")
    record("archive_pivot_basis", [str(op) for op in archived.operators] == expected_ops)
    record("archive_ranks", (archived.gevp.metric_rank, archived.gevp.rank) == (16, 14))
    record("archive_settings_equal",
           all(getattr(archived.settings, k) == getattr(pivot.settings, k)
               for k in ("norm_time", "metric_time", "diagonalize_time", "min_inv_condition",
                         "negative_eigenvalue_alarm", "numeric_type")),
           archived=str(archived.settings), new=str(pivot.settings))
    rel, _ = rel_diff(pivot.gevp.eigenvalues, archived.gevp.eigenvalues)
    record("archive_eigenvalues", rel <= TOL["archive_transformation_rel"], max_rel=rel)
    Tn, Ta = pivot.transformation, archived.transformation
    overlap = np.einsum("ia,ia->a", Ta.conj(), Tn)
    phase = overlap / np.abs(overlap)
    rel_raw, _ = rel_diff(Tn, Ta)
    rel, absd = rel_diff(Tn, Ta * phase[None, :])
    record("archive_transformation_phase_aligned", rel <= TOL["archive_transformation_rel"],
           max_rel=rel, max_abs=absd, max_rel_before_alignment=rel_raw,
           phase_deviation_from_1=float(np.max(np.abs(phase - 1))))

    archived_ops = [str(op) for op in archived.rotated_operators]
    record("archive_rotated_labels", archived_ops == [str(op) for op in rotated.operators],
           archived=archived_ops[:2])
    arch_jk = SigmondLoader(rot_refs["rotated_jackknife_hdf5"]["path"],
                            group=rot_refs["rotated_jackknife_hdf5"]["group"]).correlators \
        .matrix(archived.rotated_operators)
    arch_bins = SigmondLoader(rot_refs["rotated_bins_hdf5"]["path"],
                              group=rot_refs["rotated_bins_hdf5"]["group"]).correlators \
        .matrix(archived.rotated_operators)
    # C_new = diag(conj p) C_arch diag(p)
    gauge = phase.conj()[:, None] * phase[None, :]
    for label, new, old in (("samplings", data, arch_jk.values.data),
                            ("bins", bins, arch_bins.values.data)):
        aligned = old * gauge[None, :, :, None]
        rel, absd = rel_diff(new, aligned)
        diag_rel, _ = rel_diff(np.diagonal(new, axis1=1, axis2=2),
                               np.diagonal(old, axis1=1, axis2=2))
        record(f"archive_rotated_{label}_all_slots", rel <= TOL["archive_rotated_rel"],
               max_rel=rel, max_abs=absd, diagonal_max_rel_no_alignment=diag_rel,
               shape=list(new.shape))

    # -- independent contraction with the archived transform ------------------
    ref_input = [i for i in run.manifest["inputs"] if i["role"] == "sampling-reference"][0]
    reference = SigmondLoader(ref_input["locator"], group=ref_input["group"]).correlators \
        .matrix(archived.operators, science["times"], hermitian=True)
    direct = np.einsum("ia,tijs,jb->tabs", Ta.conj(), reference.values.data, Ta, optimize=True)
    rel, absd = rel_diff(arch_jk.values.data, direct)
    record("archive_independent_contraction", rel <= TOL["archive_contraction_rel"],
           max_rel=rel, max_abs=absd)
    rel, absd = rel_diff(data, np.einsum("ia,tijs,jb->tabs", Tn.conj(), reference.values.data,
                                         Tn, optimize=True))
    record("new_transform_on_archived_jackknife", rel <= TOL["archive_contraction_rel"],
           max_rel=rel, max_abs=absd)

    # -- effective energies: masks exact, values within tolerance -------------
    for kind in ("forward", "symmetric"):
        en = effective_energy(rotated.diagonal(component="real"), kind=kind, time_extent=48,
                              on_fail="nan").data
        ea = effective_energy(arch_jk.diagonal(component="real"), kind=kind, time_extent=48,
                              on_fail="nan").data
        mask_n, mask_a = ~np.isfinite(en), ~np.isfinite(ea)
        same_mask = bool(np.array_equal(mask_n, mask_a))
        both = ~mask_n & ~mask_a
        diff = float(np.max(np.abs(en[both] - ea[both]))) if both.any() else 0.0
        record(f"effective_energy_{kind}", same_mask and diff <= TOL["effective_energy_abs"],
               masks_equal=same_mask, failed_entries=int(mask_n.sum()),
               finite_entries=int(both.sum()), max_abs_diff=diff)

    # -- repeat run ----------------------------------------------------------
    if args.repeat:
        other = project.run(args.repeat)
        same_inputs = other.identities()["inputs"] == run.identities()["inputs"]
        same_spec = other.manifest["spec"]["hash"] == run.manifest["spec"]["hash"]
        o_rot = other.open_rotated("rotated-samplings").values.data
        o_piv = other.open_pivot()
        rel_t, _ = rel_diff(o_piv.transformation, Tn)
        rel_d, _ = rel_diff(o_rot, data)
        report["repeat"] = {"run_id": other.run_id, "same_inputs": same_inputs,
                            "same_spec_hash": same_spec,
                            "pivot_id_equal": o_piv.identifier == pivot.identifier,
                            "transformation_max_rel": rel_t, "rotated_max_rel": rel_d,
                            "artifact_digests_equal": {
                                k: other.identities()["artifacts"][k] == v
                                for k, v in run.identities()["artifacts"].items()}}
        record("repeat_run_identical", same_inputs and same_spec and rel_t <= TOL["repeat_rel"]
               and rel_d <= TOL["repeat_rel"] and o_piv.identifier == pivot.identifier,
               **{k: v for k, v in report["repeat"].items() if k != "artifact_digests_equal"})

    report["passed"] = all(c["passed"] for c in checks.values())
    text = json.dumps(report, indent=2, default=str) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        tmp.write_text(text)
        os.replace(tmp, out)
    print("GATE", "PASSED" if report["passed"] else "FAILED", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
