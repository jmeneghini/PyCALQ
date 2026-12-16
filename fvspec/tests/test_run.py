"""End to end: project check → plan → run → validate, and reopening in a second process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fixture import make_project, operator_keys

from fvspec import Project
from fvspec.cli import main
from fvspec.errors import RunStateError
from fvspec.stages import rotate

SRC = str(Path(__file__).resolve().parents[1] / "src")


def cli(root, *args, capsys=None):
    code = main(["--project", str(root), "--json", *args])
    out = capsys.readouterr().out if capsys else ""
    return code, (json.loads(out) if out.strip() else None)


def fvspec_process(root, *args):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([SRC, os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.run([sys.executable, "-m", "fvspec", "--project", str(root), "--json", *args],
                          capture_output=True, text=True, env=env, cwd=root, timeout=600)
    return proc


def test_cli_end_to_end_and_second_process(tmp_path, capsys):
    root = make_project(tmp_path / "proj", with_reference=True)
    code, report = cli(root, "project", "check", capsys=capsys)
    assert code == 0 and report["ok"]
    code, plan = cli(root, "plan", "specs/rotate.toml", "--through", "rotate", "--label", "pilot",
                     "--out", "plans/pilot.json", capsys=capsys)
    assert code == 0 and (root / "plans" / "pilot.json").is_file()
    (entry,) = plan["runs"]
    run_id = entry["run_id"]
    code, ran = cli(root, "run", "--plan", "plans/pilot.json", "--profile", "local", capsys=capsys)
    assert code == 0
    (outcome,) = ran["outcomes"]
    assert outcome["status"] == "published" and outcome["attempt_id"] == "attempt-001"

    project = Project(root)
    run = project.run("pilot")
    assert run.run_id == run_id and run.is_published
    validation = json.loads(run.paths.validation.read_text())
    assert validation["passed"], validation["failed"]
    checks = validation["checks"]
    for name in ("rotation_vs_independent_contraction", "full_sample_vs_bin_mean",
                 "replicas_vs_direct_delete_one", "jackknife_vs_reference_all_replicas",
                 "rotated_samplings_roundtrip", "rotated_samplings_bindings",
                 "rotated_bins_roundtrip", "rotated_bins_delete_one_vs_replicas",
                 "metric_identity", "diagonalization", "pivot_roundtrip_identifier"):
        assert checks[name]["passed"], name
    assert validation["counts"] == {"operators": 4, "times": 10, "bins": 12, "replicas": 12,
                                    "rotated_operators": validation["pivot"]["rank"]}
    execution = run.attempts()[0]["execution"]
    assert execution["profile"]["name"] == "local" and execution["status"] == "published"

    rotated = run.open_rotated()
    pivot = run.open_pivot()
    assert [str(op) for op in pivot.operators] == operator_keys()
    assert all(b.pivot_id == pivot.identifier for b in rotated.bindings.values())
    assert rotated.values.data.shape[-1] == 13

    code, valid = cli(root, "validate", "pilot", capsys=capsys)
    assert code == 0 and valid["passed"]
    identities = run.identities()

    # Second process: the inputs are moved away, so nothing can reread them.
    data = Path(run.manifest["inputs"][0]["locator"])
    data.rename(data.with_suffix(".moved"))
    proc = fvspec_process(root, "show", "pilot")
    assert proc.returncode == 0, proc.stderr
    shown = json.loads(proc.stdout)
    assert {k: shown[k] for k in identities} == identities
    proc = fvspec_process(root, "validate", run_id[:20])
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["identities"] == identities
    assert len(run.attempts()) == 1  # reopening ran nothing


def test_notebook_api_and_basis_order(tmp_path):
    project = Project(make_project(tmp_path / "p", basis_order=[3, 1, 0, 2]))
    (run,) = project.plan("rotate")
    outcome = rotate.execute(run)
    assert outcome["status"] == "published"
    pivot = run.open_pivot()
    assert [str(op) for op in pivot.operators] == [operator_keys()[i] for i in (3, 1, 0, 2)]
    with pytest.raises(RunStateError, match="already published"):
        rotate.execute(run)


def test_same_inputs_reproduce_the_pivot(tmp_path):
    a = Project(make_project(tmp_path / "a"))
    (ra,) = a.plan("rotate")
    (rb,) = a.plan("rotate")
    rotate.execute(ra)
    rotate.execute(rb)
    assert ra.artifact("pivot")["pivot_id"] == rb.artifact("pivot")["pivot_id"]
    np.testing.assert_array_equal(ra.open_rotated().values.data, rb.open_rotated().values.data)


def test_incomplete_plan_is_refused(project):
    (run,) = project.plan("rotate")
    run.paths.manifest.unlink()
    with pytest.raises(RunStateError, match="incomplete plan"):
        rotate.execute(project.run(run.run_id))


def test_input_changed_after_plan_fails_before_compute(project, project_root):
    from fixture import bins_matrix, write_bins

    from fvspec.errors import InputIdentityError

    (run,) = project.plan("rotate")
    write_bins(project_root / "data" / "bins.hdf5", matrix=bins_matrix(seed=9))
    with pytest.raises(InputIdentityError, match="input_digest:correlators"):
        rotate.execute(run)
    (attempt,) = run.attempts()
    assert attempt["outcome"]["status"] == "verification-failed" and not run.is_published
    assert not any(run.paths.attempt("attempt-001").artifacts.iterdir())
