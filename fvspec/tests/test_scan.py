"""Scan stage: fits of a published rotation, failure statuses, and reviewed choices."""

import json
import textwrap
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from fixture import make_project
from test_run import cli

from fvspec import Project
from fvspec.choices import make_choice
from fvspec.errors import ResolutionError, RunStateError, SelectionError
from fvspec.stages import rotate, scan

PRESET = """\
schema_version = 1
name = "{name}"
q_definition = "scipy.stats.chi2.sf(chi2, dof) of the best central trial"

[models.forward1]
form = "forward1"
formula = "A*exp(-E*(t-t0))"
params = ["A", "E"]
bounds = {{ A = [0.0, 5.0], E = [0.005, 3.0] }}
initial = {{ A = 1.0, E = 0.5 }}
seeds = [{{ A = 1.0, E = 0.3 }}, {{ A = 1.0, E = 0.7 }}]

[models.forward2]
form = "forward2"
formula = "A*exp(-E*(t-t0)) + B*exp(-(E+gap)*(t-t0))"
params = ["A", "E", "B", "gap"]
bounds = {{ A = [0.0, 5.0], E = [0.005, 3.0], B = [0.0, 5.0], gap = [0.01, 3.0] }}
initial = {{ A = 0.8, E = 0.5, B = 0.2, gap = 0.5 }}
seeds = [{{ A = 0.8, E = 0.4, B = 0.2, gap = 0.4 }}]

[normalization]
kind = "full-sample-at-window-start"

[covariance]
kind = "fixed-full-jackknife-per-window"
whitening = "full-rank-cholesky"

[minimizer]
algorithm = "scipy_ls_trf"
options = {{ stopping_maxfun = 800 }}

[screening]
min_Q = {min_q}
boundary_below = {{ E = 0.0101, gap = 0.0101, A = 1e-5, B = 1e-5 }}
boundary_above = {{ E = 2.99, gap = 2.99 }}
"""


def add_scan(root, name="scan", *, windows="[[1, 8], [5, 6]]", levels="[0]", min_q=0.001,
             models='["forward1", "forward2"]', td=4):
    (root / "configs" / "fit").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "fit" / f"{name}.toml").write_text(PRESET.format(name=name, min_q=min_q))
    text = (root / "specs" / "rotate.toml").read_text()
    text = text.replace('name = "fixture-rotate"', f'name = "fixture-{name}"')
    text = text.replace("td = 4", f"td = {td}")
    text += textwrap.dedent(f"""
        [fit]
        preset = "{name}"
        models = {models}

        [scan]
        levels = {levels}
        windows = {windows}
        """)
    (root / "specs" / f"{name}.toml").write_text(text)
    return f"specs/{name}.toml"


@pytest.fixture(scope="module")
def rotated(tmp_path_factory):
    root = make_project(tmp_path_factory.mktemp("scan") / "proj")
    (run,) = Project(root).plan("specs/rotate.toml", through="rotate", label="rot")
    assert rotate.execute(run)["status"] == "published"
    return root


def run_scan(root, spec, label):
    (run,) = Project(root).plan(spec, through="scan", label=label, rotation="rot")
    assert run.stage == "scan"
    outcome = scan.execute(run)
    assert outcome["status"] == "published", outcome
    run = Project(root).run(label)
    return run, scan.load_index(run)


def rows(index):
    return {r["fit_id"]: r for r in index["rows"]}


def test_scan_end_to_end_and_choice_reload(rotated, capsys):
    root = rotated
    spec = add_scan(root, "scan")
    code, _ = cli(root, "plan", spec, "--through", "scan", "--rotation", "rot",
                        "--label", "scan1", capsys=capsys)
    assert code == 0
    code, ran = cli(root, "run", "scan1", capsys=capsys)
    assert code == 0 and ran["outcomes"][0]["status"] == "published"
    code, report = cli(root, "validate", "scan1", capsys=capsys)
    assert code == 0 and report["passed"], report

    run = Project(root).run("scan1")
    validation = json.loads(run.paths.validation.read_text())
    assert validation["passed"], validation["failed"]
    index = scan.load_index(run)
    by_id = rows(index)
    rot = Project(root).run("rot")
    assert index["rotation"]["sha256"] == rot.artifact("rotated-samplings")["sha256"]
    assert index["rotation"]["pivot_id"] == rot.artifact("rotated-samplings")["pivot_id"]
    assert index["minimizer"]["library_defaults"]

    good = by_id["rot0-forward1-1-8"]
    assert good["status"] == "complete", good
    assert good["covariance"]["whitening_source"] == "cholesky"
    assert good["covariance"]["rank"] == 8
    assert good["resampled"]["replicas"] == 12 and good["resampled"]["failed_replicas"] == []
    assert abs(good["parameters"]["E"]["value"] - 0.3) < 0.05
    assert by_id["rot0-forward2-5-6"]["status"] == "insufficient-dof"
    assert "parameters" not in by_id["rot0-forward2-5-6"]

    with h5py.File(run.artifact_path("fit-parameters"), "r") as handle:
        group = handle["rot0-forward1-1-8"]
        record = json.loads(group.attrs[scan.RECORD_ATTR])
        e = group["Values"]["<MCObservable><Info>E 0 n re<|Info><|MCObservable>"][:]
    assert record["status"] == "complete" and record["central_success"] is True
    assert record["covariance_policy"]["whitening"] == "full-rank-cholesky"
    assert record["replica_success"] == [True] * 12 and record["error_available"]
    assert e.shape == (13,) and e[0] == good["parameters"]["E"]["value"]
    assert scan.jackknife_error(e) == good["parameters"]["E"]["error"]

    code, _ = cli(root, "choose", "scan1", "rot0-forward1-1-8", "--name", "review",
                       "--reviewer", "tester", "--rationale", "fixture", capsys=capsys)
    assert code == 0
    code, shown = cli(root, "choice", "show", "review", capsys=capsys)
    assert code == 0
    (resolved,) = shown["resolved"].values()
    assert resolved["row"] == good and resolved["fit_record"] == record
    assert resolved["choice"]["fit_parameters_sha256"] == run.artifact("fit-parameters")["sha256"]
    # A second process reloads to the same record.
    loaded = Project(root).choices("review")
    (again,) = loaded["resolved"].values()
    assert again.row == good and again.fit_record == record

    # Only eligible fits can be chosen; an existing review is never overwritten.
    code, _ = cli(root, "choose", "scan1", "rot0-forward2-5-6", "--name", "bad",
                  "--reviewer", "tester", capsys=capsys)
    assert code == 2 and not (root / "choices" / "bad.toml").exists()
    code, _ = cli(root, "choose", "scan1", "rot0-forward1-1-8", "--name", "review",
                  "--reviewer", "tester", capsys=capsys)
    assert code == 2

    # Tampering with the pinned estimate is detected on reload.
    path = root / "choices" / "review.toml"
    path.write_text(path.read_text().replace(repr(good["parameters"]["E"]["value"]), "0.123"))
    with pytest.raises(Exception, match="no longer matches"):
        Project(root).choices("review")


def test_scan_resolution_refusals(rotated):
    root = rotated
    project = Project(root)
    spec = add_scan(root, "refuse")
    project.plan("specs/rotate.toml", through="rotate", label="unpublished")
    with pytest.raises(RunStateError, match="no published results"):
        project.plan(spec, through="scan", rotation="unpublished")
    with pytest.raises(Exception, match="needs --rotation"):
        project.plan(spec, through="scan")
    other = add_scan(root, "other-td", td=5)
    with pytest.raises(ResolutionError, match="different settings"):
        project.plan(other, through="scan", rotation="rot")
    bad_level = add_scan(root, "bad-level", levels="[7]")
    with pytest.raises(ResolutionError, match="level 7"):
        project.plan(bad_level, through="scan", rotation="rot")
    bad_window = add_scan(root, "bad-window", windows="[[5, 12]]")
    with pytest.raises(ResolutionError, match="not in the rotated artifact"):
        project.plan(bad_window, through="scan", rotation="rot")


def test_low_q_window_is_central_only(rotated):
    spec = add_scan(rotated, "strictq", windows="[[1, 8]]", models='["forward1"]', min_q=1.0)
    run, index = run_scan(rotated, spec, "strictq")
    (row,) = index["rows"]
    assert row["status"] == "central-only" and "Q=" in row["reason"]
    assert "parameters" not in row and "resampled" not in row
    assert row["central"]["Q"] < 1.0
    assert {a["kind"] for a in run.results["artifacts"]} == {"scan-index"}
    with pytest.raises(SelectionError, match="central-only"):
        make_choice(Project(rotated), "strictq", row["fit_id"], reviewer="t")


def test_non_cholesky_whitening_is_rejected_before_minimizing(rotated, monkeypatch):
    spec = add_scan(rotated, "nocholesky", windows="[[1, 8]]", models='["forward1"]')
    monkeypatch.setattr(scan, "_whitening",
                        lambda fit: SimpleNamespace(source="eigendecomposition", rank=7))
    _, index = run_scan(rotated, spec, "nocholesky")
    (row,) = index["rows"]
    assert row["status"] == "rejected-covariance"
    assert "central_trials" not in row and "parameters" not in row


def test_replica_failure_withholds_error(rotated, monkeypatch):
    spec = add_scan(rotated, "replicafail", windows="[[1, 8]]", models='["forward1"]')
    original = scan._fit_replicas

    def failing(fit, central, n):
        batch = original(fit, central, n)
        batch.success[2] = False
        batch.messages = tuple("injected failure" if i == 2 else m
                               for i, m in enumerate(batch.messages))
        return batch

    monkeypatch.setattr(scan, "_fit_replicas", failing)
    run, index = run_scan(rotated, spec, "replicafail")
    (row,) = index["rows"]
    assert row["status"] == "replica-failures"
    assert row["resampled"]["failed_replicas"] == [3]
    assert row["resampled"]["replica_messages"] == {"3": "injected failure"}
    assert all("error" not in p for p in row["parameters"].values())
    with h5py.File(run.artifact_path("fit-records"), "r") as handle:
        success = handle[row["fit_id"]]["Success"][:]
    assert not success[2] and success.sum() == 11
    with h5py.File(run.artifact_path("fit-parameters"), "r") as handle:
        record = json.loads(handle[row["fit_id"]].attrs[scan.RECORD_ATTR])
    assert record["failed_replicas"] == [3] and record["error_available"] is False
    assert scan.validate_published(run)["passed"]
    with pytest.raises(SelectionError, match="replica-failures"):
        make_choice(Project(rotated), "replicafail", row["fit_id"], reviewer="t")
    assert np.isfinite(row["parameters"]["E"]["value"])
