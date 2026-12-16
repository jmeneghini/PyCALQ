"""Scan stage: fits of a published rotation, failure statuses, and reviewed choices."""

import json
import os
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
from fvspec import identity
from fvspec.identity import REVISION_ATTR, file_digest, stabilize_revision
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
seeds = {seeds1}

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
{screening_extra}

[diagnostics]
boundary_below = {boundary_below}
boundary_above = {{ E = 2.99, gap = 2.99 }}
competing_models = ["forward2"]
replica_boundary_below = {{ forward1 = {{ E = 0.0051 }}, forward2 = {{ E = 0.0051, gap = 0.0101, A = 1e-5, B = 1e-5 }} }}
"""


def add_scan(root, name="scan", *, windows="[[1, 8], [5, 6]]", levels="[0]", min_q=0.001,
             models='["forward1", "forward2"]', td=4, screening_extra="", extra="",
             seeds1="[{ A = 1.0, E = 0.3 }, { A = 1.0, E = 0.7 }]",
             boundary_below="{ E = 0.0101, gap = 0.0101, A = 1e-5, B = 1e-5 }"):
    (root / "configs" / "fit").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "fit" / f"{name}.toml").write_text(PRESET.format(
        name=name, min_q=min_q, screening_extra=screening_extra, seeds1=seeds1,
        boundary_below=boundary_below))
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
        """) + textwrap.dedent(extra)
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
    with pytest.raises(Exception, match="estimate of E differs"):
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


def test_screening_applies_only_to_named_models(rotated):
    spec = add_scan(rotated, "applyto", windows="[[1, 8]]", min_q=1.0,
                    screening_extra='apply_to = ["forward2"]')
    _, index = run_scan(rotated, spec, "applyto")
    by_id = rows(index)
    assert by_id["rot0-forward1-1-8"]["status"] == "complete"
    assert by_id["rot0-forward2-1-8"]["status"] == "central-only"
    assert by_id["rot0-forward1-1-8"]["diagnostics"]["energy_constrained"] is True


def test_blocks_add_deduplicated_windows(rotated):
    extra = """
        [[scan.blocks]]
        purpose = "endpoint"
        levels = [0, 1]
        tmin = [2]
        tmax = [8, 9]
        models = ["forward1"]
        """
    spec = add_scan(rotated, "blocks", windows="[[2, 8]]", models='["forward1"]', extra=extra)
    _, index = run_scan(rotated, spec, "blocks")
    got = [(r["level"], r["tmin"], r["tmax"], r["purpose"]) for r in index["rows"]]
    assert got == [(0, 2, 8, "main"), (0, 2, 9, "endpoint"), (1, 2, 8, "endpoint"),
                   (1, 2, 9, "endpoint")]


def test_reuse_copies_source_fit_bitwise(rotated):
    source_spec = add_scan(rotated, "reuse-src", windows="[[1, 8]]", models='["forward1"]',
                           seeds1="[{ A = 1.0, E = 0.3 }]")
    source, _ = run_scan(rotated, source_spec, "reuse-src")
    extra = """
        [scan.reuse]
        runs = ["reuse-src"]
        delta_chi2 = 0.01
        delta_E = 0.005
        """
    spec = add_scan(rotated, "reuse-new", windows="[[1, 8], [2, 8]]", models='["forward1"]',
                    seeds1="[{ A = 1.0, E = 0.3 }, { A = 1.0, E = 0.7 }]", extra=extra)
    run, index = run_scan(rotated, spec, "reuse-new")
    reused, fresh = index["rows"]
    assert reused["reused_from"]["run_id"] == source.run_id
    assert reused["reused_from"]["fit_parameters_sha256"] == source.artifact("fit-parameters")[
        "sha256"]
    assert reused["reuse_check"]["delta_chi2"] < 0.01 and "reused_from" not in fresh
    assert len(reused["reuse_check"]["central"]["seed_chi2"]) == 2
    with (h5py.File(source.artifact_path("fit-parameters"), "r") as a,
          h5py.File(run.artifact_path("fit-parameters"), "r") as b):
        for name in ("A", "E"):
            key = scan.values_key(name)
            assert np.array_equal(a["rot0-forward1-1-8"]["Values"][key][:],
                                  b["rot0-forward1-1-8"]["Values"][key][:])
        assert json.loads(b["rot0-forward1-1-8"].attrs[scan.REUSE_ATTR]) == reused["reused_from"]
    assert scan.validate_published(run)["passed"]
    manifest_roles = [i["role"] for i in run.manifest["inputs"]]
    assert manifest_roles == ["rotation", "reuse"]


def test_ambiguous_fit_needs_acknowledgement_and_export(rotated, capsys):
    root = rotated
    spec = add_scan(root, "ambig", windows="[[1, 8]]", models='["forward1"]', levels="[0, 1]",
                    boundary_below="{ E = 10.0 }")
    run, index = run_scan(root, spec, "ambig")
    row = rows(index)["rot0-forward1-1-8"]
    assert row["status"] == "complete" and row["central"]["boundary"] is True
    with pytest.raises(SelectionError, match="ambiguous"):
        make_choice(Project(root), "ambig", row["fit_id"], reviewer="t")
    with pytest.raises(SelectionError, match="qualification"):
        make_choice(Project(root), "ambig", row["fit_id"], reviewer="t",
                    acknowledge=["central-boundary"])
    from fvspec.choices import make_unset_choice, write_choices

    project = Project(root)
    choice = make_choice(project, "ambig", row["fit_id"], reviewer="t",
                         acknowledge=["central-boundary"], qualification="test bound flag")
    unset = make_unset_choice(project, "ambig", 1, reviewer="t", rationale="left unselected")
    write_choices(project, "ambig-review", [choice, unset])
    loaded = Project(root).choices("ambig-review")
    assert loaded["resolved"][row["observable"]].row == row
    assert loaded["resolved"][unset.observable] is None

    code, out = cli(root, "export", "ambig-review", "--label", "spec1", capsys=capsys)
    assert code == 0 and out["validate_passed"], out
    dest = root / "exports" / "spec1"
    assert {p.name for p in dest.iterdir()} == {"spectrum.hdf5", "spectrum.json",
                                                "scan_review.html", "EXPORT"}
    from slat.io import SigmondLoader

    (sampling,) = list(SigmondLoader(str(dest / "spectrum.hdf5"), group="spectrum").observables)
    assert sampling.observable_info.rot_idx == 0
    with h5py.File(run.artifact_path("fit-parameters"), "r") as handle:
        source = handle[row["fit_id"]]["Values"][scan.values_key("E")][:]
    assert np.array_equal(np.asarray(sampling.data), source)
    meta = json.loads((dest / "spectrum.json").read_text())
    assert meta["display_order"] == [0] and meta["unselected"][0]["rot_idx"] == 1
    assert meta["levels"][0]["acknowledged"] == ["central-boundary"]
    assert "rot0-forward1-1-8" in (dest / "scan_review.html").read_text()
    code, report = cli(root, "validate", "spec1", capsys=capsys)
    assert code == 0 and report["passed"]
    code, _ = cli(root, "export", "ambig-review", "--label", "spec1", capsys=capsys)
    assert code == 2


def _revision_file(path, values):
    """A file written like SigmondWriter appends: a new random uuid4 revision per write."""
    import uuid

    stamps = []
    for group in ("fit-a", "fit-b"):
        with h5py.File(path, "a") as handle:
            stamps.append(str(uuid.uuid4()))
            handle.attrs[REVISION_ATTR] = stamps[-1]
            handle.create_dataset(f"{group}/Values/E", data=np.asarray(values, dtype=float))
            handle[group].attrs["ParamOrder"] = np.array(["E"], dtype=h5py.string_dtype())
    return path, stamps


def test_stabilize_revision_is_content_derived(tmp_path):
    a, stamps = _revision_file(tmp_path / "a.hdf5", [0.3, 0.31, 0.29])
    b, _ = _revision_file(tmp_path / "b.hdf5", [0.3, 0.31, 0.29])
    c, _ = _revision_file(tmp_path / "c.hdf5", [0.3, 0.31, 0.2900000000000001])
    assert stamps[0].encode() in a.read_bytes()  # the overwritten ID is still on disk
    assert file_digest(a) != file_digest(b)  # the random revision is the only difference
    ids = [stabilize_revision(p) for p in (a, b, c)]
    assert ids[0] == ids[1] != ids[2]
    assert file_digest(a) == file_digest(b) != file_digest(c)
    with h5py.File(a, "r") as handle:
        assert handle.attrs[REVISION_ATTR] == ids[0]
        assert len(ids[0]) == 36 and ids[0].count("-") == 4
        assert [str(x) for x in handle["fit-b"].attrs["ParamOrder"]] == ["E"]
        assert np.array_equal(handle["fit-a"]["Values"]["E"][:], [0.3, 0.31, 0.29])
    assert not any(stamp.encode() in a.read_bytes() for stamp in stamps)
    assert stabilize_revision(a) == ids[0] and file_digest(a) == file_digest(b)  # idempotent
    with h5py.File(tmp_path / "plain.hdf5", "w") as handle:
        handle["x"] = 1
    assert stabilize_revision(tmp_path / "plain.hdf5") is None


def test_stabilize_revision_uses_a_private_temp_in_the_same_directory(tmp_path, monkeypatch):
    path, _ = _revision_file(tmp_path / "a.hdf5", [0.3, 0.31])
    path.chmod(0o644)
    other = tmp_path / "a.hdf5.repack"  # e.g. another writer's fixed-name temp
    other.write_bytes(b"not ours")
    replaced = []
    real_replace = identity.os.replace
    monkeypatch.setattr(identity.os, "replace",
                        lambda src, dst: (replaced.append((src, dst)), real_replace(src, dst)))
    assert stabilize_revision(path) is not None
    ((src, dst),) = replaced
    assert os.path.dirname(src) == str(tmp_path) and dst == path and str(src) != str(other)
    assert other.read_bytes() == b"not ours"
    assert path.stat().st_mode & 0o777 == 0o644  # not mkstemp's 0600
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.hdf5", "a.hdf5.repack"]


def test_stabilize_revision_removes_its_temp_on_failure(tmp_path, monkeypatch):
    path, _ = _revision_file(tmp_path / "a.hdf5", [0.3, 0.31])
    before = path.read_bytes()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(identity, "file_digest", boom)
    with pytest.raises(OSError, match="disk full"):
        stabilize_revision(path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["a.hdf5"]


def test_identical_scans_publish_identical_artifacts(rotated):
    spec = add_scan(rotated, "repeat", windows="[[1, 8], [2, 8]]", models='["forward1"]',
                    seeds1="[{ A = 1.0, E = 0.3 }]")
    first, _ = run_scan(rotated, spec, "repeat1")
    second, _ = run_scan(rotated, spec, "repeat2")
    assert first.run_id != second.run_id
    for kind in ("fit-parameters", "fit-records"):
        assert first.artifact(kind)["sha256"] == second.artifact(kind)["sha256"], kind
    with (h5py.File(first.artifact_path("fit-parameters"), "r") as a,
          h5py.File(second.artifact_path("fit-parameters"), "r") as b):
        assert a.attrs[REVISION_ATTR] == b.attrs[REVISION_ATTR]
        assert sorted(a) == sorted(b) == ["Info", "rot0-forward1-1-8", "rot0-forward1-2-8"]
    # One changed window: the shared 1-8 group is unchanged, so the digest differs
    # only through the 3-8 group's stored values (and its name).
    changed = add_scan(rotated, "repeat-changed", windows="[[1, 8], [3, 8]]",
                       models='["forward1"]', seeds1="[{ A = 1.0, E = 0.3 }]")
    third, _ = run_scan(rotated, changed, "repeat3")
    assert third.artifact("fit-parameters")["sha256"] != first.artifact("fit-parameters")["sha256"]


def test_repeated_rotate_publishes_identical_artifacts(rotated):
    (run,) = Project(rotated).plan("specs/rotate.toml", through="rotate", label="rot-repeat")
    assert rotate.execute(run)["status"] == "published"
    first, second = Project(rotated).run("rot"), Project(rotated).run("rot-repeat")
    for kind in ("pivot", "rotated-samplings", "rotated-bins"):
        assert first.artifact(kind)["sha256"] == second.artifact(kind)["sha256"], kind


# -- replay protection for scans (redesign §15 step 2) ---------------------------------


def _spy_compute(monkeypatch):
    calls = []

    def spy(run, attempt):
        calls.append(attempt.id)
        raise AssertionError("compute reached")

    monkeypatch.setattr(scan, "_compute", spy)
    return calls


def test_scan_dependency_changed_after_plan_never_computes(tmp_path, monkeypatch):
    from fvspec.errors import InputIdentityError

    root = make_project(tmp_path / "proj")
    (rot,) = Project(root).plan("specs/rotate.toml", through="rotate", label="rot")
    rotate.execute(rot)
    spec = add_scan(root, "dep", windows="[[1, 8]]", models='["forward1"]')
    (run,) = Project(root).plan(spec, through="scan", label="dep", rotation="rot")
    calls = _spy_compute(monkeypatch)
    path = Project(root).run("rot").artifact_path("rotated-samplings")
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(InputIdentityError):
        scan.execute(run)
    assert calls == [] and not run.is_published
    assert run.attempts()[0]["outcome"]["status"] == "verification-failed"


def _reuse_extra(*runs, accept=""):
    names = ", ".join(f'"{r}"' for r in runs)
    return f"""
        [scan.reuse]
        runs = [{names}]
        delta_chi2 = 0.01
        delta_E = 0.005
        {accept}
        """


def test_reuse_pins_source_settings_and_refuses_changed_sources(rotated, monkeypatch):
    from fvspec.errors import InputIdentityError
    from fvspec.identity import digest_value

    source_spec = add_scan(rotated, "pin-src", windows="[[1, 8]]", models='["forward1"]',
                           seeds1="[{ A = 1.0, E = 0.3 }]")
    source, _ = run_scan(rotated, source_spec, "pin-src")
    spec = add_scan(rotated, "pin-new", windows="[[1, 8]]", models='["forward1"]',
                    seeds1="[{ A = 1.0, E = 0.3 }]", extra=_reuse_extra("pin-src"))
    (run,) = Project(rotated).plan(spec, through="scan", label="pin-new", rotation="rot")
    entry = next(i for i in run.manifest["inputs"] if i["role"] == "reuse")
    science = source.resolved()["science"]
    assert entry["config_sha256"] == source.manifest["config"]["sha256"]
    assert entry["preset_sha256"] == digest_value(science["preset"])
    assert entry["fit_settings"] == {"forward1": scan.reuse_fingerprint(science["preset"],
                                                                         "forward1")}
    assert entry["implementation"]["slat"]["commit"] == source.manifest["code"]["slat"]["commit"]
    frozen = run.resolved()["science"]["reuse"]["runs"][0]
    assert frozen["preset_sha256"] == entry["preset_sha256"]

    calls = _spy_compute(monkeypatch)
    path = source.paths.resolved
    path.write_text(path.read_text() + "\n")  # the source's frozen preset is no longer pinned
    with pytest.raises(InputIdentityError, match="reuse"):
        scan.execute(run)
    assert calls == [] and not run.is_published


def test_reuse_rejects_a_different_implementation_unless_excepted(rotated, monkeypatch):
    from fvspec import identity, resolve_scan
    from fvspec.errors import ResolutionError

    source_spec = add_scan(rotated, "impl-src", windows="[[1, 8]]", models='["forward1"]',
                           seeds1="[{ A = 1.0, E = 0.3 }]")
    run_scan(rotated, source_spec, "impl-src")
    real = identity.code_identity

    def other_slat():
        code = real()
        code["slat"]["git"] = {**(code["slat"]["git"] or {}), "commit": "f" * 40}
        return code

    monkeypatch.setattr(resolve_scan, "code_identity", other_slat)
    spec = add_scan(rotated, "impl-new", windows="[[1, 8]]", models='["forward1"]',
                    seeds1="[{ A = 1.0, E = 0.3 }]", extra=_reuse_extra("impl-src"))
    with pytest.raises(ResolutionError, match="implementation"):
        Project(rotated).plan(spec, through="scan", label="impl-new", rotation="rot")
    accept = 'accept_implementation = { "impl-src" = "historical source; test exception" }'
    spec = add_scan(rotated, "impl-ok", windows="[[1, 8]]", models='["forward1"]',
                    seeds1="[{ A = 1.0, E = 0.3 }]", extra=_reuse_extra("impl-src", accept=accept))
    (run,) = Project(rotated).plan(spec, through="scan", label="impl-ok", rotation="rot")
    (frozen,) = run.resolved()["science"]["reuse"]["runs"]
    assert frozen["implementation_exception"] == "historical source; test exception"
    assert frozen["implementation_differences"] == ["slat.commit"]


def test_reuse_rule_bounds_are_strict():
    preset = {"models": {"m": {"params": ["A", "E"], "seeds": []}}, "normalization": {},
              "covariance": {}, "minimizer": {}}
    row = {"observable": "x", "tmin": 1, "tmax": 8, "model": "m",
           "central": {"chi2": 1.0, "params": {"E": 0.5}}}
    key = ("x", 1, 8, "m", scan.reuse_fingerprint(preset, "m"))
    sources = object.__new__(scan.ReuseSources)
    rule = {"delta_chi2": 0.5, "delta_E": 0.25}
    for chi2, energy, reused in ((1.25, 0.625, True), (1.5, 0.5, False), (1.0, 0.75, False)):
        source = {"central": {"chi2": chi2, "params": {"E": energy}}}
        sources.rows = {key: [({"run_id": "s"}, source)]}
        assert (sources.find(row, preset, rule) is not None) is reused, (chi2, energy)


def test_reuse_keeps_both_searches_and_the_union_of_flags(rotated, monkeypatch):
    from fvspec.choices import ambiguities

    def preset_with_forward1_competition(name):
        path = rotated / "configs" / "fit" / f"{name}.toml"
        path.write_text(path.read_text().replace('competing_models = ["forward2"]',
                                                 'competing_models = ["forward1", "forward2"]'))

    seeds3 = "[{ A = 1.0, E = 0.3 }, { A = 1.0, E = 0.31 }, { A = 1.0, E = 0.29 }]"
    source_spec = add_scan(rotated, "both-src", windows="[[1, 8]]", models='["forward1"]',
                           seeds1=seeds3)
    preset_with_forward1_competition("both-src")
    source, source_index = run_scan(rotated, source_spec, "both-src")
    source_row = rows(source_index)["rot0-forward1-1-8"]
    assert source_row["central"]["competing_minima"] is False

    real = scan._central_trial

    def discovering(fit, x0):
        if x0["E"] != 0.77:
            return real(fit, x0)
        base = real(fit, {"A": 1.0, "E": 0.3})
        return {**base, "chi2": base["chi2"] + 0.5,
                "params": {**base["params"], "E": base["params"]["E"] + 0.2}}

    monkeypatch.setattr(scan, "_central_trial", discovering)
    seeds5 = seeds3[:-1] + ", { A = 1.0, E = 0.5 }, { A = 1.0, E = 0.77 }]"
    spec = add_scan(rotated, "both-new", windows="[[1, 8]]", models='["forward1"]',
                    seeds1=seeds5, extra=_reuse_extra("both-src"))
    preset_with_forward1_competition("both-new")
    run, index = run_scan(rotated, spec, "both-new")
    row = rows(index)["rot0-forward1-1-8"]
    assert row["reused_from"]["run_id"] == source.run_id
    # The reused fit keeps the source's search; this run's search is kept beside it.
    assert row["central_trials"] == source_row["central_trials"]
    assert row["central"] == source_row["central"]
    search = row["reuse_check"]
    assert len(search["central_trials"]) == 5
    assert search["central"]["competing_minima"] is True
    assert search["rule"] == {"delta_chi2": 0.01, "delta_E": 0.005, "comparison": "strict"}
    assert search["decision"] == "reused"
    assert row["ambiguity"] == {"flags": ["competing-minima"], "reused_fit": [],
                                "current_search": ["competing-minima"]}
    assert ambiguities(row) == ["competing-minima"]
    assert row["diagnostics"]["leading_candidate"] is False
    with (h5py.File(source.artifact_path("fit-parameters"), "r") as a,
          h5py.File(run.artifact_path("fit-parameters"), "r") as b):
        for name in ("A", "E"):
            key = scan.values_key(name)
            assert np.array_equal(a[row["fit_id"]]["Values"][key][:],
                                  b[row["fit_id"]]["Values"][key][:])
    with pytest.raises(SelectionError, match="ambiguous"):
        make_choice(Project(rotated), "both-new", row["fit_id"], reviewer="t")
    choice = make_choice(Project(rotated), "both-new", row["fit_id"], reviewer="t",
                         acknowledge=["competing-minima"], qualification="five-seed competitor")
    assert choice.acknowledged == ["competing-minima"]


def test_direct_and_file_backed_failure_metadata_agree(rotated, monkeypatch):
    """§15 step 1: a reload from fvspec's published files has the same counts and the
    same failure map as the in-memory result that wrote them."""
    from slat.fitting import FitResult

    spec = add_scan(rotated, "failmeta", windows="[[1, 8]]", models='["forward1"]')
    original = scan._fit_replicas

    def failing(fit, central, n):
        batch = original(fit, central, n)
        batch.success[4] = False
        batch.messages = tuple("injected failure" if i == 4 else m
                               for i, m in enumerate(batch.messages))
        return batch

    direct = []
    write_records = FitResult.write_records

    def capture(self, filename, group="records", overwrite=False):
        direct.append(self)
        return write_records(self, filename, group=group, overwrite=overwrite)

    monkeypatch.setattr(scan, "_fit_replicas", failing)
    monkeypatch.setattr(FitResult, "write_records", capture)
    run, index = run_scan(rotated, spec, "failmeta")
    (row,) = index["rows"]
    (result,) = direct
    fid = row["fit_id"]
    loaded = FitResult.from_hdf5(params_file=run.artifact_path("fit-parameters"),
                                 params_group=fid,
                                 records_file=run.artifact_path("fit-records"),
                                 records_group=fid)
    assert (result.n_fits, result.n_failed) == (12, 1)
    assert (loaded.n_fits, loaded.n_failed) == (result.n_fits, result.n_failed)
    assert sorted(loaded.failures) == sorted(result.failures) == [5]
    assert row["resampled"]["failed_replicas"] == [5]
    assert [r["success"] for r in loaded.records] == [r["success"] for r in
                                                      sorted(result.records,
                                                             key=lambda r: r["resamp_idx"])]
