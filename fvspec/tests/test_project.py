"""Project discovery, strict specs, resolution and fail-before-compute behavior."""

import shutil

import pytest
from fixture import N_OPS, bins_matrix, make_project, operator_keys, sample_ids, write_bins

from fvspec import Project
from fvspec.errors import (
    AmbiguousSelection,
    InputIdentityError,
    ProjectNotFound,
    ResolutionError,
    SelectionError,
    SpecError,
)
from fvspec.resolve import resolve_rotate


def no_runs(project):
    runs = project.paths.runs
    return not runs.exists() or not any(runs.iterdir())


# -- discovery and strict specs -------------------------------------------------


def test_discovery_requires_schema_marker(project_root, tmp_path):
    nested = project_root / "sub" / "other"
    nested.mkdir(parents=True)
    # Another tool's project.toml (no [fvspec] marker) is skipped during discovery.
    (project_root / "sub" / "project.toml").write_text('[project]\nname = "kbfit-thing"\n')
    assert Project.discover(nested).root == project_root.resolve()
    with pytest.raises(ProjectNotFound):
        Project.discover(tmp_path)
    with pytest.raises(ProjectNotFound, match="fvspec"):
        Project(project_root / "sub")


def test_unknown_and_unimplemented_keys_fail(project):
    spec = project.paths.spec("rotate")
    text = spec.read_text()
    spec.write_text(text.replace("[transforms]", "") + "\n[transforms]\nfold = true\n")
    with pytest.raises(SpecError, match="transforms.fold"):
        project.load_spec("rotate")
    spec.write_text(text.replace('method = "jackknife"', 'method = "jackknife"\nmethd = 1'))
    with pytest.raises(SpecError, match="sampling.methd"):
        resolve_rotate(project, "rotate")
    report = project.check()
    assert not report.ok and any("methd" in e for e in report.errors)


def test_check_reports_inputs_by_metadata(project):
    report = project.check()
    assert report.ok, report.errors
    (obs,) = report.observations
    assert obs["verification"] == "metadata-only" and obs["group_present"]
    inp = project.paths.input("bins")
    inp.write_text(inp.read_text().replace('group = "averaged"', 'group = "nope"'))
    report = project.check()
    assert any("group 'nope'" in e for e in report.errors)


# -- resolution ----------------------------------------------------------------


def test_resolve_twice_is_identical(project):
    a, b = resolve_rotate(project, "rotate"), resolve_rotate(project, "rotate")
    assert a.science == b.science and a.spec_hash == b.spec_hash
    assert [i.digest for i in a.inputs] == [i.digest for i in b.inputs]
    assert a.science["basis"]["operators"] == operator_keys()
    assert a.science["times"] == list(range(10))
    assert a.science["sampling"]["num_resamplings"] == 12
    assert a.science["rotation"]["negative_eigenvalue_alarm"] == pytest.approx(-5e-4)
    (r1,), (r2,) = project.plan("rotate"), project.plan("rotate")
    assert r1.run_id != r2.run_id
    for key in ("spec_hash", "config_sha256", "inputs"):
        assert r1.identities()[key] == r2.identities()[key]
    assert r1.resolved()["science"] == r2.resolved()["science"]


def test_relocated_file_keeps_identity(project, tmp_path):
    first = resolve_rotate(project, "rotate").input("correlators")
    moved = tmp_path / "elsewhere.hdf5"
    shutil.copy(first.file, moved)
    inp = project.paths.input("bins")
    inp.write_text(inp.read_text().replace(str(first.file), str(moved)))
    second = resolve_rotate(project, "rotate").input("correlators")
    assert second.file == moved and second.digest == first.digest


def test_changed_content_fails_pinned_and_changes_identity(project, project_root):
    before = resolve_rotate(project, "rotate").input("correlators").digest
    write_bins(project_root / "data" / "bins.hdf5", matrix=bins_matrix(seed=5))
    with pytest.raises(InputIdentityError, match="content digest"):
        project.plan("rotate")
    assert no_runs(project)
    inp = project.paths.input("bins")
    inp.write_text("\n".join(line for line in inp.read_text().splitlines()
                             if not line.startswith("sha256")))
    assert resolve_rotate(project, "rotate").input("correlators").digest != before


def test_wrong_group(project, project_root):
    spec = project.paths.spec("rotate")
    spec.write_text(spec.read_text().replace('group = "averaged"', 'group = "samplings"'))
    with pytest.raises(InputIdentityError, match="group 'samplings'"):
        project.plan("rotate")
    spec.write_text(spec.read_text().replace('group = "samplings"', 'group = "averaged"'))
    write_bins(project_root / "data" / "other.hdf5", group="rotated")
    inp = project.paths.input("bins")
    inp.write_text(inp.read_text().replace("bins.hdf5", "other.hdf5")
                   .replace("\nsha256", "\n#sha256"))
    with pytest.raises(InputIdentityError, match=r"group 'averaged' not in .*'rotated'"):
        project.plan("rotate")
    assert no_runs(project)


def test_reordered_operators_change_the_spec(tmp_path):
    a = Project(make_project(tmp_path / "a"))
    b = Project(make_project(tmp_path / "b", basis_order=[2, 0, 3, 1]))
    ra, rb = resolve_rotate(a, "rotate"), resolve_rotate(b, "rotate")
    assert rb.science["basis"]["operators"] == [operator_keys()[i] for i in (2, 0, 3, 1)]
    assert ra.spec_hash != rb.spec_hash


def test_reordered_replica_ids(project, project_root):
    ids = sample_ids()
    ids[0], ids[1] = ids[1], ids[0]
    write_bins(project_root / "data" / "bins.hdf5", ids=ids)
    inp = project.paths.input("bins")
    inp.write_text("\n".join(line for line in inp.read_text().splitlines()
                             if not line.startswith("sha256")))
    with pytest.raises(InputIdentityError, match="ordered sample IDs differ"):
        project.plan("rotate")
    inp.write_text("\n".join(line for line in inp.read_text().splitlines()
                             if not line.startswith("sample_ids_sha256")))
    resolved = resolve_rotate(project, "rotate").input("correlators")
    assert resolved.identity["sample_ids"]["first"] == "r0:104"


def test_missing_cell_is_reported_before_compute(project, project_root):
    keys = operator_keys()
    write_bins(project_root / "data" / "bins.hdf5", drop=(3, 0, 2))
    inp = project.paths.input("bins")
    inp.write_text(inp.read_text().replace("\nsha256", "\n#sha256"))
    with pytest.raises(ResolutionError) as info:
        project.plan("rotate")
    assert f"time 3: ({keys[0]}, {keys[2]})" in str(info.value)
    assert f"time 3: ({keys[2]}, {keys[0]})" in str(info.value)  # Hermitian partner
    assert no_runs(project)
    spec = project.paths.spec("rotate")
    spec.write_text(spec.read_text().replace('rotated_name = "FIXROT"',
                                             'rotated_name = "FIXROT"\ntimes = [0, 1, 2, 4, 5]'))
    assert resolve_rotate(project, "rotate").science["times"] == [0, 1, 2, 4, 5]


def test_operator_absent_from_input(project):
    basis = project.paths.basis("all")
    basis.write_text(basis.read_text() + f'\n[[operators]]\nkey = "{operator_keys(N_OPS + 1)[-1]}"\n')
    with pytest.raises(ResolutionError, match="not in input"):
        project.plan("rotate")


def test_ambiguous_selectors(project):
    clone = project.paths.input("bins-copy")
    clone.write_text(project.paths.input("bins").read_text())  # also declares name = "bins"
    with pytest.raises(AmbiguousSelection, match="inputs/bins-copy.toml"):
        project.plan("rotate")
    assert no_runs(project)
    assert any("declared by both" in e for e in project.check().errors)
    clone.unlink()
    (r1,) = project.plan("rotate", label="first")
    (r2,) = project.plan("rotate")
    with pytest.raises(AmbiguousSelection, match="matches 2 runs"):
        project.run("rotate-")
    assert project.run("first").run_id == r1.run_id
    assert project.run(r2.run_id[:-2]).run_id == r2.run_id
    with pytest.raises(SelectionError):
        project.run("nope")
    from fvspec.errors import FvspecError

    with pytest.raises(FvspecError, match="already used"):
        project.plan("rotate", label="first")


def test_channel_mismatch(project):
    spec = project.paths.spec("rotate")
    spec.write_text(spec.read_text().replace('irrep = "T1up"', 'irrep = "A1gp"'))
    with pytest.raises(ResolutionError, match="channel"):
        project.plan("rotate")


def test_plan_freezes_records(project):
    (run,) = project.plan("rotate", label="x")
    p = run.paths
    for f in (p.request, p.resolved, p.inputs, p.environment, p.manifest):
        assert f.is_file()
    m = run.manifest
    assert m["kind"] == "fvspec.run-manifest" and m["run_id"] == run.run_id
    (entry,) = m["inputs"]
    assert entry["group"] == "averaged" and entry["sample_ids_count"] == 12
    assert entry["sha256"].startswith("sha256:")
    assert set(m["sources"]) == {"project.toml", "specs/rotate.toml", "configs/basis/all.toml",
                                 "inputs/bins.toml"}
    assert (p.source / "specs" / "rotate.toml").read_text() == project.paths.spec("rotate").read_text()
    assert m["code"]["fvspec"]["commit"] and m["code"]["slat"]["module_path"]
    assert not run.is_published and run.attempts() == []


# -- project init -----------------------------------------------------------------------


def _init(root, *extra):
    from fvspec.cli import main

    return main(["project", "init", str(root), "--name", "demo", *extra])


def test_project_init_creates_a_discoverable_project(tmp_path):
    root = tmp_path / "new"
    assert _init(root, "--description", "d") == 0
    assert Project.discover(root).root == root.resolve()
    assert sorted(p.name for p in root.iterdir() if p.is_file()) == ["project.toml"]


def test_project_init_refuses_an_existing_project(tmp_path):
    root = tmp_path / "new"
    assert _init(root) == 0
    before = (root / "project.toml").read_bytes()
    assert _init(root) == 2
    assert (root / "project.toml").read_bytes() == before


def test_project_init_never_overwrites_a_concurrent_creator(tmp_path, monkeypatch):
    """Another init creating project.toml after the existence check is not clobbered."""
    import slat.toml_config

    root = tmp_path / "new"
    real = slat.toml_config.dump_toml

    def racing_dump(doc):
        (root / "project.toml").write_text("# the other writer's project\n")
        return real(doc)

    monkeypatch.setattr(slat.toml_config, "dump_toml", racing_dump)
    assert _init(root) == 2
    assert (root / "project.toml").read_text() == "# the other writer's project\n"
    assert sorted(p.name for p in root.iterdir() if p.is_file()) == ["project.toml"]


def test_project_init_failed_write_leaves_no_partial_file(tmp_path, monkeypatch):
    import os

    root = tmp_path / "new"

    def failing_link(src, dst):
        raise OSError("no space left on device")

    monkeypatch.setattr(os, "link", failing_link)
    with pytest.raises(OSError, match="no space"):
        _init(root)
    assert not any(p.is_file() for p in root.iterdir())
