"""One choice policy for writing and resolving reviews, and an energy-only export
(redesign §15 step 2)."""

import pytest
from fixture import make_project
from slat.toml_config import dump_toml, load_toml_file
from test_run import cli
from test_scan import add_scan, rows, run_scan

from fvspec import Project
from fvspec.choices import ambiguities, make_choice, make_unset_choice, write_choices
from fvspec.errors import FvspecError, InputIdentityError, ResolutionError, SelectionError
from fvspec.stages import export, rotate


@pytest.fixture(scope="module")
def reviewed(tmp_path_factory):
    """A scan whose every fit is flagged (central boundary) over levels 0 and 1."""
    root = make_project(tmp_path_factory.mktemp("choices") / "proj")
    (run,) = Project(root).plan("specs/rotate.toml", through="rotate", label="rot")
    assert rotate.execute(run)["status"] == "published"
    spec = add_scan(root, "pol", windows="[[1, 8]]", levels="[0, 1]",
                    boundary_below="{ E = 10.0 }")
    _, index = run_scan(root, spec, "pol")
    return root, rows(index)


def _flagged(reviewed, level=0, model="forward1"):
    root, by_id = reviewed
    row = by_id[f"rot{level}-{model}-1-8"]
    assert row["status"] == "complete" and ambiguities(row) == ["central-boundary"]
    return root, row


def _hand_written(root, name, choices, *, policy=True):
    doc = {"schema_version": 1, "kind": "fvspec.choices", "name": name,
           "created": "2026-12-16T00:00:00Z",
           "choices": [c.model_dump(mode="json", exclude_none=True) for c in choices]}
    if policy:
        doc["policy"] = "fvspec.choice-policy/2"
    path = root / "choices" / f"{name}.toml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(dump_toml(doc))
    return path


def _changed(choice, change):
    """A validated copy: ``model_copy(update=...)`` skips validation, which would leave
    e.g. a raw dict in ``estimate`` and a Pydantic serializer warning on dump."""
    return type(choice).model_validate({**choice.model_dump(), **change})


def _good(root, row):
    return make_choice(Project(root), "pol", row["fit_id"], reviewer="t",
                       acknowledge=["central-boundary"], qualification="boundary reviewed")


def test_written_choices_carry_the_policy_and_resolve(reviewed):
    root, row = _flagged(reviewed)
    path = write_choices(Project(root), "good", [_good(root, row)])
    assert load_toml_file(path)["policy"] == "fvspec.choice-policy/2"
    loaded = Project(root).choices("good")
    resolved = loaded["resolved"][row["observable"]]
    assert resolved.row == row and resolved.review_required == []


@pytest.mark.parametrize("change, match", [
    ({"acknowledged": ["central-boundary", "competing-minima"]}, "acknowledge"),
    ({"acknowledged": []}, "ambiguous"),
    ({"qualification": "   "}, "qualification"),
    ({"scan_index_sha256": "sha256:" + "0" * 64}, "pinned"),
    ({"scan_run": "pol"}, "exact run ID"),
    ({"level": 1}, "level"),
    ({"estimate": {"parameter": "E", "value": 0.0, "error": 1.0}}, "estimate"),
])
def test_hand_written_choice_is_checked_like_a_new_one(reviewed, change, match):
    root, row = _flagged(reviewed)
    choice = _changed(_good(root, row), change)
    name = f"hand-{abs(hash(str(change))) % 10**8}"
    _hand_written(root, name, [choice])
    with pytest.raises(FvspecError, match=match):
        Project(root).choices(name)


@pytest.mark.parametrize("change, match", [
    ({"level": 0}, "level"),
    ({"pivot_id": "0" * 64}, "pivot_id"),
    ({"fit_id": "rot1-forward1-1-8"}, "unset"),
])
def test_unset_rows_are_validated_against_scan_and_rotation(reviewed, change, match):
    root, _ = reviewed
    unset = make_unset_choice(Project(root), "pol", 1, reviewer="t", rationale="left open")
    name = f"unset-{abs(hash(str(change))) % 10**8}"
    _hand_written(root, name, [_changed(unset, change)])
    with pytest.raises(FvspecError, match=match):
        Project(root).choices(name)


def test_legacy_file_still_resolves_and_reports_new_findings(reviewed):
    root, row = _flagged(reviewed)
    legacy = _changed(_good(root, row),
                      {"acknowledged": ["central-boundary", "competing-minima"]})
    _hand_written(root, "legacy", [legacy], policy=False)
    loaded = Project(root).choices("legacy")
    resolved = loaded["resolved"][row["observable"]]
    assert resolved.row == row
    assert resolved.review_required == [
        "acknowledged ['competing-minima'] not flagged by the row; flags are "
        "['central-boundary']"]
    with pytest.raises(ResolutionError, match="new review"):
        Project(root).plan("legacy", through="export", label="legacy-export")


def test_legacy_file_with_unacknowledged_original_flag_is_an_error(reviewed):
    root, row = _flagged(reviewed)
    _hand_written(root, "legacy-bad", [_changed(_good(root, row), {"acknowledged": []})],
                  policy=False)
    with pytest.raises(InputIdentityError):
        Project(root).choices("legacy-bad")


# -- export only energy -----------------------------------------------------------------


def _forward2(reviewed):
    root, by_id = reviewed
    row = by_id["rot0-forward2-1-8"]
    assert row["status"] == "complete", row.get("reason")
    return root, row


@pytest.mark.parametrize("parameter", ["A", "B", "gap"])
def test_non_energy_estimates_never_publish(reviewed, capsys, parameter):
    root, row = _forward2(reviewed)
    flags = ambiguities(row)
    choice = make_choice(Project(root), "pol", row["fit_id"], reviewer="t", parameter=parameter,
                         acknowledge=flags, qualification="reviewed" if flags else None)
    assert choice.estimate.value == row["parameters"][parameter]["value"]
    assert choice.estimate.error == row["parameters"][parameter]["error"]
    write_choices(Project(root), f"param-{parameter}", [choice])
    before = {r.run_id for r in Project(root).runs()}
    with pytest.raises(ResolutionError, match="only E"):
        Project(root).plan(f"param-{parameter}", through="export", label=f"x-{parameter}")
    code, _ = cli(root, "export", f"param-{parameter}", "--label", f"x-{parameter}",
                  capsys=capsys)
    assert code == 2
    assert {r.run_id for r in Project(root).runs()} == before
    assert not (root / "exports" / f"x-{parameter}").exists()


def test_nuisance_E1_is_not_a_choosable_estimate(reviewed):
    root, row = _forward2(reviewed)
    assert "E1" in row["derived"]
    with pytest.raises(SelectionError, match="E1"):
        make_choice(Project(root), "pol", row["fit_id"], reviewer="t", parameter="E1",
                    acknowledge=ambiguities(row), qualification="reviewed")


def test_export_replay_refuses_a_non_energy_entry():
    science = {"entries": [{"rot_idx": 0, "estimate": {"parameter": "E"}},
                           {"rot_idx": 3, "estimate": {"parameter": "gap"}}]}
    with pytest.raises(InputIdentityError, match="rot 3.*gap"):
        export._require_energy(science)
    export._require_energy({"entries": science["entries"][:1]})
