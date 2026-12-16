"""Replay protection: a frozen run is verified, and its implementation compared,
before any numerical work; a mismatch publishes nothing (redesign §15 step 2)."""

import json
from pathlib import Path

import pytest

from fvspec.errors import InputIdentityError
from fvspec.stages import rotate


def _no_compute(monkeypatch, module):
    calls = []

    def spy(run, attempt):
        calls.append(attempt.id)
        raise AssertionError("compute reached")

    monkeypatch.setattr(module, "_compute", spy)
    return calls


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text, (old, path)
    path.write_text(text.replace(old, new, 1))


def _config(run):
    _edit(run.paths.resolved, "[science]", "[science]\n# edited after planning")


def _group(run):
    _edit(run.paths.manifest, 'group = "averaged"', 'group = "averaged-other"')


def _sample_order(run):
    sha = run.manifest["inputs"][0]["sample_ids_sha256"]
    _edit(run.paths.manifest, sha, "sha256:" + "0" * 64)


def _inputs_record(run):
    doc = json.loads(run.paths.inputs.read_text())
    doc["inputs"][0]["identity"]["group"] = "averaged-other"
    run.paths.inputs.write_text(json.dumps(doc, indent=2) + "\n")


def _input_bytes(run):
    path = Path(run.manifest["inputs"][0]["locator"])
    path.write_bytes(path.read_bytes() + b"\0")


def _spec_identity(run):
    _edit(run.paths.manifest, f'hash = "{run.manifest["spec"]["hash"]}"',
          'hash = "sha256:' + "1" * 64 + '"')


@pytest.mark.parametrize("tamper", [_config, _group, _sample_order, _inputs_record, _input_bytes,
                                    _spec_identity])
def test_frozen_run_changed_after_plan_never_computes(project, monkeypatch, tamper):
    (run,) = project.plan("rotate")
    calls = _no_compute(monkeypatch, rotate)
    tamper(run)
    run = project.run(run.run_id)
    with pytest.raises(InputIdentityError):
        rotate.execute(run)
    assert calls == [] and not run.is_published
    assert not run.paths.publication_claim.exists()
    (attempt,) = run.attempts()
    assert attempt["outcome"]["status"] == "verification-failed", attempt["outcome"]
    assert attempt["execution"]["verification"]["passed"] is False


def test_new_manifest_pins_inputs_record_and_verification_is_recorded(project):
    (run,) = project.plan("rotate")
    from fvspec.identity import file_digest

    assert run.manifest["inputs_record"]["sha256"] == file_digest(run.paths.inputs)
    rotate.execute(run)
    execution = run.attempts()[0]["execution"]
    checks = execution["verification"]["checks"]
    assert execution["verification"]["passed"] is True
    for name in ("config_digest", "spec_hash", "inputs_record_digest",
                 "input_digest:correlators", "input_group:correlators",
                 "input_sample_ids:correlators"):
        assert checks[name]["passed"], name


def test_historical_manifest_without_inputs_record_is_reported_not_passed(project):
    (run,) = project.plan("rotate")
    text = run.paths.manifest.read_text()
    start = text.index("[inputs_record]")
    end = text.index("\n\n", start)
    run.paths.manifest.write_text(text[:start] + text[end + 2:])
    run = project.run(run.run_id)
    assert "inputs_record" not in run.manifest
    assert rotate.execute(run)["status"] == "published"
    check = run.attempts()[0]["execution"]["verification"]["checks"]["inputs_record_digest"]
    assert check == {"passed": True, "status": "not-recorded (historical manifest)"}


# -- record what ran ---------------------------------------------------------------


def _code_change(monkeypatch, changes):
    from fvspec import identity
    from fvspec.stages import common

    real = identity.code_identity

    def changed():
        code = real()
        for (label, key), value in changes.items():
            if key == "module_path":
                code[label]["module_path"] = value
            else:
                code[label]["git"] = {**(code[label]["git"] or {}), key: value}
        return code

    monkeypatch.setattr(common, "code_identity", changed)


def test_changed_implementation_is_rejected_before_compute(project, monkeypatch):
    from fvspec.errors import ImplementationChanged

    (run,) = project.plan("rotate")
    _code_change(monkeypatch, {("slat", "commit"): "0" * 40})
    calls = _no_compute(monkeypatch, rotate)
    with pytest.raises(ImplementationChanged, match="slat.commit"):
        rotate.execute(run)
    assert calls == [] and not run.is_published
    (attempt,) = run.attempts()
    assert attempt["outcome"]["status"] == "implementation-changed"
    implementation = attempt["execution"]["implementation"]
    assert implementation["matches_plan"] is False
    assert "slat.commit" in implementation["scientific_differences"]


def test_accepted_implementation_change_is_recorded(project, monkeypatch):
    (run,) = project.plan("rotate")
    _code_change(monkeypatch, {("slat", "commit"): "0" * 40})
    outcome = rotate.execute(run, accept_code_change="test: relabelled slat commit")
    assert outcome["status"] == "published"
    implementation = run.attempts()[0]["execution"]["implementation"]
    assert implementation["accepted_change"] == "test: relabelled slat commit"
    assert run.results["implementation"]["accepted_change"] == "test: relabelled slat commit"
    assert run.results["implementation"]["scientific_differences"] == ["slat.commit"]


def test_location_change_is_informational(project, monkeypatch):
    (run,) = project.plan("rotate")
    _code_change(monkeypatch, {("slat", "module_path"): "/elsewhere/slat"})
    assert rotate.execute(run)["status"] == "published"
    execution = run.attempts()[0]["execution"]
    implementation = execution["implementation"]
    assert implementation["matches_plan"] is True
    assert implementation["scientific_differences"] == []
    assert "slat.module_path" in implementation["informational_differences"]
    assert execution["code"]["slat"]["module_path"] == "/elsewhere/slat"
    assert run.results["implementation"]["matches_plan"] is True
