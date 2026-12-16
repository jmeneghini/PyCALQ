"""Private attempts, interrupted publication, retries and competing writers."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from fvspec.errors import PublicationConflict, RunStateError
from fvspec.publish import atomic_write, claim_file, publish_new
from fvspec.stages import rotate

SRC = str(Path(__file__).resolve().parents[1] / "src")


class Interrupt(KeyboardInterrupt):
    pass


def test_interrupted_publish_then_retry(project):
    (run,) = project.plan("rotate")

    def stop(attempt):
        assert any(attempt.artifacts.iterdir())  # artifacts written, nothing published
        raise Interrupt("killed before publication")

    with pytest.raises(Interrupt):
        rotate.execute(run, before_publish=stop)
    (first,) = run.attempts()
    assert first["outcome"]["status"] == "interrupted"
    assert not run.is_published and not run.paths.publication_claim.exists()
    assert not run.paths.validation.exists()
    assert (run.paths.attempt("attempt-001").artifacts / "pivot.hdf5").is_file()

    outcome = rotate.execute(run)
    assert outcome["attempt_id"] == "attempt-002" and outcome["status"] == "published"
    assert run.results["attempt_id"] == "attempt-002"
    assert all(a["path"].startswith("attempts/attempt-002/") for a in run.results["artifacts"])
    assert [a["outcome"]["status"] for a in run.attempts()] == ["interrupted", "published"]


def test_competing_attempts_publish_once_and_pins_hold(project):
    (run,) = project.plan("rotate")
    gate, release = threading.Event(), threading.Event()
    results = {}

    def slow(attempt):
        gate.set()
        release.wait(60)

    def first():
        try:
            results["first"] = rotate.execute(run, before_publish=slow)
        except PublicationConflict as exc:
            results["first"] = exc

    thread = threading.Thread(target=first)
    thread.start()
    assert gate.wait(120)
    second = rotate.execute(run)  # publishes while the first waits at the publication step
    pin = (run.run_id, "rotated-samplings", run.results["artifacts"][1]["sha256"])
    release.set()
    thread.join(120)
    assert second["status"] == "published"
    assert isinstance(results["first"], PublicationConflict)
    statuses = sorted(a["outcome"]["status"] for a in run.attempts())
    assert statuses == ["publication-conflict", "published"]

    reopened = project.run(pin[0])
    path = reopened.artifact_path(pin[1], expect_sha256=pin[2])
    assert path.parts[-3] == second["attempt_id"]
    assert reopened.open_rotated().values.data.shape[-1] == 13
    with pytest.raises(RunStateError, match="pinned"):
        reopened.artifact_path(pin[1], expect_sha256="sha256:" + "0" * 64)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(RunStateError, match="differs from published"):
        reopened.artifact_path(pin[1])


def test_two_processes_one_publication(project, project_root):
    (run,) = project.plan("rotate")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([SRC, os.environ.get("PYTHONPATH", "")])}
    cmd = [sys.executable, "-m", "fvspec", "--project", str(project_root), "--json", "run",
           run.run_id]
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env=env) for _ in range(2)]
    outs = [p.communicate(timeout=600) for p in procs]
    codes = sorted(p.returncode for p in procs)
    assert codes == [0, 2], outs
    published = [a for a in run.attempts() if a["outcome"]["status"] == "published"]
    assert len(published) == 1, [a["outcome"] for a in run.attempts()]
    assert run.results["attempt_id"] == published[0]["id"]
    assert rotate.validate_published(project.run(run.run_id))["passed"]
    stored = json.loads(run.paths.validation.read_text())
    assert stored["attempt_id"] == published[0]["id"]


def test_primitives(tmp_path):
    target = tmp_path / "f.txt"
    publish_new(target, "one")
    with pytest.raises(FileExistsError):
        publish_new(target, "two")
    assert target.read_text() == "one"
    assert claim_file(tmp_path / "c", "a") and not claim_file(tmp_path / "c", "b")
    errors = []

    def writer(i):
        try:
            for _ in range(50):
                atomic_write(target, f"writer {i}\n" * 1000)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    lines = set(target.read_text().splitlines())
    assert len(lines) == 1  # one complete writer's content, never a mix
    assert not list(tmp_path.glob(".f.txt.*.tmp"))


def test_abandoned_claim_is_reported_and_released_only_on_confirmation(project, monkeypatch):
    from fvspec.stages import common

    (run,) = project.plan("rotate")
    real = common.publish_new

    def killed(path, data):
        raise Interrupt("killed after the claim")

    monkeypatch.setattr(common, "publish_new", killed)
    with pytest.raises(Interrupt):
        rotate.execute(run)
    monkeypatch.setattr(common, "publish_new", real)

    status = common.publication_status(run)
    assert status["state"] == "claimed-unpublished"
    assert status["claim"]["attempt_id"] == "attempt-001"
    assert status["owner"]["outcome"] == "interrupted"
    assert status["owner"]["host"] and status["owner"]["pid"]
    os.utime(run.paths.publication_claim, (0, 0))  # an old claim is never reclaimed by age
    calls = []
    monkeypatch.setattr(rotate, "_compute", lambda run, attempt: calls.append(1))
    with pytest.raises(PublicationConflict, match="attempt-001.*interrupted"):
        rotate.execute(run)
    assert calls == []  # the conflict is found before any compute
    monkeypatch.undo()

    with pytest.raises(RunStateError, match="owned by attempt-001"):
        common.release_claim(run, "attempt-002", writer_stopped="job ended")
    with pytest.raises(RunStateError, match="confirm"):
        common.release_claim(run, "attempt-001", writer_stopped="  ")
    record = common.release_claim(run, "attempt-001", writer_stopped="job 1 ended (sacct)")
    assert not run.paths.publication_claim.exists()
    released = json.loads(record.read_text())
    assert released["claim"]["attempt_id"] == "attempt-001"
    assert released["writer_stopped"] == "job 1 ended (sacct)"

    outcome = rotate.execute(run)
    assert outcome["status"] == "published" and outcome["attempt_id"] == "attempt-003"
    assert common.publication_status(run)["state"] == "published"
    with pytest.raises(RunStateError, match="published"):
        common.release_claim(run, "attempt-003", writer_stopped="x")


def test_publication_status_cli(project, project_root, capsys):
    from test_run import cli

    (run,) = project.plan("rotate", label="pub")
    code, status = cli(project_root, "publication", "pub", capsys=capsys)
    assert code == 0 and status["state"] == "unclaimed"
    rotate.execute(run)
    code, status = cli(project_root, "publication", "pub", capsys=capsys)
    assert code == 0 and status["state"] == "published"
    assert status["published_by"] == "attempt-001"
