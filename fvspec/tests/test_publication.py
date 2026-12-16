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


# -- step 3: atomic_write is slat.files.atomic_replace(fsync=True) --------------------------

def _leftovers(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".tmp"))


def test_atomic_write_uses_shared_helper_with_fsync_and_hidden_temp(tmp_path, monkeypatch):
    import slat.files

    from fvspec import publish

    assert publish.atomic_replace is slat.files.atomic_replace
    seen = []
    real_replace, real_fsync = os.replace, os.fsync

    def spy_replace(src, dst):
        seen.append(("replace", Path(src).name, Path(dst).name))
        return real_replace(src, dst)

    def spy_fsync(fd):
        seen.append(("fsync",))
        return real_fsync(fd)

    monkeypatch.setattr(os, "replace", spy_replace)
    monkeypatch.setattr(os, "fsync", spy_fsync)
    target = tmp_path / "f.json"
    atomic_write(target, "ü\n")
    assert target.read_bytes() == "ü\n".encode("utf-8")  # UTF-8 whatever the locale
    assert seen[0] == ("fsync",) and seen[1][0] == "replace"  # fsynced before the rename
    tmp_name = seen[1][1]
    assert tmp_name.startswith(".f.json.") and tmp_name.endswith(".tmp")
    assert seen[1][2] == "f.json" and _leftovers(tmp_path) == []
    atomic_write(target, b"\x00raw")  # bytes verbatim, replacing
    assert target.read_bytes() == b"\x00raw"


@pytest.mark.parametrize("where", ["replace", "fsync-interrupt", "encode", "missing-parent"])
def test_atomic_write_failure_before_replace_keeps_target_and_cleans_up(tmp_path, monkeypatch,
                                                                       where):
    target = tmp_path / "f.txt"
    target.write_text("old\n")
    data, expected = "new\n", OSError
    if where == "replace":
        def fail(src, dst):
            assert Path(src).exists()  # the complete temp file is there until the rename
            raise OSError("rename failed")
        monkeypatch.setattr(os, "replace", fail)
    elif where == "fsync-interrupt":
        def fail(fd):
            raise Interrupt("killed during fsync")
        monkeypatch.setattr(os, "fsync", fail)
        expected = Interrupt
    elif where == "encode":
        data, expected = "bad \udc80 surrogate", UnicodeEncodeError
    else:
        target = tmp_path / "missing" / "f.txt"
        expected = FileNotFoundError
    with pytest.raises(expected):
        atomic_write(target, data)
    monkeypatch.undo()
    if where == "missing-parent":
        assert not target.parent.exists()  # atomic_write does not create parents
    else:
        assert target.read_text() == "old\n"
    assert _leftovers(tmp_path) == []


def test_publish_new_failures_leave_no_temp(tmp_path, monkeypatch):
    target = tmp_path / "results.toml"
    publish_new(target, "winner\n")
    with pytest.raises(FileExistsError):
        publish_new(target, "loser\n")
    assert target.read_text() == "winner\n" and _leftovers(tmp_path) == []

    def fail(fd):
        raise Interrupt("killed during fsync")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(Interrupt):
        publish_new(tmp_path / "other.toml", "x")
    monkeypatch.undo()
    assert not (tmp_path / "other.toml").exists() and _leftovers(tmp_path) == []


def _shared_dir(tmp_path: Path, name: str) -> Path:
    """``FVSPEC_ATOMIC_TEST_DIR`` puts the race on a shared filesystem (e.g. RAID)."""
    base = os.environ.get("FVSPEC_ATOMIC_TEST_DIR")
    if not base:
        return tmp_path
    path = Path(base) / f"{name}-{os.uname().nodename}-{os.getpid()}"
    path.mkdir(parents=True)
    return path


_WRITER = """
import sys, time
from pathlib import Path
from fvspec.publish import atomic_write
target, i, n, go = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
while not go.exists():
    time.sleep(0.001)
payload = (b"%02d" % i) * (1 << 17)
for k in range(n):
    atomic_write(target, payload)
"""

_PUBLISHER = """
import sys, time
from pathlib import Path
from fvspec.publish import publish_new
target, i, go = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
while not go.exists():
    time.sleep(0.001)
try:
    publish_new(target, "publisher %s\\n" % i)
except FileExistsError:
    sys.exit(3)
"""


def _spawn(script: str, *args) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([SRC, os.environ.get("PYTHONPATH", "")])}
    return subprocess.Popen([sys.executable, "-c", script, *map(str, args)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_atomic_write_concurrent_processes_never_tear(tmp_path):
    import shutil

    directory = _shared_dir(tmp_path, "atomic-write")
    target, go = directory / "status.bin", directory / "go"
    target.write_bytes(b"--" * (1 << 17))
    valid = {(b"%02d" % i) * (1 << 17) for i in range(4)} | {target.read_bytes()}
    procs = [_spawn(_WRITER, target, i, 150, go) for i in range(4)]
    go.touch()
    reads = torn = 0
    while any(p.poll() is None for p in procs):
        data = target.read_bytes()
        reads += 1
        torn += data not in valid
    outs = [p.communicate(timeout=300) for p in procs]
    assert [p.returncode for p in procs] == [0] * 4, outs
    assert torn == 0 and reads > 0
    assert target.read_bytes() in valid
    assert _leftovers(directory) == []
    if directory != tmp_path:
        shutil.rmtree(directory)


def test_publish_new_concurrent_processes_exactly_one_wins(tmp_path):
    import shutil

    directory = _shared_dir(tmp_path, "publish-new")
    target, go = directory / "results.toml", directory / "go"
    procs = [_spawn(_PUBLISHER, target, i, go) for i in range(6)]
    go.touch()
    outs = [p.communicate(timeout=300) for p in procs]
    codes = [p.returncode for p in procs]
    assert sorted(codes) == [0] + [3] * 5, outs
    assert target.read_text() == f"publisher {codes.index(0)}\n"
    assert _leftovers(directory) == []
    if directory != tmp_path:
        shutil.rmtree(directory)


def test_failed_validation_copy_at_publication_leaves_claim_and_no_temp(project, monkeypatch):
    from fvspec.stages import common

    (run,) = project.plan("rotate")
    real = os.replace

    def fail_validation(src, dst):
        if Path(dst) == run.paths.validation:
            raise OSError("rename failed for validation.json")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", fail_validation)
    with pytest.raises(OSError, match="validation.json"):
        rotate.execute(run)
    monkeypatch.undo()
    assert not run.paths.validation.exists() and not run.is_published
    assert _leftovers(run.paths.root) == []
    assert common.publication_status(run)["state"] == "claimed-unpublished"
    (first,) = run.attempts()
    assert first["outcome"]["status"] == "failed"
    with pytest.raises(PublicationConflict):
        rotate.execute(run)  # the claim still holds; nothing is overwritten
    common.release_claim(run, "attempt-001", writer_stopped="test: same process, raised")
    outcome = rotate.execute(run)
    assert outcome["status"] == "published" and outcome["attempt_id"] == "attempt-003"
    assert json.loads(run.paths.validation.read_text())["attempt_id"] == "attempt-003"
    assert rotate.validate_published(project.run(run.run_id))["passed"]
