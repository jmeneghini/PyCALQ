"""Canonical encoding, digests and implementation identity.

Digests are written ``sha256:<hex>``. The scientific hash covers schema-tagged
canonical JSON (sorted keys, no whitespace, ordered arrays kept in order).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

PREFIX = "sha256:"


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest_bytes(data: bytes) -> str:
    return PREFIX + hashlib.sha256(data).hexdigest()


def digest_value(value: Any) -> str:
    return digest_bytes(canonical_json(value))


def file_digest(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            h.update(block)
    return PREFIX + h.hexdigest()


# sigmondsamplings' ``SigmondWriter`` stamps this file attribute with a fresh
# ``uuid4`` on every write (sigmondsamplings.observables.identity.ARTIFACT_ATTR):
# import estimate refs hash it, so samples rewritten in place get new refs. Each
# reassignment also leaves the previous ID's bytes in freed file space. These are
# the only per-run bytes in an otherwise deterministic file.
REVISION_ATTR = "ss_artifact_id"
_REVISION_PLACEHOLDER = "0" * 36


def stabilize_revision(path: str | Path) -> str | None:
    """Make a writer-stamped HDF5 file byte-reproducible; return its new revision ID.

    The file is repacked: every root attribute and top-level object is copied
    (``H5Ocopy``) into a fresh file, which drops freed space holding earlier
    random IDs, with ``ss_artifact_id`` set to a fixed placeholder. The new ID is
    that file's SHA-256 shaped as a UUID, written over the placeholder in place
    (``attrs.modify`` at equal length leaves no other bytes changed). Different
    contents still give a different revision, which is the writer's guarantee;
    identical writes now give identical bytes. Returns None, leaving the file
    untouched, when it carries no such attribute.
    """
    import tempfile
    import uuid

    import h5py

    path = Path(path)
    with h5py.File(path, "r") as src:
        if REVISION_ATTR not in src.attrs:
            return None
    # A private, unique temp on the destination filesystem: concurrent repacks of
    # one path never share a file, os.replace stays atomic, and a failure leaves
    # the original untouched with no temp behind.
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".repack")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with h5py.File(path, "r") as src, h5py.File(tmp, "w") as dst:
            for name in src.attrs:
                dtype = src.attrs.get_id(name).dtype
                value = _REVISION_PLACEHOLDER if name == REVISION_ATTR else src.attrs[name]
                dst.attrs.create(name, value, dtype=dtype)
            for name in src:
                src.copy(src[name], dst, name=name)
        new = str(uuid.UUID(hex=file_digest(tmp).removeprefix(PREFIX)[:32]))
        with h5py.File(tmp, "a") as handle:
            handle.attrs.modify(REVISION_ATTR, new)
        os.chmod(tmp, path.stat().st_mode & 0o7777)  # mkstemp creates 0600
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return new


def normalize_digest(value: str) -> str:
    """Accept a bare hex SHA-256 or ``sha256:<hex>``; return the prefixed form."""
    value = value.strip().lower()
    hexpart = value.removeprefix(PREFIX)
    if len(hexpart) != 64 or any(c not in "0123456789abcdef" for c in hexpart):
        raise ValueError(f"not a SHA-256 digest: {value!r}")
    return PREFIX + hexpart


def _git(directory: Path, *args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(directory), *args], check=True,
                              capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def git_state(directory: Path) -> dict[str, Any] | None:
    """Commit, branch and dirty state of the repository containing ``directory``."""
    top = _git(directory, "rev-parse", "--show-toplevel")
    if top is None:
        return None
    top = top.strip()
    status = _git(directory, "status", "--porcelain") or ""
    diff = _git(directory, "diff", "HEAD", "--binary") or ""
    return {
        "repository": top,
        "commit": (_git(directory, "rev-parse", "HEAD") or "").strip(),
        "branch": (_git(directory, "rev-parse", "--abbrev-ref", "HEAD") or "").strip(),
        "dirty": bool(status.strip()),
        "status": status.splitlines(),
        "diff_sha256": digest_bytes(diff.encode()) if diff else None,
        "_diff": diff,
    }


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def code_identity() -> dict[str, Any]:
    """Exact code of fvspec and the slat implementation, plus key package versions.

    The working-tree diff of each repository is kept under ``_diff`` for the
    caller to snapshot; it is not part of the recorded identity itself.
    """
    import slat

    import fvspec

    code: dict[str, Any] = {}
    for label, module in (("fvspec", fvspec), ("slat", slat)):
        location = Path(module.__file__).resolve().parent
        code[label] = {"module_path": str(location), "git": git_state(location)}
    code["python"] = sys.version.split()[0]
    code["implementation"] = platform.python_implementation()
    code["packages"] = {name: _version(name) for name in
                        ("sigmondsamplings", "fvspec", "numpy", "scipy", "h5py", "pydantic",
                         "tomlkit", "xarray")}
    return code


def code_summary(code: dict[str, Any]) -> dict[str, Any]:
    """The recorded implementation identity of :func:`code_identity` (manifest ``code``)."""
    out: dict[str, Any] = {"python": code["python"]}
    for label in ("fvspec", "slat"):
        git = code[label]["git"] or {}
        out[label] = {"module_path": code[label]["module_path"], "commit": git.get("commit", ""),
                      "branch": git.get("branch", ""), "dirty": bool(git.get("dirty")),
                      **({"diff_sha256": git["diff_sha256"]} if git.get("diff_sha256") else {})}
    out["packages"] = {k: v for k, v in code["packages"].items() if v is not None}
    return out


SCIENTIFIC_CODE_FIELDS = ("commit", "dirty", "diff_sha256")
"""Per-repository fields whose change is a change of scientific implementation."""
INFORMATIONAL_CODE_FIELDS = ("module_path", "branch")
"""Per-repository fields that only locate or name the same implementation."""


def compare_code(planned: dict[str, Any], current: dict[str, Any],
                 labels: tuple[str, ...] = ("fvspec", "slat"), *,
                 interpreter: bool = True) -> tuple[list[str], list[str]]:
    """``(scientific, informational)`` differences between two :func:`code_summary` records."""
    scientific, informational = [], []
    for label in labels:
        a, b = planned.get(label) or {}, current.get(label) or {}
        scientific += [f"{label}.{k}" for k in SCIENTIFIC_CODE_FIELDS if a.get(k) != b.get(k)]
        informational += [f"{label}.{k}" for k in INFORMATIONAL_CODE_FIELDS
                          if a.get(k) != b.get(k)]
    if interpreter:
        if planned.get("python") != current.get("python"):
            scientific.append("python")
        a, b = planned.get("packages") or {}, current.get("packages") or {}
        scientific += [f"packages.{k}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return scientific, informational


def strip_private(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip_private(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [strip_private(v) for v in value]
    return value


def environment_identity() -> dict[str, Any]:
    """The running interpreter's environment: prefix, conda package digest, host.

    Reading every installed distribution's metadata costs ~0.7 s on lqcd-ernest,
    and the installed set does not change within a process, so it is computed
    once per process (a copy is returned).
    """
    import copy

    return copy.deepcopy(_environment_identity())


@functools.lru_cache(maxsize=1)
def _environment_identity() -> dict[str, Any]:
    prefix = Path(sys.prefix)
    meta = prefix / "conda-meta"
    listing = sorted(p.name for p in meta.glob("*.json")) if meta.is_dir() else []
    dists = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()
                   if d.metadata["Name"])
    return {
        "prefix": str(prefix),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "conda_packages_sha256": digest_value(listing) if listing else None,
        "python_distributions_sha256": digest_value(dists),
        "host": platform.node(),
        "platform": platform.platform(),
    }
