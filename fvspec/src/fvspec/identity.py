"""Canonical encoding, digests and implementation identity.

Digests are written ``sha256:<hex>``. The scientific hash covers schema-tagged
canonical JSON (sorted keys, no whitespace, ordered arrays kept in order).
"""

from __future__ import annotations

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


def normalize_digest(value: str) -> str:
    """Accept a bare hex SHA-256 or ``sha256:<hex>``; return the prefixed form."""
    value = value.strip().lower()
    hexpart = value[len(PREFIX):] if value.startswith(PREFIX) else value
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


def strip_private(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip_private(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [strip_private(v) for v in value]
    return value


def environment_identity() -> dict[str, Any]:
    """The running interpreter's environment: prefix, conda package digest, host."""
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
