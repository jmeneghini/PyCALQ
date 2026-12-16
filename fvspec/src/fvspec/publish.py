"""Exclusive claims and atomic, no-clobber publication on one filesystem.

Temporary files come from :func:`tempfile.mkstemp` in the destination
directory, so concurrent writers never share a temporary name (kbfit recorded a
real Slurm race on a fixed ``<name>.tmp``). :func:`atomic_write` replaces, via
the shared :func:`slat.files.atomic_replace`; :func:`publish_new` links and so
refuses to replace an existing file, and stays here because only fvspec needs it.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from slat.files import atomic_replace


def _temporary(path: Path, data: bytes) -> Path:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(name)


def atomic_write(path: str | Path, data: str | bytes) -> None:
    """Replace ``path`` atomically with ``data`` (UTF-8 for ``str``, fsynced).

    The parent must exist. On failure the destination is unchanged and the
    private ``.<name>.<random>.tmp`` file is removed.
    """
    atomic_replace(path, data, fsync=True)


def publish_new(path: str | Path, data: str | bytes) -> None:
    """Create ``path`` with complete contents, or raise :class:`FileExistsError`.

    Readers never observe a partial file: the content is written to a private
    temporary file and hard-linked into place, which fails if ``path`` exists.
    """
    path = Path(path)
    tmp = _temporary(path, data.encode() if isinstance(data, str) else data)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def claim_file(path: str | Path, content: str) -> bool:
    """Create ``path`` exclusively; ``False`` if another writer holds it."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    return True


def claim_dir(path: str | Path) -> Path:
    """Create directory ``path`` exclusively (its parent must exist)."""
    path = Path(path)
    path.mkdir(parents=False, exist_ok=False)
    return path


def dumps_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=False, allow_nan=False) + "\n"
