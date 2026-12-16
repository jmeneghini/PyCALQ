"""fvspec: correlator-to-spectrum project workflow built on slat.

The project layer (:class:`Project`, :class:`ProjectPaths`, typed specs) needs
only pydantic; numerical stages import slat on first use.
"""

from __future__ import annotations

from .errors import FvspecError
from .paths import AttemptPaths, ProjectPaths, RunPaths
from .project import Project

__all__ = ["AttemptPaths", "FvspecError", "Project", "ProjectPaths", "RunPaths"]
__version__ = "0.1.0.dev0"
