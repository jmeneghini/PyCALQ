"""Exception types. Every user-facing failure is an :class:`FvspecError`."""

from __future__ import annotations


class FvspecError(Exception):
    """A project, spec, plan or run problem with a message meant for the user."""


class SpecError(FvspecError):
    """An authored TOML file is missing, malformed or fails validation."""


class ProjectNotFound(FvspecError):
    """No schema-marked ``project.toml`` above the starting directory."""


class SelectionError(FvspecError):
    """A name, prefix or label selects nothing, or more than one thing."""


class AmbiguousSelection(SelectionError):
    """A selector matches several distinct candidates; planning needs a decision."""


class ResolutionError(FvspecError):
    """A spec cannot be resolved against its inputs (fails before any compute)."""


class InputIdentityError(ResolutionError):
    """An input's content, group, order or metadata differs from its pinned identity."""


class FrozenRunChanged(InputIdentityError):
    """A frozen run's config, input records, inputs or dependencies changed after planning."""


class RunStateError(FvspecError):
    """A run directory is incomplete, already published, or otherwise not usable."""


class PublicationConflict(RunStateError):
    """Another attempt already claimed or published this run's results."""


class ValidationFailed(FvspecError):
    """An attempt's artifacts did not pass validation; nothing was published."""


class ImplementationChanged(RunStateError):
    """The executing fvspec/slat implementation differs from the one the run was planned with."""
