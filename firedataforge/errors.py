"""Shared exception types for FireDataForge."""


class LayerUnavailable(Exception):
    """Raised by a layer builder when a required dependency is missing.

    Lets the task summary distinguish an *expected* skip (an absent dataset or
    credential) from an *unexpected* failure (a bug or a transient service error).
    """


class ArchiveUnavailable(RuntimeError):
    """The remote FEDS-MTBS archive could not be read.

    Says nothing about whether the archive holds the requested fire, so it must
    not be handled like a confirmed absence.
    """
