"""Shared exception types for FireDataForge."""


class LayerUnavailable(Exception):
    """Raised by a layer builder when a required dependency is missing.

    Lets the task summary distinguish an *expected* skip (an absent dataset or
    credential) from an *unexpected* failure (a bug or a transient service error).
    """
