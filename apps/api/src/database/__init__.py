"""Database package — kernel only. Feature tables live in app/features/*/model.py.

`DocumentVector` is re-exported here for legacy callers. Chat models are
feature-owned and live in
`app.features.agent_saul.adapters.outbound.postgres.models`; there is no chat
compatibility re-export.
"""

from .base import Base, PublicIdMixin, TimestampMixin

__all__ = [
    "Base",
    "DocumentVector",
    "PublicIdMixin",
    "TimestampMixin",
]


def __getattr__(name: str) -> type:
    """Lazy shim for DocumentVector — keeps the legacy import cycle broken."""
    if name == "DocumentVector":
        from database.schemas.document_vectors import (  # noqa: PLC0415 — lazy __getattr__ keeps the legacy DocumentVector import cycle broken
            DocumentVector as _DV,  # noqa: N814 — lazy __getattr__ keeps the legacy DocumentVector import cycle broken
        )

        return _DV
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
