"""Database schemas package — deprecated shim.

Canonical locations:
- ChatMessage / ChatSession → app.features.agent_saul.adapters.outbound.postgres.models
- DocumentVector → this module (legacy, superseded by UnifiedDocument)
Kept for one release so `from database.schemas import DocumentVector` keeps working.
"""

from .document_vectors import DocumentVector

__all__: list[str] = [
    "DocumentVector",
]
