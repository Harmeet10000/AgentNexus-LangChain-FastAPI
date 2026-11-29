"""Application port for Saul's canonical document reads.

The application layer needs document existence/ownership, persisted ingestion
readiness, canonical text, and boundary-preserving chunks. It must not import
the persistence adapter that satisfies those reads, so the contract and its
persistence-neutral projections live here; the concrete Postgres adapter in
``adapters/document_source.py`` implements this Protocol structurally.

Injection rides the session's ``RunnableConfig`` (``configurable``): the
Postgres checkpointer repopulates the persisted configurable from
``thread_id``/``checkpoint_ns``/``checkpoint_id`` only
(``langgraph.checkpoint.postgres.aio.AsyncPostgresSaver.aput``), so this
per-session object never reaches a checkpoint blob while every resume round
keeps it — the graph itself stays compiled once per process.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field
from returns.result import Result

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Final

    from langchain_core.runnables import RunnableConfig

# ---------------------------------------------------------------------------
# Failure taxonomy (caller-side union, translated into feature unions at edges)
# ---------------------------------------------------------------------------


class DocumentTextFailureCode(StrEnum):
    """Why a canonical document-content read produced no text."""

    NOT_FOUND = "not_found"
    EMPTY = "empty"
    UNAVAILABLE = "unavailable"


class DocumentTextFailure(BaseModel):
    """Typed outcome of a failed document-content read."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: DocumentTextFailureCode
    message: str
    doc_id: str
    details: dict[str, object] | None = None


type DocumentContentResult[T] = Result[T, DocumentTextFailure]


DocumentReadinessState = Literal[
    "completed",
    "completed_with_warnings",
    "not_ready",
    "failed",
]


class DocumentReadiness(BaseModel, frozen=True):
    """Persisted ingestion state used by Saul's admission gate.

    ``completed_with_warnings`` is deliberately a separate terminal state.  A
    caller may choose to accept it, but it must never be silently collapsed
    into either ``completed`` or ``no_evidence``.
    """

    status: DocumentReadinessState
    warning_count: int = 0
    warnings: tuple[dict[str, object], ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    retryable: bool = False


class CanonicalDocumentChunk(BaseModel, frozen=True):
    """One persisted chunk, with enough identity to cite it safely.

    The Saul graph must never turn a set of documents into one anonymous text
    string.  ``document_id`` + ``document_version`` + ``chunk_index`` is the
    canonical identity even when a test double does not provide the database
    UUID in ``chunk_id``.
    """

    chunk_id: str
    document_id: str
    document_version: int
    chunk_index: int
    # Stable per-file contract identity. ``None`` is legacy/unknown.
    contract_index: int | None = None
    content: str
    page_no: int = 0
    chunk_kind: str = "generic"
    locus: str | None = None
    clause_type: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)
    # Persisted quality warnings ride the run so ingestion readiness can report
    # a warnings-completed document honestly (the disclosure reads this — a
    # document that finished with warnings is not indistinguishable from a
    # clean READY one).
    quality_warnings: tuple[dict[str, object], ...] = ()

    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# Injection contract
# ---------------------------------------------------------------------------


class DocumentContentSource(Protocol):
    """Document reads the Saul pipeline needs: existence+ownership and text."""

    async def ensure_document(
        self, *, user_id: str, doc_id: str, tenant_id: str | None = None
    ) -> DocumentContentResult[None]:
        """Confirm the doc exists for this user; never reads its content."""
        ...

    async def check_readiness(
        self, *, user_id: str, doc_id: str, tenant_id: str | None = None
    ) -> DocumentContentResult[DocumentReadiness]:
        """Return the persisted ingestion state for an authorized document."""
        ...

    async def fetch_text(
        self, *, user_id: str, doc_id: str, tenant_id: str | None = None
    ) -> DocumentContentResult[str]:
        """Reassemble the document's canonical text."""
        ...

    async def fetch_segments(
        self,
        *,
        user_id: str,
        doc_ids: Sequence[str],
        tenant_id: str | None = None,
    ) -> DocumentContentResult[tuple[CanonicalDocumentChunk, ...]]:
        """Read canonical chunks without crossing document boundaries."""
        ...


DOCUMENT_SOURCE_CONFIG_KEY: Final[str] = "saul_document_content_source"


def document_content_source_from_config(
    config: RunnableConfig,
) -> DocumentContentSource | None:
    """Read the per-session injected source off the invoke config.

    The only writer of this key is ``AgentSaulService._build_config``; anything
    else present is wiring debris and resolves to ``None``, which the node
    reports as a clean state error instead of silently continuing.
    """
    configurable = config.get("configurable")
    if not isinstance(configurable, dict):
        return None
    source = configurable.get(DOCUMENT_SOURCE_CONFIG_KEY)
    if source is None:
        return None
    return cast("DocumentContentSource", source)
