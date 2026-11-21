"""Application-owned ingestion job/runtime DTOs (transport-neutral).

HTTP request and wiring code must import these canonical definitions; the API
HTTP DTO module is the only consumer that used to own them.
"""

from __future__ import annotations

from graphiti_core.graphiti import Graphiti
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field, SkipValidation

from app.capabilities.extraction.langextract.service import AsyncExtractionService
from app.features.documents.application.ports.ingestion import (
    DocumentIngestionRepository,
    TransactionCheckpoint,
)
from app.utils.storage import StorageService


class IngestionJob(BaseModel):
    """Identity/data cluster for one document ingestion job (read model)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    user_id: str
    tenant_id: str = ""
    document_version: int = Field(default=1, ge=1)
    attempt: int = Field(default=0, ge=0)
    task_id: str | None = None
    filename: str
    content_type: str
    object_uri: str


class IngestionRuntime(BaseModel):
    """Runtime services for document ingestion (explicit per-call dependencies)."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    object_store: StorageService
    repo: SkipValidation[DocumentIngestionRepository]
    graphiti: Graphiti | None = None
    llm: BaseChatModel
    extraction: AsyncExtractionService | None = None
    graph_writer: object | None = None
    idempotency: object | None = None
    transaction_checkpoint: SkipValidation[TransactionCheckpoint] | None = None
