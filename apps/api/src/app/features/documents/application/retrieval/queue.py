"""Bounded, tenant-scoped retrieval-feedback queue reads."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, cast
from uuid import UUID

from pydantic import BaseModel, ConfigDict, ValidationError
from returns.result import Failure, Success
from sqlalchemy import and_, or_, select
from sqlalchemy import cast as sql_cast
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.types import String

from app.features.audit.adapters.outbound.postgres.models import AuditLog
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_models import (
    RetrievalFeedbackQueue,
)
from app.features.documents.domain.errors import (
    DocumentDatabaseError,
    DocumentNotFoundError,
    DocumentValidationError,
)

if TYPE_CHECKING:
    from typing import Any

    from sqlalchemy import Select
    from sqlalchemy.engine import RowMapping
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.features.documents.domain.errors import DocumentResult

_MAX_PAGE_SIZE = 100
_CURSOR_VERSION = 1
_ENTITY_TYPE = "retrieval_feedback"
_CAPTURE_ACTION = "retrieval_feedback.captured"
_CURSOR_CONFIG_REQUIRED = "cursor signing bytes must be configured"
_MALFORMED_CAPTURE_IDS = "capture identifiers are malformed"
_MALFORMED_CURSOR = "cursor is malformed or bound to another query"
type QueueStatus = Literal["pending", "reviewed"]
type QueueKind = Literal["accepted", "rejected", "citation_clicked"]
type EvidencePolicy = Literal["mechanically_verified", "graph_indexed_only"]


class RetrievalFeedbackQueueItem(BaseModel):
    """The content-bounded fields permitted in the review queue."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    signal_id: UUID
    captured_at: datetime
    kind: QueueKind
    status: QueueStatus
    query: str
    served_chunk_ids: tuple[str, ...]
    served_document_ids: tuple[str, ...]
    evidence_policy: EvidencePolicy


class RetrievalFeedbackQueuePage(BaseModel):
    """One stable page and the opaque cursor for its successor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    items: tuple[RetrievalFeedbackQueueItem, ...]
    next_cursor: str | None


class RetrievalFeedbackQueueQuery:
    """Read feedback through a narrow projection and signed keyset cursor."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        cursor_secret: bytes,
        console_enabled: bool = False,
    ) -> None:
        if not cursor_secret:
            raise ValueError(_CURSOR_CONFIG_REQUIRED)
        self._session = session
        self._cursor_secret = cursor_secret
        self._console_enabled = console_enabled

    async def list_page(
        self,
        *,
        tenant_id: str,
        page_size: int = 50,
        status: QueueStatus | None = None,
        kind: QueueKind | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        cursor: str | None = None,
    ) -> DocumentResult[RetrievalFeedbackQueuePage]:
        """Filter first, then keyset-page by the complete `(time, signal)` order."""
        if not self._console_enabled:
            return Failure(
                DocumentNotFoundError(
                    message="Retrieval feedback console is unavailable",
                    details={"operation": "retrieval_feedback.queue_read"},
                    source="retrieval_feedback_queue",
                )
            )
        if not tenant_id:
            return Failure(_invalid_queue_query("tenant_id is required"))
        if not 1 <= page_size <= _MAX_PAGE_SIZE:
            return Failure(_invalid_queue_query("page_size must be between 1 and 100"))

        start = _utc(date_from)
        end = _utc(date_to)
        if start is not None and end is not None and start > end:
            return Failure(_invalid_queue_query("date_from must not be later than date_to"))

        filter_digest = _filters_digest(
            tenant_id=tenant_id,
            status=status,
            kind=kind,
            date_from=start,
            date_to=end,
        )
        position: tuple[datetime, UUID] | None = None
        if cursor is not None:
            decoded = self._decode_cursor(
                cursor,
                tenant_id=tenant_id,
                filter_digest=filter_digest,
            )
            if isinstance(decoded, Failure):
                return Failure(decoded.failure())
            position = decoded.unwrap()

        statement = _queue_statement(
            tenant_id=tenant_id,
            status=status,
            kind=kind,
            date_from=start,
            date_to=end,
            position=position,
            page_size=page_size,
        )
        try:
            rows = (await self._session.execute(statement)).mappings().all()
        except SQLAlchemyError as exc:
            exc.add_note("operation=retrieval_feedback.queue_read")
            return Failure(
                DocumentDatabaseError(
                    message="Unable to read retrieval feedback queue",
                    details={"operation": "retrieval_feedback.queue_read"},
                    source="retrieval_feedback_queue",
                )
            )

        has_more = len(rows) > page_size
        page_rows = rows[:page_size]
        try:
            items = tuple(_queue_item(row) for row in page_rows)
        except (ValidationError, TypeError, ValueError, KeyError):
            return Failure(
                DocumentDatabaseError(
                    message="Retrieval feedback queue contains an invalid capture fact",
                    details={"operation": "retrieval_feedback.queue_projection"},
                    source="retrieval_feedback_queue",
                )
            )
        next_cursor = None
        if has_more and page_rows:
            last_row = page_rows[-1]
            next_cursor = self._encode_cursor(
                tenant_id=tenant_id,
                filter_digest=filter_digest,
                captured_at=cast("datetime", last_row["captured_at"]),
                signal_id=cast("UUID", last_row["signal_id"]),
            )
        return Success(RetrievalFeedbackQueuePage(items=items, next_cursor=next_cursor))

    def _encode_cursor(
        self,
        *,
        tenant_id: str,
        filter_digest: str,
        captured_at: datetime,
        signal_id: UUID,
    ) -> str:
        payload = {
            "v": _CURSOR_VERSION,
            "tenant": _tenant_fingerprint(self._cursor_secret, tenant_id),
            "filters": filter_digest,
            "captured_at": _as_utc(captured_at).isoformat(),
            "signal_id": str(signal_id),
        }
        encoded = _b64encode(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
        signature = hmac.new(self._cursor_secret, encoded.encode(), hashlib.sha256).digest()
        return f"{encoded}.{_b64encode(signature)}"

    def _decode_cursor(
        self,
        cursor: str,
        *,
        tenant_id: str,
        filter_digest: str,
    ) -> DocumentResult[tuple[datetime, UUID]]:
        try:
            encoded, signature_text = cursor.split(".", maxsplit=1)
            signature = _b64decode(signature_text)
            payload = json.loads(_b64decode(encoded))
        except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError):
            return Failure(_invalid_queue_query(_MALFORMED_CURSOR))
        expected = hmac.new(self._cursor_secret, encoded.encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(signature, expected):
            return Failure(_invalid_queue_query(_MALFORMED_CURSOR))
        if (
            not isinstance(payload, dict)
            or payload.get("v") != _CURSOR_VERSION
            or payload.get("tenant") != _tenant_fingerprint(self._cursor_secret, tenant_id)
            or payload.get("filters") != filter_digest
        ):
            return Failure(_invalid_queue_query(_MALFORMED_CURSOR))
        timestamp_value = payload.get("captured_at")
        signal_value = payload.get("signal_id")
        if not isinstance(timestamp_value, str) or not isinstance(signal_value, str):
            return Failure(_invalid_queue_query(_MALFORMED_CURSOR))
        try:
            position = (_as_utc(datetime.fromisoformat(timestamp_value)), UUID(signal_value))
        except (ValueError, TypeError):
            return Failure(_invalid_queue_query(_MALFORMED_CURSOR))
        return Success(position)


def _queue_item(row: RowMapping) -> RetrievalFeedbackQueueItem:
    chunk_ids = row["served_chunk_ids"]
    document_ids = row["served_document_ids"]
    if not isinstance(chunk_ids, list) or not isinstance(document_ids, list):
        raise TypeError(_MALFORMED_CAPTURE_IDS)
    return RetrievalFeedbackQueueItem(
        signal_id=cast("UUID", row["signal_id"]),
        captured_at=_as_utc(cast("datetime", row["captured_at"])),
        kind=cast("QueueKind", row["kind"]),
        status=cast("QueueStatus", row["status"]),
        query=cast("str", row["query"]),
        served_chunk_ids=tuple(cast("str", value) for value in chunk_ids),
        served_document_ids=tuple(cast("str", value) for value in document_ids),
        evidence_policy=cast("EvidencePolicy", row["evidence_policy"]),
    )


def _queue_statement(
    *,
    tenant_id: str,
    status: QueueStatus | None,
    kind: QueueKind | None,
    date_from: datetime | None,
    date_to: datetime | None,
    position: tuple[datetime, UUID] | None,
    page_size: int,
) -> Select[Any]:
    filters = [RetrievalFeedbackQueue.tenant_id == tenant_id]
    if status is not None:
        filters.append(RetrievalFeedbackQueue.status == status)
    if kind is not None:
        filters.append(RetrievalFeedbackQueue.kind == kind)
    if date_from is not None:
        filters.append(RetrievalFeedbackQueue.captured_at >= date_from)
    if date_to is not None:
        filters.append(RetrievalFeedbackQueue.captured_at <= date_to)
    if position is not None:
        captured_at, signal_id = position
        filters.append(
            or_(
                RetrievalFeedbackQueue.captured_at > captured_at,
                and_(
                    RetrievalFeedbackQueue.captured_at == captured_at,
                    RetrievalFeedbackQueue.signal_id > signal_id,
                ),
            )
        )
    return (
        select(
            RetrievalFeedbackQueue.signal_id.label("signal_id"),
            RetrievalFeedbackQueue.captured_at.label("captured_at"),
            RetrievalFeedbackQueue.kind.label("kind"),
            RetrievalFeedbackQueue.status.label("status"),
            AuditLog.metadata_["query"].as_string().label("query"),
            AuditLog.metadata_["served_chunk_ids"].label("served_chunk_ids"),
            AuditLog.metadata_["served_document_ids"].label("served_document_ids"),
            AuditLog.metadata_["evidence_policy"].as_string().label("evidence_policy"),
        )
        .join(
            AuditLog,
            and_(
                AuditLog.entity_type == _ENTITY_TYPE,
                AuditLog.entity_id == sql_cast(RetrievalFeedbackQueue.signal_id, String),
                AuditLog.action == _CAPTURE_ACTION,
            ),
        )
        .where(*filters)
        .order_by(
            RetrievalFeedbackQueue.captured_at.asc(),
            RetrievalFeedbackQueue.signal_id.asc(),
        )
        .limit(page_size + 1)
    )


def _filters_digest(
    *,
    tenant_id: str,
    status: QueueStatus | None,
    kind: QueueKind | None,
    date_from: datetime | None,
    date_to: datetime | None,
) -> str:
    canonical = json.dumps(
        [tenant_id, status, kind, _date_key(date_from), _date_key(date_to)],
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _tenant_fingerprint(secret: bytes, tenant_id: str) -> str:
    return hmac.new(secret, tenant_id.encode(), hashlib.sha256).hexdigest()


def _date_key(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return _as_utc(value)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64decode(value: str) -> bytes:
    decoded = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    if _b64encode(decoded) != value:
        message = "cursor component is not canonically encoded"
        raise ValueError(message)
    return decoded


def _invalid_queue_query(message: str) -> DocumentValidationError:
    return DocumentValidationError(
        message=message,
        details={"operation": "retrieval_feedback.queue_read"},
        source="retrieval_feedback_queue",
    )


__all__ = [
    "RetrievalFeedbackQueueItem",
    "RetrievalFeedbackQueuePage",
    "RetrievalFeedbackQueueQuery",
]
