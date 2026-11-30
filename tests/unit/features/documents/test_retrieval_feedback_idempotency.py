from datetime import UTC, datetime
from uuid import uuid4

from returns.result import Success

from app.features.audit.application.dto.list import ListAuditEntriesOutput
from app.features.audit.application.dto.record import RecordAuditEntryOutput
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_service import (
    RetrievalFeedbackService,
    _capture_fingerprint,
)
from app.features.documents.application.retrieval.feedback import RetrievalFeedbackKind

_UNEXPECTED_CAPTURE = "idempotency replay must not append a capture fact"


def test_capture_fingerprint_is_stable_and_payload_sensitive() -> None:
    values = {
        "query": "contract query",
        "kind": RetrievalFeedbackKind.ACCEPTED,
        "served_chunk_ids": ("chunk-a", "chunk-b"),
        "served_document_ids": ("doc-a",),
        "evidence_policy": "mechanically_verified",
    }

    assert _capture_fingerprint(**values) == _capture_fingerprint(**values)
    assert _capture_fingerprint(**values) != _capture_fingerprint(
        **{**values, "query": "different query"}
    )


async def test_same_idempotency_key_replays_original_signal_and_changed_payload_conflicts() -> None:
    signal_id = uuid4()
    fingerprint = _capture_fingerprint(
        query="contract query",
        kind=RetrievalFeedbackKind.ACCEPTED,
        served_chunk_ids=("chunk-a",),
        served_document_ids=("doc-a",),
        evidence_policy="mechanically_verified",
    )
    session = _ExistingCaptureSession(signal_id=signal_id, fingerprint=fingerprint)
    reader = _CaptureReader(signal_id)
    service = RetrievalFeedbackService(recorder=_UnusedRecorder(), reader=reader, session=session)  # type: ignore[arg-type]
    arguments = {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "allowed_document_ids": ("doc-a",),
        "query": "contract query",
        "kind": RetrievalFeedbackKind.ACCEPTED,
        "served_chunk_ids": ("chunk-a",),
        "served_document_ids": ("doc-a",),
        "evidence_policy": "mechanically_verified",
        "idempotency_key": "action-a",
    }

    replay = await service.capture(**arguments)
    assert replay.unwrap().signal_id == signal_id

    conflict = await service.capture(**{**arguments, "query": "changed query"})
    assert conflict.failure().code.value == "DOCUMENT_CONFLICT"


class _ExistingCaptureSession:
    def __init__(self, *, signal_id, fingerprint: str) -> None:
        self.row = type(
            "QueueRow",
            (),
            {"signal_id": signal_id, "request_fingerprint": fingerprint, "status": "pending"},
        )()

    async def scalar(self, _statement):
        return self.row


class _CaptureReader:
    def __init__(self, signal_id) -> None:
        self.signal_id = signal_id

    async def list(self, _query):
        fact = RecordAuditEntryOutput(
            id=uuid4(),
            entity_type="retrieval_feedback",
            entity_id=str(self.signal_id),
            action="retrieval_feedback.captured",
            user_id="user-a",
            metadata_={
                "query": "contract query",
                "kind": "accepted",
                "served_chunk_ids": ["chunk-a"],
                "served_document_ids": ["doc-a"],
                "evidence_policy": "mechanically_verified",
                "tenant_id": "tenant-a",
            },
            created_at=datetime.now(UTC),
        )
        return Success(ListAuditEntriesOutput(entries=(fact,), total=1))


class _UnusedRecorder:
    async def record(self, _entry):
        raise AssertionError(_UNEXPECTED_CAPTURE)
