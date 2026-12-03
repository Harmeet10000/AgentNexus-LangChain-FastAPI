"""
Agent Saul HTTP router.

Endpoints:
    POST /agent-saul/sessions            → create thread_id, return WS URL
    GET  /agent-saul/sessions/{id}/export → NDJSON transcript export

The WebSocket streaming endpoint lives in
``app.features.agent_saul.adapters.inbound.websocket.endpoint`` (registered onto this
router object at import time — see the bottom of this module).

The router is intentionally thin.  Every non-trivial decision lives in
AgentSaulService.  Routers handle: transport lifecycle, dependency injection,
validation of the first inbound frame, and structured error emission.
"""

from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import AsyncIterator
from datetime import datetime
from hashlib import sha256
from json import dumps, loads
from typing import TYPE_CHECKING, Annotated, Any, cast
from uuid import uuid4

from fastapi import APIRouter, Depends, Path, Query, Request, Response
from fastapi.responses import StreamingResponse
from returns.result import Failure, Success

from app.features.agent_saul.adapters.inbound.agui.dependencies import admit_console_read
from app.features.agent_saul.adapters.inbound.agui.stream import SSERunSink
from app.features.agent_saul.adapters.inbound.http.dependencies import (
    AgentSaulDepsAnnotated,
    DocumentContentSourceDep,
    EvidenceServiceDep,
    TranscriptExporterDep,
    TranscriptRepositoryDep,
    make_agent_saul_service,
)
from app.features.agent_saul.adapters.inbound.http.dto import (
    CreateSessionRequest,
    CreateSessionResponse,
    FinalReportReadResponse,
    SessionEvidenceItemResponse,
    SessionEvidenceReadResponse,
)
from app.features.agent_saul.application.runtime import SaulThreadContext
from app.features.agent_saul.application.service import AgentSaulService
from app.features.agent_saul.application.transcript.export import ExportTranscript
from app.features.agent_saul.application.transcript.projection import SessionStatus
from app.features.agent_saul.domain.errors import (
    AgentSaulDocumentNotFoundError,
    AgentSaulValidationError,
)
from app.features.auth.adapters.inbound.http.dependencies import (
    CurrentAuthorizationContext,
    TenantMembershipServiceDep,
)
from app.features.documents.adapters.inbound.http.dependencies import (
    DocumentAuthorizationDep,
    StreamDocumentAuthorizationDep,
)
from app.platform.config import get_settings
from app.platform.http.result.render import APIResponse, render_result
from app.platform.observability.logging import logger
from app.platform.resilience.rate_limit import get_rate_limiter

if TYPE_CHECKING:
    from app.features.agent_saul.application.transcript.export import PreparedTranscriptExport

if TYPE_CHECKING:
    from app.features.agent_saul.application.transcript.export import PreparedTranscriptExport

router = APIRouter(
    prefix="/agent-saul",
    tags=["agent-saul"],
)

limit_agent_session_creation = get_rate_limiter(10, 10, 60, scope="agent-sessions")


def _encode_transcript_cursor(turn_seq: int, ordinal: int, row_id: int) -> str:
    raw = dumps([turn_seq, ordinal, row_id], separators=(",", ":")).encode()
    return urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_transcript_cursor(value: str | None) -> tuple[int, int, int] | None:
    if value is None:
        return None
    decode_error: Exception | None = None
    parts: object = None
    try:
        decoded = urlsafe_b64decode(value + "=" * (-len(value) % 4))
        parts = loads(decoded)
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        decode_error = exc
    if decode_error is not None:
        message = "invalid transcript cursor"
        raise ValueError(message) from decode_error
    if (
        not isinstance(parts, list)
        or len(parts) != 3
        or any(type(part) is not int or part < 0 for part in parts)
    ):
        message = "invalid cursor tuple"
        raise ValueError(message)
    return parts[0], parts[1], parts[2]


def _session_filter_fingerprint(
    status: str | None, attention: bool | None, document_id: str | None
) -> str:
    return sha256(
        dumps([status, attention, document_id], separators=(",", ":")).encode()
    ).hexdigest()


def _encode_session_cursor(updated_at: Any, row_id: int, fingerprint: str) -> str:
    raw = dumps(
        {"v": 1, "updatedAt": updated_at.isoformat(), "id": row_id, "filters": fingerprint},
        separators=(",", ":"),
    ).encode()
    return urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_session_cursor(value: str | None, fingerprint: str) -> tuple[Any, int] | None:
    if value is None:
        return None
    try:
        raw = urlsafe_b64decode(value + "=" * (-len(value) % 4))
        payload = loads(raw)
    except (ValueError, TypeError, KeyError, UnicodeDecodeError) as exc:
        message = "invalid session cursor"
        raise ValueError(message) from exc
    if not isinstance(payload, dict) or not _valid_session_cursor(payload, fingerprint):
        message = "invalid session cursor"
        raise ValueError(message)
    return datetime.fromisoformat(payload["updatedAt"]), payload["id"]


def _valid_session_cursor(payload: dict[str, Any], fingerprint: str) -> bool:
    row_id = payload.get("id")
    updated_at = payload.get("updatedAt")
    return (
        payload.get("v") == 1
        and payload.get("filters") == fingerprint
        and type(row_id) is int
        and row_id > 0
        and isinstance(updated_at, str)
    )


# ---------------------------------------------------------------------------
# HTTP: session pre-flight
# ---------------------------------------------------------------------------


def get_websocket_url(request: Request, path: str) -> str:
    """Task 3.5: Proxy-aware absolute WebSocket URL.

    Honors X-Forwarded-Proto / X-Forwarded-Host only when
    FASTAPI_GUARD_TRUSTED_PROXIES is configured — the same trust decision the
    HTTP middleware applies to forwarded headers.
    """
    settings = get_settings()
    trusted = bool(settings.FASTAPI_GUARD_TRUSTED_PROXIES)
    forwarded_proto = request.headers.get("x-forwarded-proto") if trusted else None
    forwarded_host = request.headers.get("x-forwarded-host") if trusted else None

    scheme = (
        forwarded_proto.split(",")[0].strip()
        if forwarded_proto
        else ("wss" if request.url.scheme == "https" else "ws")
    )
    host = (
        forwarded_host.split(",")[0].strip()
        if forwarded_host
        else request.headers.get("host") or request.url.netloc
    )
    return f"{scheme}://{host}{path}"


@router.post(
    "/sessions",
    summary="Create a new Agent Saul session and receive a thread_id + WS URL",
    dependencies=[Depends(limit_agent_session_creation)],
)
async def create_session(  # noqa: PLR0917 — FastAPI dependency injection boundary
    body: CreateSessionRequest,
    document_source: DocumentContentSourceDep,
    authorization: CurrentAuthorizationContext,
    document_authorization: DocumentAuthorizationDep,
    transcript_repository: TranscriptRepositoryDep,
    request: Request,
    response: Response,
) -> APIResponse[Any]:
    thread_id = str(uuid4())
    ws_path = f"{get_settings().API_PREFIX}/agent-saul/ws/{thread_id}"
    ws_url = get_websocket_url(request, ws_path)

    log = logger.bind(
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        thread_id=thread_id,
        doc_id=body.primary_doc_id,
    )

    # ``CurrentAuthorizationContext`` intentionally carries no document
    # allowlist: auth owns identity/roles while the documents repository owns
    # the tenant corpus capability.  Resolve that capability here before
    # narrowing the client selection.  Without this dependency every normal
    # create-session request intersects against the context's empty default
    # and is reduced to an empty scope before preflight.
    scoped_doc_ids = document_authorization.narrow_document_ids(body.allowed_doc_ids)
    if not scoped_doc_ids:
        return render_result(
            Failure(
                AgentSaulDocumentNotFoundError(
                    message="The requested documents were not found",
                    doc_id=body.primary_doc_id or body.doc_id or "",
                    user_id=authorization.user_id,
                )
            ),
            response,
        )
    primary_doc_id = body.primary_doc_id or body.doc_id
    if primary_doc_id not in scoped_doc_ids:
        primary_doc_id = scoped_doc_ids[0]

    result = await AgentSaulService.create_session_for_document(
        websocket_url=ws_url,
        thread_id=thread_id,
        doc_id=primary_doc_id,
        allowed_doc_ids=list(scoped_doc_ids),
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        document_source=document_source,
    )
    if isinstance(result, Failure):
        log.warning(
            "saul_session_creation_document_rejected",
            error_code=str(result.failure().code),
        )
    else:
        persisted = await transcript_repository.ensure_session(
            session_id=thread_id,
            user_id=authorization.user_id,
            tenant_id=authorization.tenant_id,
            document_scope=tuple(scoped_doc_ids),
        )
        if isinstance(persisted, Failure):
            return render_result(persisted, response, message="Session could not be created")
        log.info("saul_session_created")
    transport_result = result.map(
        lambda created: CreateSessionResponse(
            thread_id=created.thread_id,
            ws_url=created.ws_url,
            allowed_doc_ids=tuple(scoped_doc_ids),
            primary_doc_id=primary_doc_id,
        )
    )
    return render_result(
        transport_result,
        response,
        message="Session created",
    )


# ---------------------------------------------------------------------------
# HTTP: chat transcript export (design §3.3/D3)
# ---------------------------------------------------------------------------


@router.get(
    "/sessions",
    dependencies=[Depends(admit_console_read)],
    response_model=None,
    include_in_schema=get_settings().AGENT_CONSOLE_ENABLED,
)
async def list_agent_sessions(  # noqa: PLR0917 — FastAPI query/dependency boundary
    response: Response,
    authorization: CurrentAuthorizationContext,
    document_authorization: DocumentAuthorizationDep,
    repository: TranscriptRepositoryDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    status: Annotated[str | None, Query(max_length=32)] = None,
    attention_required: Annotated[bool | None, Query()] = None,
    document_id: Annotated[str | None, Query(min_length=1, max_length=100)] = None,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
) -> APIResponse[Any]:
    """List only owner-authorized session summaries from the safe projection."""
    valid_statuses = {item.value for item in SessionStatus}
    if status is not None and status not in valid_statuses:
        return render_result(
            Failure(AgentSaulValidationError(message="Session status filter is invalid")),
            response,
            message="Session list failed",
        )
    if document_id is not None and document_id not in document_authorization.allowed_doc_ids:
        return render_result(
            Failure(AgentSaulValidationError(message="Document filter is not authorized")),
            response,
            message="Session list failed",
        )
    fingerprint = _session_filter_fingerprint(status, attention_required, document_id)
    try:
        key = _decode_session_cursor(cursor, fingerprint)
    except ValueError:
        return render_result(
            Failure(AgentSaulValidationError(message="Session cursor is invalid")),
            response,
            message="Session list failed",
        )
    result = await repository.list_session_summaries(
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        authorized_document_ids=document_authorization.allowed_doc_ids,
        limit=limit + 1,
        after_updated_at=key[0] if key else None,
        after_id=key[1] if key else None,
        status=status,
        attention_required=attention_required,
        document_id=document_id,
    )
    if isinstance(result, Failure):
        return render_result(result, response, message="Session list failed")
    sessions = list(result.unwrap())
    has_more = len(sessions) > limit
    page = sessions[:limit]
    next_cursor = (
        _encode_session_cursor(page[-1].updated_at, page[-1].row_id, fingerprint)
        if has_more and page and page[-1].updated_at is not None
        else None
    )
    return render_result(
        Success(
            {
                "sessions": [
                    {
                        "sessionId": item.session_id,
                        "documentScope": item.document_scope,
                        "status": item.status,
                        "updatedAt": item.updated_at,
                        "attentionRequired": item.attention_required,
                        "interruptReason": item.interrupt_reason,
                    }
                    for item in page
                ],
                "nextCursor": next_cursor,
                "hasMore": has_more,
            }
        ),
        response,
        message="Session summaries loaded",
    )


@router.get(
    "/sessions/{session_id}/export",
    dependencies=[Depends(admit_console_read)],
    response_model=None,
    include_in_schema=get_settings().AGENT_CONSOLE_ENABLED,
)
async def export_session_transcript(
    session_id: Annotated[str, Path(min_length=1, max_length=100)],
    exporter: TranscriptExporterDep,
    authorization: CurrentAuthorizationContext,
    response: Response,
) -> StreamingResponse | APIResponse[Any]:
    """Stream one session's transcript in display order (turn_seq, ordinal).

    NDJSON, one row per line, so a client can render large transcripts
    incrementally. Redacted rows export AS redacted: ``content`` is null and
    ``redacted`` is true — erasure is represented, never reconstructed (§3.2).
    Ownership and schema gating happen in preflight BEFORE streaming begins.
    Pagination and cursor management are owned by PreparedTranscriptExport.
    """
    # Preflight: ownership + schema gate. Fails with proper HTTP status.
    prepare_result = await exporter.prepare(
        ExportTranscript(
            session_id=session_id,
            requesting_user_id=authorization.user_id,
            requesting_tenant_id=authorization.tenant_id,
        )
    )
    if isinstance(prepare_result, Failure):
        return render_result(prepare_result, response, message="Transcript export failed")

    prepared: PreparedTranscriptExport = prepare_result.unwrap()

    # Stream typed events, encode as NDJSON in the transport adapter
    async def rows() -> AsyncIterator[str]:
        async for event in prepared.events():
            # Serialize with snake_case (preserves existing wire format)
            yield dumps(event.model_dump(mode="json", by_alias=False)) + "\n"

    return StreamingResponse(
        rows(),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="transcript-{session_id}.ndjson"'},
    )


@router.get(
    "/sessions/{session_id}/transcript",
    dependencies=[Depends(admit_console_read)],
    response_model=None,
    include_in_schema=get_settings().AGENT_CONSOLE_ENABLED,
)
async def read_session_transcript(  # noqa: PLR0917 — FastAPI dependency boundary
    session_id: Annotated[str, Path(min_length=1, max_length=100)],
    response: Response,
    exporter: TranscriptExporterDep,
    authorization: CurrentAuthorizationContext,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    cursor: Annotated[str | None, Query(max_length=128)] = None,
) -> APIResponse[Any]:
    """Return one schema-gated JSON page from the shared export read model."""
    try:
        key = _decode_transcript_cursor(cursor)
    except ValueError:
        return render_result(
            Failure(AgentSaulValidationError(message="Transcript cursor is invalid")),
            response,
            message="Transcript read failed",
        )
    prepared_result = await exporter.prepare(
        ExportTranscript(
            session_id=session_id,
            requesting_user_id=authorization.user_id,
            requesting_tenant_id=authorization.tenant_id,
        )
    )
    if isinstance(prepared_result, Failure):
        return render_result(prepared_result, response, message="Transcript read failed")
    prepared: PreparedTranscriptExport = prepared_result.unwrap()
    page_result = await prepared.page(
        limit=limit,
        after_turn_seq=key[0] if key else None,
        after_ordinal=key[1] if key else None,
        after_id=key[2] if key else None,
    )
    if isinstance(page_result, Failure):
        return render_result(page_result, response, message="Transcript read failed")
    rows, has_more = page_result.unwrap()
    next_cursor = (
        _encode_transcript_cursor(rows[-1].turn_seq, rows[-1].ordinal, rows[-1].row_id)
        if rows and has_more
        else None
    )
    return render_result(
        Success(
            {
                "rows": [row.model_dump(mode="json", by_alias=False) for row in rows],
                "nextCursor": next_cursor,
                "hasMore": has_more,
            }
        ),
        response,
        message="Transcript page loaded",
    )


@router.get(
    "/sessions/{session_id}/evidence/{evidence_id}",
    dependencies=[Depends(admit_console_read)],
    response_model=None,
    include_in_schema=get_settings().AGENT_CONSOLE_ENABLED,
)
async def read_session_evidence(  # noqa: PLR0917 — FastAPI dependency boundary
    session_id: Annotated[str, Path(min_length=1, max_length=100)],
    evidence_id: Annotated[str, Path(min_length=1, max_length=128)],
    response: Response,
    authorization: CurrentAuthorizationContext,
    document_authorization: DocumentAuthorizationDep,
    repository: TranscriptRepositoryDep,
    evidence_service: EvidenceServiceDep,
) -> APIResponse[SessionEvidenceReadResponse]:
    """Read one run-issued evidence handle under the current session scope."""
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Cookie, Authorization, X-Tenant-Id"
    session_result = await repository.get_session_meta_for_tenant(
        session_id=session_id,
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
    )
    if isinstance(session_result, Failure):
        return cast(
            "APIResponse[SessionEvidenceReadResponse]",
            render_result(session_result, response, message="Evidence read failed"),
        )

    session_scope = session_result.unwrap().document_scope
    authorized_scope = tuple(
        document_id
        for document_id in session_scope
        if document_id in document_authorization.allowed_doc_ids
    )
    evidence_result = await evidence_service.read_evidence_for_thread(
        evidence_id=evidence_id,
        principal_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        allowed_doc_ids=authorized_scope,
        thread_id=session_id,
    )
    return render_result(
        Success(
            SessionEvidenceReadResponse(
                status=evidence_result.status,
                evidence_policy=evidence_result.evidence_policy,
                coverage=evidence_result.coverage,
                retryable=evidence_result.retryable,
                message=evidence_result.message,
                items=[
                    SessionEvidenceItemResponse(
                        evidence_id=item.evidence.evidence_id,
                        document_id=item.evidence.document_id,
                        document_version=item.evidence.document_version,
                        pipeline_version=item.evidence.pipeline_version,
                        page_no=item.evidence.page_no,
                        contract_index=item.evidence.contract_index,
                        graph_indexed=item.evidence.graph_indexed,
                        graph_indexed_at=item.evidence.graph_indexed_at,
                        document_title=item.document_title,
                        excerpt=item.content[:1200],
                        excerpt_truncated=len(item.content) > 1200,
                        preamble=item.preamble[:300],
                    )
                    for item in evidence_result.items[:1]
                ],
            )
        ),
        response,
        message="Evidence read completed",
    )


@router.get(
    "/sessions/{session_id}/report",
    dependencies=[Depends(admit_console_read)],
    response_model=None,
    include_in_schema=get_settings().AGENT_CONSOLE_ENABLED,
)
async def read_session_report(  # noqa: PLR0917 — FastAPI dependency boundary
    session_id: Annotated[str, Path(min_length=1, max_length=100)],
    response: Response,
    authorization: StreamDocumentAuthorizationDep,
    deps: AgentSaulDepsAnnotated,
    document_source: DocumentContentSourceDep,
    tenant_membership_service: TenantMembershipServiceDep,
) -> APIResponse[FinalReportReadResponse]:
    """Read the exact durable report checkpoint and separate review evidence."""
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Cookie, Authorization, X-Tenant-Id"
    context = SaulThreadContext(
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        thread_id=session_id,
        legal_roles=authorization.legal_roles,
        self_review_allowed=authorization.self_review_allowed,
        role_revision=authorization.role_revision,
        allowed_doc_ids=authorization.allowed_doc_ids,
        allowed_operations=authorization.allowed_operations,
        capabilities=authorization.capabilities,
    )
    service = make_agent_saul_service(
        deps=deps,
        context=context,
        sink=SSERunSink(session_id, str(uuid4())),
        document_source=document_source,
        tenant_membership_service=tenant_membership_service,
        cancel_on_abort=False,
    )
    result = await service.read_final_report()
    if isinstance(result, Failure):
        safe_error = result.failure().model_copy(
            update={"message": "The report is unavailable.", "details": None}
        )
        return render_result(Failure(safe_error), response, message="Report read failed")
    return render_result(
        result.map(
            lambda read: FinalReportReadResponse(
                status=read.status,
                findings_reviewed={
                    "status": read.findings_reviewed.status,
                    **(
                        {"reviewedAt": read.findings_reviewed.reviewed_at}
                        if read.findings_reviewed.reviewed_at is not None
                        else {}
                    ),
                },
                report_finalized=read.report_finalized,
                report_version=read.report_version,
                report=read.report,
            )
        ),
        response,
        message="Report loaded",
    )


# ---------------------------------------------------------------------------
# WebSocket endpoint — lives in the websocket transport package; importing it
# registers the WS route on the shared router object (single prefix/tags).
# ---------------------------------------------------------------------------


from app.features.agent_saul.adapters.inbound.websocket import (  # noqa: E402 — import registers the route on the shared router
    endpoint as _saul_ws_endpoint,  # noqa: F401
)
