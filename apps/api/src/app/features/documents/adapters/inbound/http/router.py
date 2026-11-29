"""Unified document ingestion, search, and QA endpoints."""

from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, File, Path, Query, Response, UploadFile, status
from returns.result import Failure, Success

from app.features.auth.adapters.inbound.http.dependencies import require_legal_role
from app.features.auth.domain.tenancy import LegalRole
from app.features.auth.public import AuthorizationContext
from app.features.documents.application.dto import (
    DocumentStatusResponse,
    DocumentUploadResponse,
    UnifiedAskRequest,
    UnifiedAskResponse,
    UnifiedRagRequest,
    UnifiedRagResponse,
    UnifiedSearchRequest,
    UnifiedSearchResponse,
)
from app.features.documents.application.retrieval.feedback import (
    RetrievalFeedbackReview,
    RetrievalFeedbackSignal,
)
from app.features.documents.domain.errors import (
    DocumentFeedbackAuthorizationError,
    DocumentValidationError,
)
from app.platform.config import get_settings
from app.platform.http.result.render import APIResponse, render_result
from app.platform.http.upload_validation import read_bounded_upload, upload_issue_details
from app.platform.observability.logging import logger
from app.platform.resilience.rate_limit import get_rate_limiter

from .dependencies import (
    DocumentAuthorizationDep,
    DocumentCommandServiceDep,
    DocumentDeletionServiceDep,
    DocumentQueryServiceDep,
    RetrievalFeedbackQueueQueryDep,
    RetrievalFeedbackServiceDep,
    limit_retrieval_feedback_queue,
    require_retrieval_feedback_console_origin,
)
from .dto import (
    DeletionPolicyState,
    DocumentDeletionResponse,
    DocumentDeletionStatusResponse,
    DocumentRecoveryResponse,
    RetrievalFeedbackCaptureRequest,
    RetrievalFeedbackQueueItemResponse,
    RetrievalFeedbackQueueRequest,
    RetrievalFeedbackQueueResponse,
    RetrievalFeedbackReviewRequest,
)
from .feedback_capture_context import (
    issue_feedback_capture_token,
    resolve_feedback_capture_token,
)

if TYPE_CHECKING:
    from app.features.documents.application.retrieval.queue import RetrievalFeedbackQueuePage
    from app.features.documents.domain.errors import DocumentResult

router = APIRouter(tags=["documents"])

limit_document_upload = get_rate_limiter(3, 3, 300, scope="document-upload")
limit_document_search = get_rate_limiter(20, 20, 60, scope="document-search")
limit_document_qa = get_rate_limiter(5, 5, 60, scope="document-qa")
# Deletion is a destructive, gated operation: a tight per-principal quota
# (5 actions per 5 minutes, scoped so this quota is this endpoint's alone).
limit_document_delete = get_rate_limiter(5, 5, 300, scope="document-delete")
# The status read is content-free but tenant-scoped; a light scoped quota
# keeps polling honest without starving the delete quota.
limit_document_delete_status = get_rate_limiter(30, 30, 60, scope="document-delete-status")
limit_retrieval_feedback = get_rate_limiter(30, 30, 60, scope="retrieval-feedback")


def _narrow_document_scope(
    authorization: DocumentAuthorizationDep,
    requested: list[str],
    *,
    explicit: bool,
) -> tuple[str, ...]:
    """Client filters can narrow authority; explicit empty means deny-all."""
    if explicit and not requested:
        return ()
    return authorization.narrow_document_ids(requested)


def _scope_filter_was_provided(model: object, field: str) -> bool:
    fields = getattr(model, "model_fields_set", set())
    return field in fields


@router.post(
    path="/documents/upload",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(limit_document_upload)],
)
async def upload_document(
    file: Annotated[UploadFile, File()],
    service: DocumentCommandServiceDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[DocumentUploadResponse]:
    settings = get_settings()
    upload_result = await read_bounded_upload(
        file,
        max_size=settings.MAX_UPLOAD_SIZE,
        allowed_extensions=settings.ALLOWED_EXTENSIONS,
    )
    if isinstance(upload_result, Failure):
        issue = upload_result.failure()
        return render_result(
            Failure(
                DocumentValidationError(
                    message=issue.message,
                    details=upload_issue_details(issue),
                    source="documents_router",
                )
            ),
            response,
            message="Document queued for ingestion",
            success_status=status.HTTP_201_CREATED,
        )
    raw_bytes = upload_result.unwrap()
    content_type = file.content_type or "application/octet-stream"
    result = await service.upload_document(
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        filename=file.filename,
        content_type=content_type,
        raw_bytes=raw_bytes,
    )
    return render_result(
        result,
        response,
        message="Document queued for ingestion",
        success_status=status.HTTP_201_CREATED,
    )


@router.get(
    "/documents/{doc_id}/status",
)
async def get_document_status(
    doc_id: Annotated[str, Path(min_length=1)],
    service: DocumentCommandServiceDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[DocumentStatusResponse]:
    result = await service.get_status(
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        document_id=doc_id,
    )
    return render_result(result, response, message="Document ingestion status")


@router.delete(
    "/documents/{doc_id}",
    dependencies=[Depends(limit_document_delete)],
)
async def delete_document(
    doc_id: Annotated[str, Path(min_length=1)],
    service: DocumentDeletionServiceDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[DocumentDeletionResponse]:
    """Initiate a policy-gated, tenant-scoped, idempotent deletion (harden 7.2).

    Authorization rides the tenant boundary (`tenancy.py`: a tenant is the
    ownership boundary; ``user_id`` remains an audit identity): the machinery's
    tenant-scoped load answers an unknown or cross-tenant id with the same
    typed not-found, so existence never leaks across tenants. While
    ``DELETION_POLICY_APPROVED`` is closed, the gate returns the typed
    ``deletion_policy_not_approved`` refusal and removes nothing; once open,
    the lifecycle marks the document and chunk versions invisible in Postgres,
    invalidates exact Graphiti versions, and purges regenerable cache and
    idempotency state. Original and chunk versions remain recoverable for the
    configured window; the scheduled worker hard-purges them after it expires.
    A tenant-scoped tombstone makes retries answer ``already_deleted``.
    """
    result: DocumentResult[DocumentDeletionResponse] = (
        await service.delete_document(
            tenant_id=authorization.tenant_id,
            document_id=doc_id,
            actor_id=authorization.user_id,
        )
    ).map(
        lambda outcome: DocumentDeletionResponse(
            doc_id=outcome.document_id,
            tenant_id=outcome.tenant_id,
            outcome=outcome.outcome,
            actor_id=outcome.actor_id,
            removed=dict(outcome.removed),
        )
    )
    return render_result(result, response, message="Document deletion processed")


@router.get(
    "/documents/{doc_id}/deletion-status",
    dependencies=[Depends(limit_document_delete_status)],
)
async def get_document_deletion_status(
    doc_id: Annotated[str, Path(min_length=1)],
    service: DocumentDeletionServiceDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[DocumentDeletionStatusResponse]:
    """Read the content-free deletion status the machinery tracks (harden 7.2).

    A status read is NOT a delete attempt: the policy gate's typed refusal
    blocks removals, never this question — a closed gate still reports its
    named constants so a client can see why deletion is disabled. The
    tombstone lookup is tenant-scoped by the store, so a foreign tenant sees
    only an honest ``deleted: false``.
    """
    deletion_status = await service.deletion_status(
        tenant_id=authorization.tenant_id,
        document_id=doc_id,
    )
    tombstone = deletion_status.tombstone
    return render_result(
        Success(
            DocumentDeletionStatusResponse(
                doc_id=deletion_status.document_id,
                deleted=tombstone is not None
                and tombstone.event_type in {"soft_delete", "hard_purge"},
                policy_gate=DeletionPolicyState(
                    approved=deletion_status.policy_approved,
                    soft_window_days=deletion_status.soft_window_days,
                    tombstone_retention_days=deletion_status.tombstone_retention_days,
                ),
                event_type=tombstone.event_type if tombstone is not None else None,
                actor_id=tombstone.actor_id if tombstone is not None else None,
                deleted_at=tombstone.timestamp if tombstone is not None else None,
                version_range=(list(tombstone.version_range) if tombstone is not None else None),
                retention_days=(tombstone.retention_days if tombstone is not None else None),
            )
        ),
        response,
        message="Document deletion status",
    )


@router.post("/documents/{doc_id}/recover")
async def recover_document(
    doc_id: Annotated[str, Path(min_length=1)],
    service: DocumentDeletionServiceDep,
    authorization: Annotated[
        AuthorizationContext, Depends(require_legal_role(LegalRole.CORPUS_ADMIN))
    ],
    response: Response,
) -> APIResponse[DocumentRecoveryResponse]:
    """Recover a soft-deleted document after live corpus-admin authorization."""
    result = await service.recover_document(
        authorization=authorization,
        document_id=doc_id,
    )
    mapped = result.map(
        lambda outcome: DocumentRecoveryResponse(
            doc_id=outcome.document_id,
            tenant_id=outcome.tenant_id,
            outcome=outcome.outcome,
            actor_id=outcome.actor_id,
        )
    )
    return render_result(mapped, response, message="Document recovery processed")


@router.post(
    "/search",
    dependencies=[Depends(limit_document_search)],
)
async def unified_search(
    payload: UnifiedSearchRequest,
    service: DocumentQueryServiceDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[UnifiedSearchResponse]:
    result = await service.search(
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        allowed_doc_ids=_narrow_document_scope(
            authorization,
            payload.metadata_filter.document_ids,
            explicit=_scope_filter_was_provided(payload.metadata_filter, "document_ids"),
        ),
        payload=payload,
    )
    settings = get_settings()
    if isinstance(result, Success) and settings.RETRIEVAL_FEEDBACK_CONSOLE_ENABLED:
        search_response = result.unwrap()
        secret = settings.OAUTH_STATE_SECRET.get_secret_value().encode("utf-8")
        search_response = search_response.model_copy(
            update={
                "items": [
                    item.model_copy(
                        update={
                            "feedback_capture_token": issue_feedback_capture_token(
                                secret=secret,
                                tenant_id=authorization.tenant_id,
                                user_id=authorization.user_id,
                                query=payload.query,
                                chunk_id=item.chunk_id,
                                document_id=item.document_id,
                            )
                        }
                    )
                    for item in search_response.items
                ]
            }
        )
        result = Success(search_response)
    return render_result(result, response, message="Unified search results")


@router.post(
    path="/search/rag",
    dependencies=[Depends(limit_document_qa)],
)
async def unified_rag(
    payload: UnifiedRagRequest,
    service: DocumentQueryServiceDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[UnifiedRagResponse]:
    result = await service.rag(
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        allowed_doc_ids=_narrow_document_scope(
            authorization,
            payload.metadata_filter.document_ids,
            explicit=_scope_filter_was_provided(payload.metadata_filter, "document_ids"),
        ),
        payload=payload,
    )
    return render_result(result, response, message="Unified RAG results")


@router.post(
    path="/search/ask",
    dependencies=[Depends(limit_document_qa)],
)
async def ask_corpus(
    payload: UnifiedAskRequest,
    service: DocumentQueryServiceDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[UnifiedAskResponse]:
    result = await service.ask(
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        allowed_doc_ids=_narrow_document_scope(
            authorization,
            payload.doc_ids_filter,
            explicit=_scope_filter_was_provided(payload, "doc_ids_filter"),
        ),
        payload=payload,
        require_graphiti_verified=False,
    )
    return render_result(result, response, message="Grounded corpus answer")


@router.post(
    path="/legal/ask",
    dependencies=[Depends(limit_document_qa)],
)
async def ask_legal(
    payload: UnifiedAskRequest,
    service: DocumentQueryServiceDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[UnifiedAskResponse]:
    result = await service.ask(
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        allowed_doc_ids=_narrow_document_scope(
            authorization,
            payload.doc_ids_filter,
            explicit=_scope_filter_was_provided(payload, "doc_ids_filter"),
        ),
        payload=payload,
        require_graphiti_verified=True,
    )
    return render_result(result, response, message="Grounded legal answer")


@router.post(
    path="/search/feedback",
    dependencies=[
        Depends(limit_retrieval_feedback),
        Depends(require_retrieval_feedback_console_origin),
    ],
)
async def capture_retrieval_feedback(
    payload: RetrievalFeedbackCaptureRequest,
    service: RetrievalFeedbackServiceDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[RetrievalFeedbackSignal]:
    """Capture a candidate only from a recently served, live-authorized result."""
    settings = get_settings()
    context = resolve_feedback_capture_token(
        payload.capture_token,
        secret=settings.OAUTH_STATE_SECRET.get_secret_value().encode("utf-8"),
        tenant_id=authorization.tenant_id,
        user_id=authorization.user_id,
    )
    if context is None:
        result: DocumentResult[RetrievalFeedbackSignal] = Failure(
            DocumentValidationError(
                message="Feedback capture context is invalid or expired",
                details={"field": "capture_token"},
                source="documents_router",
            )
        )
        return render_result(result, response, message="Retrieval feedback captured")
    result = await service.capture(
        tenant_id=authorization.tenant_id,
        user_id=authorization.user_id,
        allowed_document_ids=authorization.allowed_doc_ids,
        query=context["query"],
        kind=payload.kind,
        served_chunk_ids=tuple(context["served_chunk_ids"]),
        served_document_ids=tuple(context["served_document_ids"]),
        evidence_policy=context["evidence_policy"],
        idempotency_key=payload.idempotency_key,
    )
    return render_result(result, response, message="Retrieval feedback captured")


@router.post(
    path="/search/feedback/review",
    dependencies=[
        Depends(limit_retrieval_feedback),
        Depends(require_retrieval_feedback_console_origin),
    ],
)
async def review_retrieval_feedback(
    payload: RetrievalFeedbackReviewRequest,
    service: RetrievalFeedbackServiceDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[RetrievalFeedbackReview]:
    """Append an immutable reviewer decision; non-reviewers cannot promote."""
    if not authorization.has_legal_role(LegalRole.REVIEWER):
        result: DocumentResult[RetrievalFeedbackReview] = Failure(
            DocumentFeedbackAuthorizationError(
                message="Reviewer role required",
                details={"operation": "retrieval_feedback.review"},
                source="documents_router",
            )
        )
    else:
        result = await service.review(
            signal_id=payload.signal_id,
            tenant_id=authorization.tenant_id,
            reviewer_id=authorization.user_id,
            decision=payload.decision,
            expected_chunk_ids=payload.expected_chunk_ids,
            expected_document_ids=payload.expected_document_ids,
            document_kind=payload.document_kind,
            difficulty=payload.difficulty,
            notes=payload.notes,
            jurisdiction=payload.jurisdiction,
            reason=payload.reason,
        )
    logger.bind(
        operation="retrieval_feedback.review",
        outcome="success" if isinstance(result, Success) else "failure",
        signal_id=str(payload.signal_id),
    ).info("Retrieval feedback review completed")
    return render_result(result, response, message="Retrieval feedback reviewed")


@router.get(
    path="/search/feedback/queue",
    dependencies=[Depends(limit_retrieval_feedback_queue)],
)
async def list_retrieval_feedback_queue(
    filters: Annotated[RetrievalFeedbackQueueRequest, Query()],
    query: RetrievalFeedbackQueueQueryDep,
    authorization: DocumentAuthorizationDep,
    response: Response,
) -> APIResponse[RetrievalFeedbackQueueResponse]:
    """Read a reviewer-only, content-bounded page for the live tenant."""
    if not authorization.has_legal_role(LegalRole.REVIEWER):
        result: DocumentResult[RetrievalFeedbackQueueResponse] = Failure(
            DocumentFeedbackAuthorizationError(
                message="Reviewer role required",
                details={"operation": "retrieval_feedback.queue_read"},
                source="documents_router",
            )
        )
    else:
        queue_result = await query.list_page(
            tenant_id=authorization.tenant_id,
            page_size=filters.limit,
            status=filters.status,
            kind=filters.kind,
            date_from=filters.captured_from,
            date_to=filters.captured_to,
            cursor=filters.cursor,
        )
        if isinstance(queue_result, Failure):
            result = Failure(queue_result.failure())
        else:
            page: RetrievalFeedbackQueuePage = queue_result.unwrap()
            result = Success(
                RetrievalFeedbackQueueResponse(
                    items=tuple(
                        RetrievalFeedbackQueueItemResponse.from_queue_item(item)
                        for item in page.items
                    ),
                    next_cursor=page.next_cursor,
                    has_more=page.next_cursor is not None,
                )
            )
    logger.bind(
        operation="retrieval_feedback.queue_read",
        outcome="success" if isinstance(result, Success) else "failure",
        item_count=len(result.unwrap().items) if isinstance(result, Success) else 0,
    ).info("Retrieval feedback queue read completed")
    return render_result(result, response, message="Retrieval feedback queue")
