"""Signed, short-lived context proving which document result was served.

The token is a tamper-evident transport for feedback facts, never an
authorization credential. Capture still requires a live authorization context
and rechecks the current document allowlist before appending the signal.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import TYPE_CHECKING, TypedDict, cast
from uuid import uuid4

if TYPE_CHECKING:
    from typing import Literal

    from app.features.documents.application.retrieval.feedback import FeedbackEvidencePolicy

_TOKEN_VERSION = 1
_TOKEN_TTL_SECONDS = 30 * 60
_MAX_QUERY_LENGTH = 8192


class FeedbackCaptureContext(TypedDict):
    version: Literal[1]
    tenant_id: str
    user_id: str
    response_id: str
    expires_at: int
    query: str
    served_chunk_ids: list[str]
    served_document_ids: list[str]
    evidence_policy: FeedbackEvidencePolicy


def issue_feedback_capture_token(
    *,
    secret: bytes,
    tenant_id: str,
    user_id: str,
    query: str,
    chunk_id: str,
    document_id: str,
    evidence_policy: FeedbackEvidencePolicy = "mechanically_verified",
) -> str | None:
    """Issue result-specific feedback context from a successful search response."""
    if not query.strip() or len(query) > _MAX_QUERY_LENGTH or not chunk_id or not document_id:
        return None
    context: FeedbackCaptureContext = {
        "version": _TOKEN_VERSION,
        "tenant_id": tenant_id,
        "user_id": user_id,
        "response_id": str(uuid4()),
        "expires_at": int(time.time()) + _TOKEN_TTL_SECONDS,
        "query": query,
        "served_chunk_ids": [chunk_id],
        "served_document_ids": [document_id],
        "evidence_policy": evidence_policy,
    }
    payload = _encode(
        json.dumps(context, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
    )
    signature = _sign(secret, payload)
    return f"{payload}.{signature}"


def resolve_feedback_capture_token(
    token: str,
    *,
    secret: bytes,
    tenant_id: str,
    user_id: str,
) -> FeedbackCaptureContext | None:
    """Validate token integrity, lifetime, and principal binding."""
    try:
        payload, supplied_signature = token.split(".", maxsplit=1)
        expected_signature = _sign(secret, payload)
        if not hmac.compare_digest(supplied_signature, expected_signature):
            return None
        raw = json.loads(_decode(payload))
        context = cast("FeedbackCaptureContext", raw)
        if not _is_context_valid(
            context,
            tenant_id=tenant_id,
            user_id=user_id,
            now=int(time.time()),
        ):
            return None
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    else:
        return context


def _is_context_valid(
    context: FeedbackCaptureContext,
    *,
    tenant_id: str,
    user_id: str,
    now: int,
) -> bool:
    """Validate only the claims minted by the issuer above."""
    if context["version"] != _TOKEN_VERSION:
        return False
    if context["tenant_id"] != tenant_id or context["user_id"] != user_id:
        return False
    if context["expires_at"] < now or not context["response_id"]:
        return False
    if not context["query"].strip() or len(context["query"]) > _MAX_QUERY_LENGTH:
        return False
    return len(context["served_chunk_ids"]) == 1 and len(context["served_document_ids"]) == 1


def _sign(secret: bytes, payload: str) -> str:
    digest = hmac.new(secret, payload.encode("ascii"), hashlib.sha256).digest()
    return _encode(digest)


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
