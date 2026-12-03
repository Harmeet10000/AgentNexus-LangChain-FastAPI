"""Deterministic, database-free accessibility acceptance contract server.

This module serves the *real built console* and the public HTTP/SSE/auth/tenant/
session/interrupt contracts it consumes. It is intentionally standalone: no
PostgreSQL, Neo4j, Redis, object storage, feature code, or external provider is
imported or contacted. It exists to check browser presentation behavior without
depending on cloud-service availability.

Scope: deterministic production-console *accessibility* acceptance. Backend
lifecycle acceptance is covered separately by tasks 6.9 and the guarded rollout
utility; this harness is not a backend integration test.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from starlette.requests import Request

DEFAULT_CONSOLE_DIST = Path(__file__).resolve().parents[3] / "apps" / "console" / "dist"
HTTP_HOST = "127.0.0.1"
HTTP_PORT = 5041
BIDI_PORT = 9566
SESSION_PATH = "/__a11y/session"
CONTROL_PATH = "/__a11y/control"
HEALTH_PATH = "/__a11y/health"
BRIDGE_COOKIE_NAME = "access_token"
SYNTHETIC_TOKEN = "a11y-local-synthetic-session"  # noqa: S105 — local synthetic session, not a secret
SYNTHETIC_USER_ID = "a11y-local-user"
SYNTHETIC_TENANT_IDS = ("tenant-a11y-primary", "tenant-a11y-secondary")
TENANT_DISPLAY_NAMES = {
    SYNTHETIC_TENANT_IDS[0]: "AGUI A11Y Workspace",
    SYNTHETIC_TENANT_IDS[1]: "AGUI A11Y Secondary Workspace",
}
SYNTHETIC_DOCUMENT_ID = "a11y-synthetic-document"
SYNTHETIC_DOCUMENT_TITLE = "AGUI A11Y Synthetic Agreement"
SAFE_TERMINAL_CODE = "FINAL_REPORT_MISSING"
SAFE_TERMINAL_EXPLANATION = (
    "This run stopped with FINAL_REPORT_MISSING. It will not be retried automatically."
)
_HASHED_ASSET = re.compile(r"-[A-Za-z0-9_-]{8,}\.")
_CONSOLE_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; img-src 'self'; font-src 'self'; "
    "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)

SCENARIO_PLAN = "plan"
SCENARIO_REVIEW = "review"
SCENARIO_CLARIFICATION = "clarification"
SCENARIO_OCR = "ocr"
SCENARIO_LATE_EVENT = "late_event"
SCENARIO_UNKNOWN_EVENT = "unknown_event"
SCENARIO_RETRY = "retry"
SCENARIO_ERROR = "error"
SCENARIO_DECISION_ERROR = "decision_error"
DECISION_SUBMISSION_ERROR_MESSAGE = "Decision submission was refused by the server."
DECISION_SUBMISSION_ERROR_CODE = "DECISION_REFUSED"
_SCENARIO_TOKENS = (
    ("A11YDECISIONERROR", SCENARIO_DECISION_ERROR),
    ("A11YERROR", SCENARIO_ERROR),
    ("A11YOCR", SCENARIO_OCR),
    ("A11YCLARIFICATION", SCENARIO_CLARIFICATION),
    ("A11YLATEEVENT", SCENARIO_LATE_EVENT),
    ("A11YUNKNOWN", SCENARIO_UNKNOWN_EVENT),
    ("A11YRETRY", SCENARIO_RETRY),
    ("A11YREVIEW", SCENARIO_REVIEW),
    ("A11YPLAN", SCENARIO_PLAN),
)
_SSE_DELAY = 0.12
# A resumed phase deliberately stays in the "starting" state long enough for
# assistive technology to read both the pending-decision announcement and the
# progress status before the next phase replaces them.
_PHASE_LEAD_DELAY = 4.0


type EventSpec = tuple[dict[str, Any], float]


def scenario_from_body(body: dict[str, Any]) -> str:
    """Select a deterministic scenario from the console's run request."""
    text = json.dumps(body)
    for token, scenario in _SCENARIO_TOKENS:
        if token in text:
            return scenario
    return SCENARIO_PLAN


def _envelope(data: object) -> dict[str, object]:
    return {"success": True, "data": data}


def _error(message: str, code: str) -> dict[str, object]:
    return {"success": False, "error": {"message": message, "code": code}}


def _agui(event_type: str, **fields: object) -> dict[str, Any]:
    return {"type": event_type, **fields}


def _plan_interrupt() -> dict[str, Any]:
    return {
        "id": "a11y-plan-interrupt",
        "reason": "plan_approval",
        "message": "Review the deterministic synthetic plan before it runs.",
        "responseSchema": {
            "anyOf": [
                {
                    "type": "object",
                    "required": ["action"],
                    "properties": {"action": {"enum": ["approve", "reject"]}},
                },
                {
                    "type": "object",
                    "required": ["action", "modified_plan"],
                    "properties": {
                        "action": {"const": "modify"},
                        "modified_plan": {"type": "array", "minItems": 1},
                    },
                },
            ]
        },
        "metadata": {
            "decisionContext": {
                "type": "plan_approval",
                "planId": "a11y-plan-1",
                "version": 1,
                "editableFields": ["action", "description"],
                "steps": [
                    {
                        "stepId": "a11y-step-1",
                        "action": "summarize",
                        "description": "Summarize the synthetic authorized record",
                        "inputKeys": [],
                        "dependsOn": [],
                    },
                    {
                        "stepId": "a11y-step-2",
                        "action": "extract_clauses",
                        "description": "Extract synthetic notice clauses",
                        "inputKeys": [],
                        "dependsOn": ["a11y-step-1"],
                    },
                ],
            }
        },
    }


def _review_interrupt() -> dict[str, Any]:
    return {
        "id": "a11y-review-interrupt",
        "reason": "human_review_required",
        "message": "Review the synthetic high-risk finding and record any override.",
        "responseSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {"action": {"enum": ["approve", "reject"]}},
        },
        "metadata": {
            "decisionContext": {
                "type": "human_review_required",
                "findings": [
                    {
                        "findingId": "a11y-finding-1",
                        "category": "risk",
                        "clauseId": "clause-a11y-1",
                        "originalLabel": "high",
                        "supportStatus": "supported",
                        "evidenceHandles": [{"evidenceId": "a11y-evidence-handle-1"}],
                        "allowedOverrideOutcomes": ["medium", "low"],
                        "reasonRequired": True,
                        "reasonMinLength": 1,
                        "reasonMaxLength": 200,
                    }
                ],
            }
        },
    }


def _clarification_interrupt(index: int = 1) -> dict[str, Any]:
    question = f"Which date range should synthetic review prompt {index} cover?"
    return {
        "id": f"a11y-clarification-interrupt-{index}",
        "reason": "clarification_needed",
        "message": question,
        "responseSchema": {
            "type": "object",
            "required": ["feedback"],
            "properties": {"feedback": {"type": "string", "maxLength": 4096}},
        },
        "metadata": {
            "ui": "clarification",
            "decisionContext": {
                "type": "clarification_needed",
                "question": question,
                "responseMaxLength": 4096,
            },
        },
    }


def _ocr_interrupt() -> dict[str, Any]:
    return {
        "id": "a11y-ocr-interrupt",
        "reason": "ocr_reupload",
        "message": "The synthetic scan needs a clearer source document.",
        "responseSchema": {"type": "object"},
        "metadata": {
            "ui": "ocr_reupload",
            "decisionContext": {
                "type": "ocr_reupload",
                "operation": "replace_document_source",
                "destination": None,
            },
        },
    }


def _run_finish_interrupt(interrupt: dict[str, Any], **header: object) -> dict[str, Any]:
    return _agui(
        "RUN_FINISHED",
        outcome={"type": "interrupt", "interrupts": [interrupt]},
        **header,
    )


def run_events(*, scenario: str, phase: int, thread_id: str, run_id: str) -> list[EventSpec]:
    """Return ordered, timed AG-UI events for one deterministic run phase."""
    header = {"threadId": thread_id, "runId": run_id}
    lead: list[EventSpec] = [(_agui("__DELAY__"), _PHASE_LEAD_DELAY)] if phase > 0 else []
    common = [
        (_agui("RUN_STARTED", **header), 0.0),
        (
            _agui(
                "STATE_SNAPSHOT",
                snapshot={"status": "running", "plan": [], "step": 1},
                **header,
            ),
            _SSE_DELAY,
        ),
        (
            _agui(
                "ACTIVITY_SNAPSHOT",
                messageId=run_id,
                activityType="agent_saul",
                content={"active": {}, "completed": []},
            ),
            _SSE_DELAY,
        ),
        (
            _agui("STEP_STARTED", stepName="gateway", stepId="gateway"),
            _SSE_DELAY,
        ),
        (
            _agui("STEP_FINISHED", stepName="gateway", stepId="gateway"),
            _SSE_DELAY,
        ),
    ]
    text = (
        _agui("TEXT_MESSAGE_START", messageId=f"msg-{run_id}", role="assistant"),
        _SSE_DELAY,
    )
    chunks = [
        (_agui("TEXT_MESSAGE_CONTENT", messageId=f"msg-{run_id}", delta=delta), _SSE_DELAY)
        for delta in (
            "Synthetic accessibility evidence. ",
            "The notice period is thirty days in this fixture. ",
        )
    ]
    end = (_agui("TEXT_MESSAGE_END", messageId=f"msg-{run_id}"), _SSE_DELAY)

    if scenario == SCENARIO_ERROR:
        return [
            *lead,
            *common,
            text,
            *chunks[:1],
            end,
            (
                _agui(
                    "RUN_ERROR",
                    code=SAFE_TERMINAL_CODE,
                    message="The Agent Saul run could not continue.",
                    **header,
                ),
                _SSE_DELAY,
            ),
        ]
    if scenario == SCENARIO_RETRY and phase == 0:
        # End without a terminal frame so the client sees a retryable stream
        # drop and offers a same-thread resume.
        return [*lead, *common, text, *chunks, (_agui("__DROP__"), 0.0)]
    if scenario in {SCENARIO_PLAN, SCENARIO_DECISION_ERROR} and phase == 0:
        return [
            *lead,
            *common,
            text,
            *chunks,
            end,
            (_run_finish_interrupt(_plan_interrupt(), **header), 0.0),
        ]
    if scenario == SCENARIO_CLARIFICATION and phase == 0:
        return [
            *lead,
            *common,
            text,
            *chunks,
            end,
            (
                _agui(
                    "RUN_FINISHED",
                    outcome={
                        "type": "interrupt",
                        "interrupts": [_clarification_interrupt(index) for index in (1, 2, 3)],
                    },
                    **header,
                ),
                0.0,
            ),
        ]
    if scenario == SCENARIO_OCR and phase == 0:
        return [
            *lead,
            *common,
            text,
            *chunks,
            end,
            (_run_finish_interrupt(_ocr_interrupt(), **header), 0.0),
        ]
    if scenario in {SCENARIO_PLAN, SCENARIO_REVIEW} and phase == 1:
        if scenario == SCENARIO_PLAN:
            return [
                *lead,
                *common,
                text,
                *chunks,
                end,
                (_run_finish_interrupt(_review_interrupt(), **header), 0.0),
            ]
        return [
            *lead,
            *common,
            text,
            *chunks,
            end,
            (
                _agui(
                    "RUN_FINISHED",
                    outcome={"type": "success"},
                    **header,
                ),
                0.0,
            ),
        ]
    if scenario == SCENARIO_REVIEW and phase == 0:
        return [
            *lead,
            *common,
            text,
            *chunks,
            end,
            (_run_finish_interrupt(_review_interrupt(), **header), 0.0),
        ]
    if scenario == SCENARIO_UNKNOWN_EVENT and phase == 0:
        return [
            *lead,
            *common,
            (_agui("FUTURE_GRAPH_NODE", nodeName="credentialed_secret_node", **header), _SSE_DELAY),
            (
                _agui(
                    "STEP_STARTED",
                    stepName="credentialed_secret_node",
                    stepId="unknown",
                    threadId="stale-thread",
                    runId="stale-run",
                ),
                _SSE_DELAY,
            ),
            text,
            *chunks,
            end,
            (_agui("RUN_FINISHED", outcome={"type": "success"}, **header), 0.0),
        ]
    if scenario == SCENARIO_LATE_EVENT and phase == 0:
        return [
            *lead,
            *common,
            text,
            *chunks,
            end,
            (_agui("RUN_FINISHED", outcome={"type": "success"}, **header), 0.0),
            (_agui("RUN_FINISHED", outcome={"type": "success"}, **header), _SSE_DELAY),
            (
                _agui(
                    "TEXT_MESSAGE_CONTENT",
                    messageId=f"msg-{run_id}",
                    delta="LATE_EVENT_MUST_NOT_APPEAR",
                    **header,
                ),
                _SSE_DELAY,
            ),
        ]
    return [
        *lead,
        *common,
        text,
        *chunks,
        end,
        (_agui("RUN_FINISHED", outcome={"type": "success"}, **header), 0.0),
    ]


class A11yContract:
    """In-memory, dependency-free state for one acceptance run."""

    def __init__(self) -> None:
        self.offline = False
        self.phases: dict[str, int] = {}
        self.requests: list[dict[str, Any]] = []
        self.thread_sequence = 0
        self.interrupt_kind: str | None = None

    def next_thread_id(self) -> str:
        self.thread_sequence += 1
        return f"a11y-thread-{self.thread_sequence}"

    def next_phase(self, thread_id: str) -> int:
        phase = self.phases.get(thread_id, 0)
        self.phases[thread_id] = phase + 1
        return phase


def build_app(  # noqa: PLR0915 — flat contract routes stay together for review
    *, console_dist: Path = DEFAULT_CONSOLE_DIST, state: A11yContract | None = None
) -> Starlette:
    """Build the standalone Starlette contract application."""
    contract = state or A11yContract()
    dist = Path(console_dist)

    async def session(request: Request) -> Response:  # noqa: ARG001 — ASGI signature
        cookie = f"{BRIDGE_COOKIE_NAME}={SYNTHETIC_TOKEN}; Path=/; HttpOnly; Secure; SameSite=Lax"
        return Response(
            status_code=204,
            headers={
                "set-cookie": cookie,
                "cache-control": "no-store",
                "referrer-policy": "no-referrer",
            },
        )

    async def control(request: Request) -> Response:
        body = json.loads(await request.body() or b"{}")
        if isinstance(body, dict) and isinstance(body.get("offline"), bool):
            contract.offline = bool(body["offline"])
        interrupt_kind = body.get("interrupt_kind") if isinstance(body, dict) else None
        if interrupt_kind in {
            "clarification_needed",
            "ocr_reupload",
            "human_review_required",
            "resolved",
        }:
            contract.interrupt_kind = None if interrupt_kind == "resolved" else interrupt_kind
        return JSONResponse(
            {"offline": contract.offline, "interrupt_kind": contract.interrupt_kind}
        )

    async def bridge_page(request: Request) -> Response:  # noqa: ARG001 — ASGI signature
        html = (
            "<!doctype html><title>AGUI A11Y session bridge</title>"
            "<script>"
            f"fetch('{SESSION_PATH}',{{credentials:'include'}})"
            ".then(()=>location.replace('/console/'))"
            ".catch(()=>location.replace('/console/'))"
            "</script>"
        )
        return Response(html, media_type="text/html", headers={"cache-control": "no-store"})

    async def health(request: Request) -> Response:  # noqa: ARG001 — ASGI signature
        return JSONResponse({"status": "ok", "offline": contract.offline})

    async def requests_log(request: Request) -> Response:  # noqa: ARG001 — ASGI signature
        return JSONResponse(
            {
                "requests": [
                    {
                        "kind": item.get("kind"),
                        "scenario": scenario_from_body(item.get("body", {}))
                        if item.get("kind") == "run"
                        else None,
                        "event_types": item.get("event_types", []),
                        "late_event_sent": item.get("late_event_sent", False),
                    }
                    for item in contract.requests
                ]
            }
        )

    def authorized(request: Request) -> bool:
        return request.cookies.get(BRIDGE_COOKIE_NAME) == SYNTHETIC_TOKEN

    async def bootstrap(request: Request) -> Response:
        if request.headers.get("x-agent-console") != "1":
            return JSONResponse(_error("Console is disabled", "CONSOLE_DISABLED"), 404)
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        return JSONResponse(
            _envelope(
                {
                    "identity_epoch": "a11y-epoch-1",
                    "new_reviews_available": True,
                }
            )
        )

    async def identity(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        return JSONResponse(
            _envelope(
                {
                    "id": SYNTHETIC_USER_ID,
                    "role": "reviewer",
                    "email": "reviewer@example.invalid",
                    "full_name": "Synthetic Reviewer",
                }
            )
        )

    async def tenants(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        options = [
            {
                "tenantId": tenant_id,
                "displayName": TENANT_DISPLAY_NAMES[tenant_id],
                "canManageCorpus": True,
            }
            for tenant_id in SYNTHETIC_TENANT_IDS
        ]
        return JSONResponse(_envelope({"tenants": options}))

    async def document_status(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        return JSONResponse(
            _envelope(
                {
                    "doc_id": request.path_params["document_id"],
                    "title": SYNTHETIC_DOCUMENT_TITLE,
                    "status": "completed",
                    "warning_count": 0,
                }
            )
        )

    async def preflight(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        body = json.loads(await request.body() or b"{}")
        contract.requests.append({"kind": "preflight", "body": body})
        return JSONResponse(
            _envelope(
                {
                    "thread_id": contract.next_thread_id(),
                    "ws_url": "wss://localhost/agent-saul/ws",
                    "allowed_doc_ids": body.get("allowed_doc_ids", []),
                    "primary_doc_id": body.get("primary_doc_id", ""),
                }
            )
        )

    async def sessions(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        if contract.offline:
            return JSONResponse(_error("Session history is unavailable.", "HISTORY_OFFLINE"), 503)
        cursor = request.query_params.get("cursor")
        rows = [
            {
                "sessionId": "a11y-session-1",
                "documentScope": [SYNTHETIC_DOCUMENT_ID],
                "status": "active",
                "updatedAt": "2026-11-30T00:00:00Z",
                "attentionRequired": True,
                "interruptReason": "plan_approval",
            },
            {
                "sessionId": "a11y-session-2",
                "documentScope": [SYNTHETIC_DOCUMENT_ID],
                "status": "completed",
                "updatedAt": "2026-11-29T00:00:00Z",
                "attentionRequired": False,
                "interruptReason": None,
            },
        ]
        page = {"sessions": rows if not cursor else rows[1:], "nextCursor": None, "hasMore": False}
        return JSONResponse(_envelope(page))

    async def transcript(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        rows = [
            {
                "row_id": 1,
                "turn_seq": 1,
                "ordinal": 1,
                "kind": "message",
                "role": "user",
                "content": "Synthetic history question",
                "redacted": False,
                "created_at": "2026-11-30T00:00:00Z",
            },
            {
                "row_id": 2,
                "turn_seq": 2,
                "ordinal": 2,
                "kind": "message",
                "role": "assistant",
                "content": None,
                "redacted": True,
                "created_at": "2026-11-30T00:00:01Z",
            },
        ]
        return JSONResponse(_envelope({"rows": rows, "nextCursor": None, "hasMore": False}))

    async def report(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        return JSONResponse(
            _envelope(
                {
                    "status": "unavailable",
                    "findingsReviewed": {"status": "unavailable"},
                    "reportFinalized": "unavailable",
                    "reportVersion": None,
                    "report": None,
                }
            )
        )

    async def interrupts(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        interrupts_for_session = (
            [_ocr_interrupt()]
            if contract.interrupt_kind == "ocr_reupload"
            else [_clarification_interrupt(index) for index in (1, 2, 3)]
            if contract.interrupt_kind == "clarification_needed"
            else [_review_interrupt()]
            if contract.interrupt_kind == "human_review_required"
            else []
        )
        return JSONResponse(
            _envelope({"interrupts": interrupts_for_session, "primaryDocument": None})
        )

    async def evidence(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        evidence_id = request.path_params["evidence_id"]
        return JSONResponse(
            _envelope(
                {
                    "status": "ok",
                    "evidencePolicy": "mechanically_verified",
                    "coverage": {
                        "documents_requested": 1,
                        "documents_ready": 1,
                        "documents_with_warnings": 0,
                        "documents_failed": 0,
                        "documents_not_ready": 0,
                        "graph_indexed_documents": 0,
                        "graph_unavailable_documents": 1,
                    },
                    "retryable": False,
                    "message": None,
                    "items": [
                        {
                            "evidenceId": evidence_id,
                            "documentId": SYNTHETIC_DOCUMENT_ID,
                            "documentVersion": 1,
                            "pipelineVersion": None,
                            "pageNo": 1,
                            "contractIndex": None,
                            "graphIndexed": False,
                            "graphIndexedAt": None,
                            "documentTitle": SYNTHETIC_DOCUMENT_TITLE,
                            "excerpt": "Synthetic excerpt for browser presentation acceptance.",
                            "excerptTruncated": False,
                            "preamble": "Synthetic source page 1",
                        }
                    ],
                }
            )
        )

    async def export(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        row = {
            "type": "transcript_row",
            "row_id": 1,
            "turn_seq": 1,
            "ordinal": 1,
            "kind": "message",
            "role": "assistant",
            "content": "Synthetic transcript export.",
        }
        return Response(
            json.dumps(row, separators=(",", ":")) + "\n",
            media_type="application/x-ndjson",
            headers={"cache-control": "no-store"},
        )

    async def runs(request: Request) -> Response:
        if not authorized(request):
            return JSONResponse(_error("Sign in required", "UNAUTHORIZED"), 401)
        body = json.loads(await request.body() or b"{}")
        contract.requests.append({"kind": "run", "body": body})
        if request.headers.get("x-agent-console") != "1":
            return JSONResponse(_error("Console is disabled", "CONSOLE_DISABLED"), 404)
        thread_id = str(body.get("threadId") or body.get("thread_id") or "a11y-thread-1")
        run_id = str(body.get("runId") or body.get("run_id") or "a11y-run-1")
        scenario = scenario_from_body(body)
        contract.interrupt_kind = (
            "clarification_needed"
            if scenario == SCENARIO_CLARIFICATION
            else "ocr_reupload"
            if scenario == SCENARIO_OCR
            else "human_review_required"
            if scenario == SCENARIO_REVIEW
            else "clarification_needed"
            if scenario in {SCENARIO_PLAN, SCENARIO_DECISION_ERROR}
            else None
        )
        phase = contract.next_phase(thread_id)
        if scenario == SCENARIO_DECISION_ERROR and phase > 0:
            return JSONResponse(
                _error(DECISION_SUBMISSION_ERROR_MESSAGE, DECISION_SUBMISSION_ERROR_CODE), 409
            )
        events = run_events(scenario=scenario, phase=phase, thread_id=thread_id, run_id=run_id)
        contract.requests[-1]["event_types"] = [event.get("type") for event, _ in events]
        contract.requests[-1]["late_event_sent"] = any(
            event.get("delta") == "LATE_EVENT_MUST_NOT_APPEAR" for event, _ in events
        )

        async def stream() -> AsyncIterator[bytes]:
            for event, delay in events:
                if delay:
                    await asyncio.sleep(delay)
                if event.get("type") == "__DELAY__":
                    continue
                if event.get("type") == "__DROP__":
                    # An unterminated frame is a transport-level drop, which the
                    # console treats as a retryable stream failure.
                    yield b'data: {"type":"TEXT_MESSAGE_CONTENT","messageId":"drop","delta":'
                    return
                yield f"data: {json.dumps(event, separators=(',', ':'))}\n\n".encode()

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def console(request: Request) -> Response:
        path = request.path_params.get("path", "")
        candidate = (dist / path).resolve()
        if candidate.is_file() and dist.resolve() in candidate.parents:  # noqa: ASYNC240 — local harness static serving
            content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
            cache_control = (
                "public, max-age=31536000, immutable"
                if _HASHED_ASSET.search(candidate.name)
                else "no-cache, no-store, must-revalidate"
            )
            return FileResponse(
                candidate,
                media_type=content_type,
                headers={
                    "Content-Security-Policy": _CONSOLE_CSP,
                    "Cache-Control": cache_control,
                },
            )
        index = dist / "index.html"
        if not index.is_file():
            return JSONResponse(_error("Console build is missing", "CONSOLE_BUILD_MISSING"), 503)
        return FileResponse(
            index,
            media_type="text/html",
            headers={
                "Content-Security-Policy": _CONSOLE_CSP,
                "Cache-Control": "no-cache, no-store, must-revalidate",
            },
        )

    routes = [
        Route(SESSION_PATH, session, methods=["GET"]),
        Route("/__a11y/bridge", bridge_page, methods=["GET"]),
        Route(CONTROL_PATH, control, methods=["POST"]),
        Route(HEALTH_PATH, health, methods=["GET"]),
        Route("/__a11y/requests", requests_log, methods=["GET"]),
        Route("/console", console, methods=["GET"]),
        Route("/console/{path:path}", console, methods=["GET"]),
        Route("/api/v2/agent-saul/agui/bootstrap", bootstrap, methods=["GET"]),
        Route("/api/v2/auth/me", identity, methods=["GET"]),
        Route("/api/v2/auth/tenants", tenants, methods=["GET"]),
        Route("/api/v2/documents/{document_id}/status", document_status, methods=["GET"]),
        Route("/api/v2/agent-saul/sessions", preflight, methods=["POST"]),
        Route("/api/v2/agent-saul/sessions", sessions, methods=["GET"]),
        Route("/api/v2/agent-saul/sessions/{session_id}/transcript", transcript, methods=["GET"]),
        Route("/api/v2/agent-saul/sessions/{session_id}/report", report, methods=["GET"]),
        Route("/api/v2/agent-saul/sessions/{session_id}/export", export, methods=["GET"]),
        Route(
            "/api/v2/agent-saul/sessions/{session_id}/evidence/{evidence_id}",
            evidence,
            methods=["GET"],
        ),
        Route(
            "/api/v2/agent-saul/agui/sessions/{session_id}/interrupts", interrupts, methods=["GET"]
        ),
        Route("/api/v2/agent-saul/agui/runs", runs, methods=["POST"]),
    ]
    return Starlette(routes=routes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=HTTP_HOST)
    parser.add_argument("--port", type=int, default=HTTP_PORT)
    parser.add_argument("--console-dist", type=Path, default=DEFAULT_CONSOLE_DIST)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        message = "refused: accessibility harness must bind to loopback"
        raise SystemExit(message)

    uvicorn.run(
        build_app(console_dist=args.console_dist),
        host=args.host,
        port=args.port,
        access_log=False,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
