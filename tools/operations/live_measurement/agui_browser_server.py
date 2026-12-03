"""Run the authenticated local console with a deterministic Agent Saul graph.

The wrapper leaves authentication, document authorization, transcript storage,
LangGraph checkpoints, Redis leases, and the production AG-UI SSE router intact.
Only the in-memory graph is replaced, and only in this guarded local process.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, override  # noqa: TC003 — runtime cast sentinel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from fastapi import FastAPI
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import ChatGenerationChunk, ChatResult

_DEFAULT_MANIFEST = Path(tempfile.gettempdir()) / "agui_browser_fixture_manifest.json"
_BRIDGE_SESSION_PATH = "/__acceptance/session"
_BRIDGE_TRACK_PATH = "/__acceptance/track"
_SESSION_CREATE_PATH = "/api/v2/agent-saul/sessions"
_AGUI_RUN_PATH = "/api/v2/agent-saul/agui/runs"


def _guard(environment: str, acknowledged: bool) -> None:
    if environment not in {"development", "test"}:
        msg = "refused: ENVIRONMENT must be development or test"
        raise SystemExit(msg)
    if not acknowledged:
        msg = "refused: pass --i-understand-dev-only explicitly"
        raise SystemExit(msg)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i-understand-dev-only", action="store_true")
    parser.add_argument("--manifest", type=Path, default=_DEFAULT_MANIFEST)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    return parser.parse_args()


def _build_acceptance_graph(checkpointer: Any, redis: Any) -> Any:  # noqa: PLR0915 — guarded deterministic graph composition
    from langchain_core.language_models.chat_models import (  # noqa: PLC0415 — import after guard
        BaseChatModel,
    )
    from langchain_core.messages import (  # noqa: PLC0415 — import after guard
        AIMessage,
        AIMessageChunk,
    )
    from langchain_core.outputs import (  # noqa: PLC0415 — import after guard
        ChatGeneration,
        ChatGenerationChunk,
        ChatResult,
    )
    from langgraph.graph import END, START, StateGraph  # noqa: PLC0415 — import after guard
    from langgraph.types import interrupt  # noqa: PLC0415 — import after guard
    from pydantic import ConfigDict  # noqa: PLC0415 — import after guard

    from app.features.agent_saul.application.thread_lock import (  # noqa: PLC0415 — import after guard
        lock_key,
    )
    from app.features.agent_saul.domain.state import (  # noqa: PLC0415 — import after guard
        Citation,
        FinalReport,
    )
    from app.features.agent_saul.graph.state import (  # noqa: PLC0415 — import after guard
        LegalAgentState,
    )

    class AcceptanceChatModel(BaseChatModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        tokens: tuple[str, ...] = ("Synthetic ", "acceptance ", "response.")
        delay_per_token: float = 0.0

        @property
        @override
        def _llm_type(self) -> str:
            return "guarded_agui_acceptance_model"

        @override
        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> ChatResult:
            _ = messages, stop, run_manager, kwargs
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="".join(self.tokens)))]
            )

        @override
        def _stream(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> Iterator[ChatGenerationChunk]:
            _ = messages, stop, run_manager, kwargs
            for index, token in enumerate(self.tokens):
                if self.delay_per_token:
                    time.sleep(self.delay_per_token)
                yield ChatGenerationChunk(
                    message=AIMessageChunk(content=token, id=f"acceptance-{index}")
                )

    attempts: dict[str, int] = {}
    base_plan = [
        {
            "step_id": "acceptance-step-1",
            "action": "summarize",
            "description": "Summarize the authorized synthetic evidence",
            "input_keys": [],
            "depends_on": [],
        }
    ]

    async def gateway(state: dict[str, Any]) -> dict[str, Any]:
        thread_id = str(state.get("thread_id", ""))
        query = str(state.get("user_query", "")).lower()
        selected_plan = [dict(step) for step in base_plan]

        if "retryable recovery" in query:
            attempts[thread_id] = attempts.get(thread_id, 0) + 1
            if attempts[thread_id] == 1:
                # The browser drops this first response after RUN_STARTED. When
                # the console resumes the same thread, the in-process attempt
                # gate lets it complete without a model or external provider.
                model = AcceptanceChatModel(
                    tokens=tuple(f"waiting-{index:02d} " for index in range(40)),
                    delay_per_token=0.3,
                )
                await _collect_tokens(model, "synthetic retryable response")

        if "controlled terminal" in query:
            model = AcceptanceChatModel(
                tokens=("Synthetic stream started. ", "A guarded lease fault follows. "),
                delay_per_token=0.2,
            )
            await _collect_tokens(model, "synthetic controlled terminal response")
            await redis.delete(lock_key(thread_id))
            await asyncio.sleep(25)
            return {}

        if "cancel resume" not in query and "retryable recovery" not in query:
            approval = interrupt(
                {
                    "type": "plan_approval",
                    "message": "Review the deterministic synthetic plan before it runs.",
                    "plan": selected_plan,
                }
            )
            if isinstance(approval, dict) and approval.get("action") == "modify":
                selected_plan = approval.get("modified_plan")
                if not isinstance(selected_plan, list):
                    selected_plan = [dict(step) for step in base_plan]

        return {"plan": selected_plan, "plan_approved": True}

    async def analyze(state: dict[str, Any]) -> dict[str, Any]:
        query = str(state.get("user_query", "")).lower()
        if "retryable recovery" in query and attempts.get(str(state.get("thread_id"))) == 1:
            return {}

        if "cancel resume" in query:
            tokens = tuple(
                f"Synthetic cancellable stream token {index:02d}. " for index in range(60)
            )
            model = AcceptanceChatModel(tokens=tokens, delay_per_token=0.2)
        elif "adversarial" in query:
            model = AcceptanceChatModel(
                tokens=(
                    "Synthetic markdown safety fixture. ",
                    "<img src=x onerror=alert(1)> ",
                    "[unsafe](javascript:alert(1)) ",
                    "[safe](https://example.invalid/evidence)",
                )
            )
        else:
            model = AcceptanceChatModel(
                tokens=(
                    "Synthetic evidence for SYN-01. ",
                    "The court may allow a further thirty days after the three-month period, "
                    "but not thereafter.",
                )
            )
        content = await _collect_tokens(model, "synthetic acceptance analysis")
        evidence_id = str(state.get("doc_id", "synthetic-document"))
        risk = {
            "findings": [
                {
                    "risk_id": "acceptance-risk-1",
                    "label": "high",
                    "clause_id": "1",
                    "support_status": "supported",
                    "evidence_refs": [{"evidence_id": evidence_id}],
                }
            ]
        }
        return {"messages": [AIMessage(content=content)], "risk_analysis": risk}

    async def human_review(state: dict[str, Any]) -> dict[str, Any]:
        query = str(state.get("user_query", "")).lower()
        if "cancel resume" in query or "retryable recovery" in query:
            return {"status": "completed"}
        decision = interrupt(
            {
                "type": "human_review_required",
                "message": "Review the synthetic high-risk finding and record any override.",
            }
        )
        return {"human_review": decision, "status": "completed"}

    async def finish(state: dict[str, Any]) -> dict[str, Any]:
        document_id = state["doc_id"]
        summary = (
            "SYN-01 permits a further thirty days after the three-month period, but not thereafter."
        )
        return {
            "final_report": FinalReport(
                document_id=document_id,
                summary=summary,
                risk_findings=[],
                compliance_findings=[],
                human_overrides=[],
                suggested_actions=[],
                citations=[
                    Citation(claim=summary, source="SYN-01", evidence_id=document_id, confidence=1)
                ],
            ),
        }

    async def _collect_tokens(model: AcceptanceChatModel, prompt: str) -> str:
        chunks = [chunk async for chunk in model.astream(prompt)]
        return "".join(str(chunk.content) for chunk in chunks)

    builder = StateGraph(cast("Any", LegalAgentState))
    builder.add_node("gateway", gateway)
    builder.add_node("risk_analysis", analyze)
    builder.add_node("human_review", human_review)
    builder.add_node("finalization", finish)
    builder.add_edge(START, "gateway")
    builder.add_edge("gateway", "risk_analysis")
    builder.add_edge("risk_analysis", "human_review")
    builder.add_edge("human_review", "finalization")
    builder.add_edge("finalization", END)
    return builder.compile(checkpointer=checkpointer)


class _BrowserAcceptanceBridge:
    def __init__(self, application: Any, manifest_path: Path) -> None:
        self._application = application
        self._manifest_path = manifest_path
        self._tracking_lock = asyncio.Lock()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self._application(scope, receive, send)
            return
        path = scope.get("path")
        method = scope.get("method")
        if path == _BRIDGE_SESSION_PATH and method == "GET":
            await self._set_browser_session(send)
            return
        if path == _BRIDGE_TRACK_PATH and method == "POST":
            await self._track_run(receive, send)
            return
        if path == _SESSION_CREATE_PATH and method == "POST":
            await self._track_created_session(scope, receive, send)
            return
        if path == _AGUI_RUN_PATH and method == "POST":
            await self._track_and_forward_run(scope, receive, send)
            return
        await self._application(scope, receive, send)

    async def _track_created_session(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        messages: list[dict[str, Any]] = []

        async def capture(message: dict[str, Any]) -> None:
            messages.append(message)

        await self._application(scope, receive, capture)
        status = next(
            (
                message.get("status", 0)
                for message in messages
                if message["type"] == "http.response.start"
            ),
            0,
        )
        body = b"".join(
            message.get("body", b"")
            for message in messages
            if message["type"] == "http.response.body"
        )
        if 200 <= status < 300 and len(body) <= 65536:
            try:
                payload = json.loads(body)
            except (UnicodeDecodeError, ValueError):
                payload = None
            thread_ids = self._thread_ids(payload)
            if len(thread_ids) == 1:
                from tools.operations.live_measurement.agui_browser_fixtures import (  # noqa: PLC0415 — guarded bridge path
                    _record_application_session,
                )

                async with self._tracking_lock:
                    _record_application_session(self._manifest_path, thread_ids[0])
        for message in messages:
            await send(message)

    @staticmethod
    def _thread_ids(value: Any) -> list[str]:
        if isinstance(value, dict):
            found = [
                value["thread_id"]
                for key in ("thread_id", "threadId")
                if isinstance(value.get(key), str)
            ]
            for child in value.values():
                found.extend(_BrowserAcceptanceBridge._thread_ids(child))
            return list(dict.fromkeys(found))
        if isinstance(value, list):
            return [
                thread_id
                for child in value
                for thread_id in _BrowserAcceptanceBridge._thread_ids(child)
            ]
        return []

    async def _track_and_forward_run(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            body.extend(message.get("body", b""))
            if len(body) > 1_048_576:
                await self._json(send, 413, {"status": "rejected"})
                return
            if not message.get("more_body", False):
                break
        try:
            payload = json.loads(body)
            thread_id = payload.get("threadId", payload.get("thread_id"))
            message_id = payload.get("runId", payload.get("message_id"))
        except (AttributeError, TypeError, ValueError):
            await self._json(send, 400, {"status": "rejected"})
            return
        if not isinstance(thread_id, str) or not isinstance(message_id, str):
            await self._json(send, 400, {"status": "rejected"})
            return
        from tools.operations.live_measurement.agui_browser_fixtures import (  # noqa: PLC0415 — bridge runs only after guard
            _record_browser_run,
        )

        try:
            async with self._tracking_lock:
                _record_browser_run(self._manifest_path, thread_id, message_id)
        except (ValueError, OSError):
            await self._json(send, 400, {"status": "rejected"})
            return

        replayed = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self._application(scope, replay_receive, send)

    @staticmethod
    async def _set_browser_session(send: Any) -> None:
        from tools.operations.live_measurement.testing_user import (  # noqa: PLC0415 — bridge runs only after guard
            ensure_test_session,
        )

        cookies = await ensure_test_session()
        access_token = cookies.get("access_token")
        if not access_token:
            body = b'{"status":"session_unavailable"}'
            await send(
                {
                    "type": "http.response.start",
                    "status": 503,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"cache-control", b"no-store"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return
        cookie = (
            "access_token=" + access_token + "; Path=/; HttpOnly; Secure; SameSite=Lax"
        ).encode("ascii")
        await send(
            {
                "type": "http.response.start",
                "status": 204,
                "headers": [
                    (b"set-cookie", cookie),
                    (b"cache-control", b"no-store"),
                    (b"referrer-policy", b"no-referrer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": b""})

    async def _track_run(self, receive: Any, send: Any) -> None:
        from tools.operations.live_measurement.agui_browser_fixtures import (  # noqa: PLC0415 — bridge runs only after guard
            _record_browser_run,
        )

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            body.extend(message.get("body", b""))
            if len(body) > 4096:
                await self._json(send, 413, {"status": "rejected"})
                return
            if not message.get("more_body", False):
                break
        try:
            payload = json.loads(body)
            thread_id = payload["thread_id"]
            message_id = payload["message_id"]
        except (KeyError, TypeError, ValueError):
            await self._json(send, 400, {"status": "rejected"})
            return
        if not isinstance(thread_id, str) or not isinstance(message_id, str):
            await self._json(send, 400, {"status": "rejected"})
            return
        try:
            async with self._tracking_lock:
                count = _record_browser_run(self._manifest_path, thread_id, message_id)
        except ValueError:
            await self._json(send, 400, {"status": "rejected"})
            return
        await self._json(send, 200, {"status": "tracked", "run_count": count})

    @staticmethod
    async def _json(send: Any, status_code: int, value: dict[str, object]) -> None:
        body = json.dumps(value, separators=(",", ":")).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"cache-control", b"no-store"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def main() -> None:
    args = _parse_args()
    _guard(os.environ.get("ENVIRONMENT", ""), args.i_understand_dev_only)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        msg = "refused: acceptance server must bind to loopback"
        raise SystemExit(msg)

    from dotenv import load_dotenv  # noqa: PLC0415 — import after environment guard

    load_dotenv(".env.development", override=False)

    from loguru import logger  # noqa: PLC0415 — import after environment guard

    from app.main import create_app  # noqa: PLC0415 — import after environment guard

    logger.remove()
    logger.disable("app")
    app: FastAPI = create_app()
    normal_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def acceptance_lifespan(target: FastAPI) -> AsyncIterator[None]:
        async with normal_lifespan(target):
            target.state.saul_graph = _build_acceptance_graph(
                target.state.langgraph_checkpointer,
                target.state.redis,
            )
            yield

    app.router.lifespan_context = acceptance_lifespan
    bridge = _BrowserAcceptanceBridge(app, args.manifest)

    import uvicorn  # noqa: PLC0415 — import after environment guard

    uvicorn.run(bridge, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
