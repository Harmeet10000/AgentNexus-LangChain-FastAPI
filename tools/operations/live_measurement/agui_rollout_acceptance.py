"""Bounded live acceptance harness for the Agent Saul AG-UI rollout.

The runner is deliberately opt-in. It creates one random PostgreSQL schema and
uses exact random Redis keys only; cleanup is in ``finally`` and the result is
safe JSON (no URLs, credentials, user content, or provider output).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import secrets
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from time import perf_counter, sleep
from typing import TYPE_CHECKING, cast, override
from uuid import uuid4

from dotenv import load_dotenv
from sqlalchemy import event, func, select
from sqlalchemy.dialects import postgresql

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any, NoReturn

    from langchain_core.messages import BaseMessage
    from redis.asyncio import Redis
    from sqlalchemy import Table


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i-understand-dev-only", action="store_true")
    parser.add_argument("--json", action="store_true", help="Emit a safe JSON summary")
    return parser.parse_args()


class SchemaBoundaryError(RuntimeError):
    """A safe, structural report for a generated-schema resolver mismatch."""

    def __init__(self, checks: dict[str, bool]) -> None:
        super().__init__("database connection did not resolve exclusively to generated schema")
        self.checks = checks


class AcceptanceStageTimeoutError(TimeoutError):
    """A bounded wait expired at a named acceptance-driver stage."""

    def __init__(self, stage: str, timeout_seconds: float) -> None:
        super().__init__()
        self.stage = stage
        self.timeout_seconds = timeout_seconds


def _progress(stage: str) -> None:
    """Emit bounded driver progress without contaminating the JSON stdout artifact."""
    print(  # noqa: T201 — progress is intentionally stderr-only
        json.dumps(
            {"utility": "agui_rollout_acceptance", "progress": stage},
            separators=(",", ":"),
        ),
        file=sys.stderr,
        flush=True,
    )


async def _wait_for_stage(awaitable: Any, *, stage: str, timeout_seconds: float) -> Any:
    """Bound a live-driver wait and retain the wait location in the safe report."""
    _progress(f"begin:{stage}")
    try:
        result = await asyncio.wait_for(awaitable, timeout=timeout_seconds)
    except TimeoutError as exc:
        _progress(f"timeout:{stage}")
        raise AcceptanceStageTimeoutError(stage, timeout_seconds) from exc
    _progress(f"done:{stage}")
    return result


def _guard(args: argparse.Namespace) -> None:
    environment = os.environ.get("ENVIRONMENT", "")
    if not args.i_understand_dev_only:
        refusal = "refused: pass --i-understand-dev-only explicitly"
        raise SystemExit(refusal)
    if environment not in {"development", "test"}:
        refusal = "refused: ENVIRONMENT must be development or test"
        raise SystemExit(refusal)


@dataclass
class Evidence:
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    scenarios: dict[str, dict[str, Any]] = field(default_factory=dict)
    cleanup: dict[str, bool] = field(default_factory=dict)

    def record(self, name: str, passed: bool, **facts: Any) -> None:
        self.checks[name] = {"passed": passed, **facts}

    def record_scenario(
        self,
        name: str,
        passed: bool,
        *,
        elapsed_ms: float,
        safe_hash: str | None,
        **facts: Any,
    ) -> None:
        self.scenarios[name] = {
            "passed": passed,
            "elapsed_ms": round(elapsed_ms, 3),
            "safe_hash": safe_hash,
            **facts,
        }


async def _assert_generated_schema(connection: Any, schema: str) -> None:
    """Fail closed unless this connection resolves unqualified saver names to our schema."""
    if re.fullmatch(r"agui_accept_[0-9a-f]{32}", schema) is None:
        message = "generated schema identifier failed validation"
        raise RuntimeError(message)
    query = "SELECT current_schema(), current_setting('search_path'), current_schemas(false)"
    if hasattr(connection, "exec_driver_sql"):
        result = await connection.exec_driver_sql(query)
        row = result.one_or_none()
    else:
        result = await connection.execute(query)
        row = await result.fetchone()
    if row is None:
        message = "database schema assertion returned no row"
        raise RuntimeError(message)
    if isinstance(row, Mapping):
        current_schema = row["current_schema"]
        search_path = row["current_setting"]
        resolved_schemas = row["current_schemas"]
    else:
        current_schema, search_path, resolved_schemas = row
    path_entries = [entry.strip().strip('"') for entry in str(search_path).split(",")]
    checks = {
        "current_schema_is_generated": current_schema == schema,
        "search_path_is_generated_only": path_entries == [schema],
        "resolved_schemas_are_generated_only": list(resolved_schemas) == [schema],
    }
    if not all(checks.values()):
        raise SchemaBoundaryError(checks)


async def _assert_checkpointer_pool_schema(checkpointer: Any, schema: str) -> None:
    """Verify a checked-out production saver connection before graph operations."""
    pool = getattr(checkpointer, "conn", None)
    connection_method = getattr(pool, "connection", None)
    if not callable(connection_method):
        _raise_acceptance_error("checkpointer does not expose its owned connection pool")
    async with connection_method() as connection:
        await _assert_generated_schema(connection, schema)


def _assert_orm_schema_compiles(models: tuple[type[Any], ...], schema: str) -> None:
    """Verify ORM table objects compile to explicit targets in the generated schema."""
    dialect = postgresql.dialect()
    preparer = dialect.identifier_preparer
    quoted_schema = preparer.quote(schema)
    for model in models:
        compiled = str(
            select(model).compile(
                dialect=dialect,
                schema_translate_map={None: schema},
                render_schema_translate=True,
            )
        )
        qualified_name = f"{quoted_schema}.{preparer.quote(model.__table__.name)}"
        from_clause = re.compile(rf"\bFROM\s+{re.escape(qualified_name)}(?:\s|$)", re.IGNORECASE)
        if from_clause.search(compiled) is None:
            message = "transcript ORM table did not compile to generated schema"
            raise RuntimeError(message)


def _raise_acceptance_error(message: str) -> NoReturn:
    """Raise from outside the resource-lifecycle try block."""
    raise RuntimeError(message)


def _safe_error_shape(error: Exception) -> list[dict[str, object]]:
    """Keep validation diagnostics structural; never serialize input/context values."""
    errors_method = getattr(error, "errors", None)
    if not callable(errors_method):
        return []
    try:
        entries = errors_method(include_input=False, include_context=False, include_url=False)
    except TypeError:
        return []
    if not isinstance(entries, list):
        return []
    return [
        {
            "type": entry.get("type"),
            "location": [str(part) for part in entry.get("loc", ())],
        }
        for entry in entries
        if isinstance(entry, dict)
    ]


def _safe_exception_tree(error: BaseException, *, depth: int = 0) -> dict[str, Any]:
    """Keep nested task-group failures useful without serializing messages."""
    result: dict[str, Any] = {"type": type(error).__name__}
    if isinstance(error, AcceptanceStageTimeoutError):
        result["stage"] = error.stage
        result["timeout_seconds"] = error.timeout_seconds
    if isinstance(error, BaseExceptionGroup) and depth < 4:
        result["children"] = [
            _safe_exception_tree(child, depth=depth + 1) for child in error.exceptions[:8]
        ]
    return result


def _metric_count(reader: Any, metric_name: str, attribute_name: str, value: str) -> int:
    data = reader.get_metrics_data()
    if data is None:
        return 0
    total = 0
    for resource_metrics in data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                if metric.name != metric_name:
                    continue
                for point in metric.data.data_points:
                    if point.attributes.get(attribute_name) == value:
                        total += int(point.value)
    return total


async def _run() -> int:  # noqa: PLR0912, PLR0914, PLR0915 — resource lifecycle is intentionally explicit
    # Guard before importing application settings or opening a client.
    args = _parse_args()
    _guard(args)
    load_dotenv(".env.development", override=False)

    # Application adapters log before this runner can classify an exception.
    # Keep their endpoint-derived diagnostics off the acceptance output; the
    # runner emits only its own allowlisted JSON summary.
    from loguru import (  # noqa: PLC0415 — defer app setup until after guard
        logger as application_logger,
    )

    application_logger.remove()
    application_logger.disable("app")

    from langchain_core.language_models.chat_models import (  # noqa: PLC0415 — defer app setup until after guard
        BaseChatModel,
    )
    from langchain_core.messages import (  # noqa: PLC0415 — defer app setup until after guard
        AIMessage,
        AIMessageChunk,
    )
    from langchain_core.outputs import (  # noqa: PLC0415 — defer app setup until after guard
        ChatGeneration,
        ChatGenerationChunk,
        ChatResult,
    )
    from langgraph.graph import END, StateGraph  # noqa: PLC0415 — defer app setup until after guard
    from langgraph.types import interrupt  # noqa: PLC0415 — defer app setup until after guard
    from opentelemetry import (  # noqa: PLC0415 — defer app telemetry setup until after guard
        metrics,
    )
    from opentelemetry.sdk.metrics import (  # noqa: PLC0415 — defer app telemetry setup until after guard
        MeterProvider,
    )
    from opentelemetry.sdk.metrics.export import (  # noqa: PLC0415 — local acceptance telemetry
        InMemoryMetricReader,
    )
    from psycopg import AsyncConnection, sql  # noqa: PLC0415 — defer app setup until after guard
    from psycopg.conninfo import make_conninfo  # noqa: PLC0415 — defer app setup until after guard
    from returns.result import Success  # noqa: PLC0415 — defer app setup until after guard
    from sqlalchemy.ext.asyncio import (  # noqa: PLC0415 — defer app setup until after guard
        async_sessionmaker,
        create_async_engine,
    )

    metric_reader = InMemoryMetricReader()
    metrics.set_meter_provider(MeterProvider(metric_readers=[metric_reader]))

    from app.features.agent_saul.adapters.inbound.agui.stream import (  # noqa: PLC0415 — defer app setup until after guard
        RunEventSourceResponse,
        SSERunSink,
    )
    from app.features.agent_saul.adapters.inbound.http.dependencies import (  # noqa: PLC0415 — defer app setup until after guard
        make_transcript_cancellation_uow_factory,
        make_transcript_repository_factory,
    )
    from app.features.agent_saul.adapters.outbound.postgres.models import (  # noqa: PLC0415 — defer app setup until after guard
        ChatMessage,
        ChatSession,
    )
    from app.features.agent_saul.application.dto import (  # noqa: PLC0415 — defer app setup until after guard
        ErrorEvent,
        ResumeCommand,
        StartSessionCommand,
    )
    from app.features.agent_saul.application.ports.document_source import (  # noqa: PLC0415 — defer app setup until after guard
        DocumentReadiness,
    )
    from app.features.agent_saul.application.ports.live_authorization import (  # noqa: PLC0415 — defer app setup until after guard
        LiveAuthorization,
    )
    from app.features.agent_saul.application.ports.sink import (  # noqa: PLC0415 — defer app setup until after guard
        RunConsumerOverflowError,
    )
    from app.features.agent_saul.application.projection.events import (  # noqa: PLC0415 — defer app setup until after guard
        StatePatch,
    )
    from app.features.agent_saul.application.runtime import (  # noqa: PLC0415 — defer app setup until after guard
        SaulThreadContext,
    )
    from app.features.agent_saul.application.service import (  # noqa: PLC0415 — defer app setup until after guard
        AgentSaulService,
    )
    from app.features.agent_saul.application.thread_lock import (  # noqa: PLC0415 — defer app setup until after guard
        ThreadLock,
        lock_key,
    )
    from app.features.agent_saul.domain.state import (  # noqa: PLC0415 — defer app setup until after guard
        Citation,
        FinalReport,
        WorkflowStatus,
    )
    from app.features.agent_saul.graph.state import (  # noqa: PLC0415 — defer app setup until after guard
        LegalAgentState,
    )
    from app.features.audit.adapters.outbound.postgres.models import (  # noqa: PLC0415 — defer app setup until after guard
        AuditLog,
    )
    from app.features.auth.domain.tenancy import (  # noqa: PLC0415 — defer app setup until after guard
        LegalRole,
    )
    from app.features.documents.adapters.outbound.postgres.models import (  # noqa: PLC0415 — defer app setup until after guard
        UnifiedChunk,
        UnifiedDocument,
    )
    from app.platform.config import (  # noqa: PLC0415 — defer app setup until after guard
        get_settings,
    )
    from app.platform.db.checkpointer import (  # noqa: PLC0415 — defer app setup until after guard
        setup_langgraph_checkpointer,
        teardown_langgraph_checkpointer,
    )
    from app.platform.db.postgres import (  # noqa: PLC0415 — defer app setup until after guard
        get_database_url,
    )
    from app.platform.db.redis import (  # noqa: PLC0415 — defer app setup until after guard
        create_redis_client,
    )
    from database.base import Base  # noqa: PLC0415 — defer app setup until after guard

    # Some adapters install their own Loguru sink during import.
    application_logger.remove()
    application_logger.disable("app")

    evidence = Evidence()
    sinks: list[Any] = []
    schema = f"agui_accept_{secrets.token_hex(16)}"
    thread_id = f"agui-accept-{uuid4()}"
    exact_lock_key = lock_key(thread_id)
    redis_keys: set[str] = {exact_lock_key}
    redis_key_labels: dict[str, str] = {exact_lock_key: "base_probe"}
    settings = get_settings()
    admin_dsn = get_database_url(flavour="plain")
    schema_created = False
    redis: Redis | None = None
    engine = None
    checkpointer = None
    lock: ThreadLock | None = None
    current_stage = "create_schema"

    def set_stage(stage: str) -> None:
        nonlocal current_stage
        current_stage = stage
        _progress(stage)

    original_console_flag = os.environ.get("AGENT_CONSOLE_ENABLED")
    try:  # noqa: PLR1702 — resource lifecycle is intentionally explicit
        # Identifier is generated from hex only; quote it even though its alphabet is safe.
        async with await AsyncConnection.connect(admin_dsn, autocommit=True) as connection:
            await connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            schema_created = True
        scoped_dsn = make_conninfo(admin_dsn, options=f"-csearch_path={schema}")
        # The checkpointer uses unqualified table names internally. Prove its
        # server-side resolver points only at this generated schema first.
        set_stage("checkpointer_schema_preflight")
        async with await AsyncConnection.connect(scoped_dsn) as connection:
            await _assert_generated_schema(connection, schema)
        set_stage("checkpointer_setup")
        checkpointer = await setup_langgraph_checkpointer(scoped_dsn)
        set_stage("checkpointer_pool_preflight")
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        evidence.record("production_checkpointer_setup", True, scoped_schema=True)

        set_stage("transcript_probe")
        engine = create_async_engine(
            get_database_url(flavour="async"),
            pool_size=1,
            max_overflow=0,
            connect_args={"server_settings": {"search_path": schema}},
            execution_options={"schema_translate_map": {None: schema}},
        )
        scoped_models = (ChatSession, ChatMessage, AuditLog, UnifiedDocument, UnifiedChunk)
        _assert_orm_schema_compiles(scoped_models, schema)

        @event.listens_for(engine.sync_engine, "connect")
        def _assert_pool_connection_schema(dbapi_connection: Any, _record: Any) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute(
                    "SELECT current_schema(), current_setting('search_path'), current_schemas(false)"
                )
                row = cursor.fetchone()
            finally:
                cursor.close()
            path_entries = (
                [entry.strip().strip('"') for entry in str(row[1]).split(",")]
                if row is not None
                else []
            )
            if (
                row is None
                or row[0] != schema
                or path_entries != [schema]
                or list(row[2]) != [schema]
            ):
                _raise_acceptance_error(
                    "database pool connection did not resolve exclusively to generated schema"
                )

        async with engine.begin() as connection:
            await _assert_generated_schema(connection, schema)
            await connection.run_sync(
                lambda sync_connection: Base.metadata.create_all(
                    sync_connection,
                    tables=cast(
                        "list[Table]",
                        [
                            ChatSession.__table__,
                            ChatMessage.__table__,
                            AuditLog.__table__,
                            UnifiedDocument.__table__,
                        ],
                    ),
                )
            )
            quoted_schema = postgresql.dialect().identifier_preparer.quote(schema)
            await connection.exec_driver_sql(
                f"""
                CREATE TABLE {quoted_schema}.chunks (
                    id UUID PRIMARY KEY,
                    document_id UUID NOT NULL REFERENCES {quoted_schema}.documents(id) ON DELETE CASCADE,
                    tenant_id VARCHAR(255) NOT NULL,
                    user_id VARCHAR(255) NOT NULL,
                    document_version INTEGER NOT NULL DEFAULT 1,
                    contract_index INTEGER,
                    chunk_index INTEGER NOT NULL,
                    chunk_kind VARCHAR(64) NOT NULL,
                    pipeline_version VARCHAR(64),
                    graphiti_verified BOOLEAN NOT NULL DEFAULT FALSE,
                    graph_indexed_at TIMESTAMPTZ,
                    quality_warnings JSONB NOT NULL DEFAULT '[]'::jsonb,
                    deleted_at TIMESTAMPTZ
                )
                """
            )
        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        async with session_factory() as session:
            await _assert_generated_schema(await session.connection(), schema)
            # ORM table objects honor this engine's schema translation map;
            # no default-search-path or shared-table query is issued.
            session_count = await session.scalar(select(func.count()).select_from(ChatSession))
            message_count = await session.scalar(select(func.count()).select_from(ChatMessage))
            empty_counts = session_count == 0 and message_count == 0
        document_id = uuid4()
        chunk_id = uuid4()
        async with session_factory.begin() as session:
            await _assert_generated_schema(await session.connection(), schema)
            session.add(
                UnifiedDocument(
                    id=document_id,
                    tenant_id="synthetic-tenant",
                    user_id="synthetic-user",
                    title="Synthetic queued acceptance document",
                    source_uri=None,
                    object_uri="synthetic://acceptance/queued",
                    content_hash=hashlib.sha256(b"synthetic queued acceptance").hexdigest(),
                    document_kind="generic",
                    status="queued",
                    jurisdiction=None,
                    contract_type=None,
                    parties=[],
                    metadata_={"document_version": 1},
                    structural_tree={},
                    extraction_incomplete=False,
                )
            )
        async with await AsyncConnection.connect(scoped_dsn) as connection:
            await _assert_generated_schema(connection, schema)
            await connection.execute(
                sql.SQL(
                    "INSERT INTO {}.{} "
                    "(id, document_id, tenant_id, user_id, document_version, contract_index, "
                    "chunk_index, chunk_kind, pipeline_version, graphiti_verified, quality_warnings) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)"
                ).format(sql.Identifier(schema), sql.Identifier("chunks")),
                (
                    chunk_id,
                    document_id,
                    "synthetic-tenant",
                    "synthetic-user",
                    1,
                    0,
                    0,
                    "generic",
                    "synthetic-acceptance-v1",
                    False,
                    "[]",
                ),
            )
            await connection.commit()
        evidence.record(
            "transcript_schema_isolated",
            empty_counts,
            session_rows=session_count,
            message_rows=message_count,
        )

        redis_url = settings.REDIS_URL
        redis = create_redis_client(redis_url, max_connections=2)
        lock = ThreadLock(redis, thread_id, ttl_seconds=30, renew_interval=10)
        acquired = await lock.acquire()
        if not acquired:
            failure = "exact synthetic lock acquisition failed"
            raise RuntimeError(failure)  # noqa: TRY301 — abort into the safe summary boundary
        owns_key = await redis.exists(exact_lock_key) == 1
        await lock.release()
        absent_after_release = await redis.exists(exact_lock_key) == 0
        evidence.record(
            "production_thread_lock",
            owns_key and absent_after_release,
            exact_key_only=True,
            released=absent_after_release,
        )

        # Run the first production-boundary scenario through the real service,
        # transcript adapter, checkpointer, Redis lease, and ASGI response.
        from langgraph.graph import StateGraph  # noqa: PLC0415 — defer app setup until after guard
        from returns.result import Failure  # noqa: PLC0415 — defer app setup until after guard

        producer_started: dict[str, asyncio.Event] = {}
        hold_graph: dict[str, asyncio.Event] = {}
        resumed_inside_node: dict[str, asyncio.Event] = {}
        graph_modes: dict[str, str] = {}

        class SyntheticChatModel(BaseChatModel):
            tokens: tuple[str, ...] = ("Synthetic ", "assistant ", "response.")
            delay_per_token: float = 0.0

            @property
            @override
            def _llm_type(self) -> str:
                return "synthetic_acceptance_model"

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
                for token in self.tokens:
                    if self.delay_per_token > 0:
                        sleep(self.delay_per_token)
                    yield ChatGenerationChunk(
                        message=AIMessageChunk(content=token, id="synthetic-assistant-message")
                    )

        synthetic_model = SyntheticChatModel()

        class SyntheticDocumentSource:
            def __init__(self) -> None:
                self.available = True
                self.readiness = DocumentReadiness(status="completed")
                self.content = "synthetic document content"
                self.segments: tuple[Any, ...] = ()

            async def ensure_document(self, **_kwargs: Any) -> Any:
                return Success(None) if self.available else Failure(RuntimeError())

            async def check_readiness(self, **_kwargs: Any) -> Any:
                return Success(self.readiness)

            async def fetch_text(self, **_kwargs: Any) -> Any:
                return Success(self.content)

            async def fetch_segments(self, **_kwargs: Any) -> Any:
                return Success(self.segments)

        class SyntheticAuthorizationReader:
            revision = 1
            last_authorization: LiveAuthorization | None = None

            async def read(self, *, tenant_id: str, user_id: str) -> LiveAuthorization:
                _ = tenant_id, user_id
                self.last_authorization = LiveAuthorization(
                    legal_roles=(LegalRole.REVIEWER.value,),
                    self_review_allowed=True,
                    role_revision=self.revision,
                )
                return self.last_authorization

        async def synthetic_prelude(state: dict[str, Any]) -> dict[str, Any]:
            current_thread = str(state["thread_id"])
            tokens = ("Synthetic pause-phase ", "assistant message.")
            model = synthetic_model.model_copy(update={"tokens": tokens})
            chunks = [chunk async for chunk in model.astream("synthetic prelude")]
            content = "".join(str(chunk.content) for chunk in chunks)
            return {"messages": [AIMessage(content=content, id=f"pause-{current_thread}")]}

        async def synthetic_gateway(state: dict[str, Any]) -> dict[str, Any]:
            current_thread = str(state["thread_id"])
            producer_started[current_thread].set()
            mode = graph_modes.get(current_thread, "disconnect")
            if mode == "disconnect":
                await hold_graph[current_thread].wait()
                return {}
            if mode not in {"complete", "retry_complete", "terminal_error"}:
                _ = interrupt(
                    {
                        "type": "plan_approval",
                        "message": "Approve the synthetic acceptance plan",
                        "plan": [
                            {
                                "step_id": "synthetic-step-1",
                                "action": "summarize",
                                "description": "Summarize synthetic evidence",
                                "input_keys": [],
                                "depends_on": [],
                            }
                        ],
                    }
                )
            resumed_inside_node[current_thread].set()
            tokens = (
                tuple(f"token-{index:02d} " for index in range(80))
                if mode == "flood"
                else synthetic_model.tokens
            )
            model = synthetic_model.model_copy(
                update={
                    "tokens": tokens,
                    "delay_per_token": 0.15 if mode == "flood" else 0.0,
                }
            )
            chunks = [chunk async for chunk in model.astream("synthetic acceptance prompt")]
            content = "".join(str(chunk.content) for chunk in chunks)
            result: dict[str, Any] = {
                "messages": [
                    AIMessage(content=content, id=f"synthetic-assistant-{current_thread}")
                ],
                "status": WorkflowStatus.COMPLETED,
            }
            if mode != "terminal_error":
                result["final_report"] = FinalReport(
                    document_id=str(state["doc_id"]),
                    summary="Synthetic acceptance completion",
                    risk_findings=[],
                    compliance_findings=[],
                    human_overrides=[],
                    suggested_actions=[],
                    citations=[
                        Citation(
                            claim="Synthetic acceptance completion",
                            source="synthetic fixture",
                            confidence=1.0,
                        )
                    ],
                )
            return result

        source = SyntheticDocumentSource()
        authorization_reader = SyntheticAuthorizationReader()
        graph_builder = StateGraph(cast("Any", LegalAgentState))
        graph_builder.add_node("prelude", synthetic_prelude)
        graph_builder.add_node("gateway", synthetic_gateway)
        graph_builder.set_entry_point("prelude")
        graph_builder.add_edge("prelude", "gateway")
        graph_builder.add_edge("gateway", END)
        acceptance_graph = cast("Any", graph_builder.compile(checkpointer=checkpointer))

        def make_service(
            current_thread: str,
            current_sink: Any,
            *,
            role_revision: int = 1,
            current_source: Any | None = None,
            allowed_doc_ids: tuple[str, ...] = ("synthetic-document",),
        ) -> AgentSaulService:
            context = SaulThreadContext(
                user_id="synthetic-user",
                tenant_id="synthetic-tenant",
                thread_id=current_thread,
                legal_roles=(LegalRole.REVIEWER,),
                self_review_allowed=True,
                role_revision=role_revision,
                allowed_doc_ids=allowed_doc_ids,
                allowed_operations=("read",),
                capabilities=("synthetic",),
            )
            return AgentSaulService(
                graph=acceptance_graph,
                redis=redis,
                context=context,
                sink=current_sink,
                transcript_repository_factory=make_transcript_repository_factory(session_factory),
                transcript_cancellation_uow_factory=make_transcript_cancellation_uow_factory(
                    session_factory
                ),
                document_source=current_source or source,
                live_authorization_reader=authorization_reader,
                cancel_on_abort=True,
            )

        set_stage("scenario1_asgi_disconnect")
        scenario_started = perf_counter()
        disconnect_thread = f"{thread_id}-disconnect"
        producer_started[disconnect_thread] = asyncio.Event()
        hold_graph[disconnect_thread] = asyncio.Event()
        disconnect_key = lock_key(disconnect_thread)
        redis_keys.add(disconnect_key)
        redis_key_labels[disconnect_key] = "asgi_disconnect"
        disconnect_command = StartSessionCommand(
            doc_id="synthetic-document",
            primary_doc_id="synthetic-document",
            allowed_doc_ids=["synthetic-document"],
            user_query="synthetic cancellation acceptance",
        )
        disconnect_sink = SSERunSink(disconnect_thread, f"run-{uuid4()}")
        sinks.append(disconnect_sink)
        disconnect_service = make_service(disconnect_thread, disconnect_sink)
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        prepared = await disconnect_service.prepare_run(disconnect_command)
        if isinstance(prepared, Failure):
            message = "synthetic ASGI cancellation preflight failed"
            _raise_acceptance_error(message)
        checkpoint_config = {"configurable": {"thread_id": disconnect_thread}}
        checkpoint_before_cancel: Any = None
        checkpoint_id_before_cancel: str | None = None
        checkpoint_hash_before_cancel: str | None = None
        response_streaming = asyncio.Event()
        disconnect_sent = asyncio.Event()
        lease_held_during_run = False

        async def disconnect_phase() -> bool:
            await _assert_checkpointer_pool_schema(checkpointer, schema)
            return await disconnect_service.start_run(disconnect_command)

        response = RunEventSourceResponse(
            disconnect_sink,
            prepared.unwrap(),
            disconnect_phase,
        )

        async def receive_disconnect() -> dict[str, Any]:
            nonlocal \
                checkpoint_before_cancel, \
                checkpoint_id_before_cancel, \
                checkpoint_hash_before_cancel, \
                lease_held_during_run
            if not disconnect_sent.is_set():
                disconnect_sent.set()
                return {"type": "http.request", "body": b"", "more_body": False}
            await _wait_for_stage(
                response_streaming.wait(),
                stage="scenario1_wait_first_sse_frame",
                timeout_seconds=15,
            )
            await _wait_for_stage(
                producer_started[disconnect_thread].wait(),
                stage="scenario1_wait_graph_start",
                timeout_seconds=15,
            )
            lease_held_during_run = await redis.exists(disconnect_key) == 1
            previous_checkpoint_id: str | None = None
            for _ in range(100):
                await _assert_checkpointer_pool_schema(checkpointer, schema)
                checkpoint_before_cancel = await acceptance_graph.aget_state(
                    cast("Any", checkpoint_config)
                )
                candidate_id = checkpoint_before_cancel.config.get("configurable", {}).get(
                    "checkpoint_id"
                )
                if candidate_id is not None and candidate_id == previous_checkpoint_id:
                    break
                previous_checkpoint_id = candidate_id
                await asyncio.sleep(0.05)
            checkpoint_id_before_cancel = checkpoint_before_cancel.config.get(
                "configurable", {}
            ).get("checkpoint_id")
            checkpoint_hash_before_cancel = hashlib.sha256(
                json.dumps(checkpoint_before_cancel.values, sort_keys=True, default=str).encode()
            ).hexdigest()
            return {"type": "http.disconnect"}

        async def capture_send(message: Any) -> None:
            if message.get("type") == "http.response.body" and message.get("body"):
                response_streaming.set()

        asgi_scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v2/agent-saul/agui/runs",
            "raw_path": b"/api/v2/agent-saul/agui/runs",
            "query_string": b"",
            "root_path": "",
            "headers": [],
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 8000),
            "state": {},
            "extensions": {},
        }
        await _wait_for_stage(
            response(asgi_scope, receive_disconnect, capture_send),
            stage="scenario1_asgi_response",
            timeout_seconds=25,
        )
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        checkpoint_after = await acceptance_graph.aget_state(cast("Any", checkpoint_config))
        checkpoint_id_after = checkpoint_after.config.get("configurable", {}).get("checkpoint_id")
        checkpoint_hash_after = hashlib.sha256(
            json.dumps(checkpoint_after.values, sort_keys=True, default=str).encode()
        ).hexdigest()
        async with session_factory() as session:
            await _assert_generated_schema(await session.connection(), schema)
            session_row = (
                await session.execute(
                    select(ChatSession.status, ChatSession.last_checkpoint_id).where(
                        ChatSession.session_id == disconnect_thread
                    )
                )
            ).one_or_none()
        durable_cancelled = session_row is not None and session_row[0] == "cancelled"
        durable_status_after_disconnect = session_row[0] if session_row is not None else None
        checkpoint_id_unchanged = (
            checkpoint_before_cancel is not None
            and checkpoint_id_before_cancel == checkpoint_id_after
        )
        checkpoint_values_unchanged = (
            checkpoint_before_cancel is not None
            and checkpoint_hash_before_cancel == checkpoint_hash_after
        )
        checkpoint_unchanged = checkpoint_id_unchanged and checkpoint_values_unchanged
        lease_released = await redis.exists(disconnect_key) == 0
        producer_done = disconnect_sink._producer is not None and disconnect_sink._producer.done()
        producer_cancelled = (
            disconnect_sink._producer is not None and disconnect_sink._producer.cancelled()
        )
        no_graph_task_leak = not any(
            task.get_name().startswith(f"saul-stream-round-{disconnect_thread}") and not task.done()
            for task in asyncio.all_tasks()
        )
        disconnect_passed = all(
            (
                response_streaming.is_set(),
                producer_started[disconnect_thread].is_set(),
                lease_held_during_run,
                durable_cancelled,
                lease_released,
                checkpoint_unchanged,
                producer_done,
                no_graph_task_leak,
            )
        )
        disconnect_hash = hashlib.sha256(
            f"{checkpoint_hash_before_cancel}:{checkpoint_hash_after}:{session_row[0] if session_row else 'missing'}".encode()
        ).hexdigest()
        elapsed_ms = (perf_counter() - scenario_started) * 1000
        evidence.record_scenario(
            "asgi_disconnect_cancels_owned_phase",
            disconnect_passed,
            elapsed_ms=elapsed_ms,
            safe_hash=disconnect_hash,
            response_streaming_started=response_streaming.is_set(),
            service_producer_started=producer_started[disconnect_thread].is_set(),
            durable_cancelled=durable_cancelled,
            durable_status_after_disconnect=durable_status_after_disconnect,
            producer_task_cancelled=producer_cancelled,
            exact_lease_held_during_run=lease_held_during_run,
            exact_lease_released=lease_released,
            checkpoint_unchanged=checkpoint_unchanged,
            checkpoint_id_unchanged=checkpoint_id_unchanged,
            checkpoint_values_unchanged=checkpoint_values_unchanged,
            checkpoint_hash_before=checkpoint_hash_before_cancel,
            checkpoint_hash_after=checkpoint_hash_after,
            durable_session_status=session_row[0] if session_row else None,
            producer_task_done=producer_done,
            graph_task_leak=not no_graph_task_leak,
        )
        set_stage("scenario2_pause")
        scenario_started = perf_counter()
        resume_thread = f"{thread_id}-resume"
        graph_modes[resume_thread] = "pause"
        producer_started[resume_thread] = asyncio.Event()
        resumed_inside_node[resume_thread] = asyncio.Event()
        resume_key = lock_key(resume_thread)
        redis_keys.add(resume_key)
        redis_key_labels[resume_key] = "authorized_resume"
        pause_sink = SSERunSink(resume_thread, f"run-pause-{uuid4()}")
        sinks.append(pause_sink)
        pause_service = make_service(resume_thread, pause_sink, role_revision=1)
        resume_command = StartSessionCommand(
            doc_id="synthetic-document",
            primary_doc_id="synthetic-document",
            allowed_doc_ids=["synthetic-document"],
            user_query="synthetic pause and authorized resume",
        )
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        pause_preflight = await pause_service.prepare_run(resume_command)
        pause_started = False
        pause_checkpoint_id: str | None = None
        resume_sink = SSERunSink(resume_thread, f"run-resume-{uuid4()}")
        sinks.append(resume_sink)
        resume_service: AgentSaulService | None = None
        resume_preflight: Any = Failure(RuntimeError())
        checkpoint_id_before_resume: str | None = None
        phase_resume_command = ResumeCommand(thread_id=resume_thread, action="approve")
        pause_frame_types: list[str] = []
        pause_message_ids: list[str] = []
        resume_frame_types: list[str] = []
        resume_message_ids: list[str] = []
        resume_error_codes: list[str] = []
        resume_run_started = False
        resume_authorization_before_boundary: LiveAuthorization | None = None
        resume_authorization_after_boundary: LiveAuthorization | None = None
        resume_terminal_success = False

        async with pause_service.run_scope() as active_run:
            if active_run is not None and not isinstance(pause_preflight, Failure):

                async def pause_phase() -> bool:
                    nonlocal pause_started
                    await _assert_checkpointer_pool_schema(checkpointer, schema)
                    pause_started = await pause_service.start_run(resume_command, active=active_run)
                    return pause_started

                async for frame in pause_sink.events(StatePatch(), pause_phase):
                    raw_data = frame.data
                    event_data = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
                    if isinstance(event_data, dict):
                        event_type = event_data.get("type")
                        if isinstance(event_type, str):
                            pause_frame_types.append(event_type)
                            if event_type.startswith("TEXT_MESSAGE_"):
                                message_id = event_data.get("messageId")
                                if isinstance(message_id, str):
                                    pause_message_ids.append(message_id)
                await _assert_checkpointer_pool_schema(checkpointer, schema)
                pause_snapshot = await acceptance_graph.aget_state(
                    cast("Any", {"configurable": {"thread_id": resume_thread}})
                )
                pause_checkpoint_id = pause_snapshot.config.get("configurable", {}).get(
                    "checkpoint_id"
                )

                authorization_reader.revision = 2
                set_stage("scenario2_resume")
                resume_service = make_service(resume_thread, resume_sink, role_revision=2)
                await _assert_checkpointer_pool_schema(checkpointer, schema)
                resume_preflight = await resume_service.prepare_resume()
                await _assert_checkpointer_pool_schema(checkpointer, schema)
                checkpoint_before_resume = await acceptance_graph.aget_state(
                    cast("Any", {"configurable": {"thread_id": resume_thread}})
                )
                checkpoint_id_before_resume = checkpoint_before_resume.config.get(
                    "configurable", {}
                ).get("checkpoint_id")
                graph_modes[resume_thread] = "complete"

                async def resume_phase() -> bool:
                    nonlocal \
                        resume_run_started, \
                        resume_authorization_before_boundary, \
                        resume_authorization_after_boundary
                    if resume_service is None or active_run is None:
                        return False
                    resume_run_started = True
                    resume_authorization_before_boundary = authorization_reader.last_authorization
                    await _assert_checkpointer_pool_schema(checkpointer, schema)
                    result = await resume_service.resume_run(
                        phase_resume_command, active=active_run
                    )
                    resume_authorization_after_boundary = authorization_reader.last_authorization
                    return result

                if not isinstance(resume_preflight, Failure):
                    async for frame in resume_sink.events(StatePatch(), resume_phase):
                        raw_data = frame.data
                        event_data = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
                        if isinstance(event_data, dict):
                            event_type = event_data.get("type")
                            if isinstance(event_type, str):
                                resume_frame_types.append(event_type)
                                if event_type == "RUN_ERROR" and isinstance(
                                    event_data.get("code"), str
                                ):
                                    resume_error_codes.append(event_data["code"])
                                if event_type == "RUN_FINISHED":
                                    resume_terminal_success = event_data.get("outcome") == {
                                        "type": "success"
                                    }
                                if event_type.startswith("TEXT_MESSAGE_"):
                                    message_id = event_data.get("messageId")
                                    if isinstance(message_id, str):
                                        resume_message_ids.append(message_id)
        resume_result = resume_run_started and resume_sink._producer is not None
        if resume_sink._producer is not None:
            resume_result = resume_result and resume_sink._producer.done()

        async with session_factory() as session:
            await _assert_generated_schema(await session.connection(), schema)
            assistant_rows = await session.scalar(
                select(func.count())
                .select_from(ChatMessage)
                .where(
                    ChatMessage.session_id == resume_thread,
                    ChatMessage.role == "assistant",
                )
            )
            resumed_status = await session.scalar(
                select(ChatSession.status).where(ChatSession.session_id == resume_thread)
            )
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        checkpoint_after_resume = await acceptance_graph.aget_state(
            cast("Any", {"configurable": {"thread_id": resume_thread}})
        )
        retained_checkpoint = (
            bool(pause_checkpoint_id)
            and checkpoint_id_before_resume == pause_checkpoint_id
            and not isinstance(resume_preflight, Failure)
        )
        pause_message_lifecycle = (
            all(
                event in pause_frame_types
                for event in (
                    "TEXT_MESSAGE_START",
                    "TEXT_MESSAGE_CONTENT",
                    "TEXT_MESSAGE_END",
                )
            )
            and len(set(pause_message_ids)) == 1
            and pause_frame_types.count("TEXT_MESSAGE_START") == 1
            and pause_frame_types.count("TEXT_MESSAGE_END") == 1
        )
        assistant_message_lifecycle = (
            all(
                event in resume_frame_types
                for event in (
                    "TEXT_MESSAGE_START",
                    "TEXT_MESSAGE_CONTENT",
                    "TEXT_MESSAGE_END",
                )
            )
            and len(set(resume_message_ids)) == 1
            and resume_frame_types.count("TEXT_MESSAGE_START") == 1
            and resume_frame_types.count("TEXT_MESSAGE_END") == 1
            and bool(pause_message_ids)
            and bool(resume_message_ids)
            and pause_message_ids[0] != resume_message_ids[0]
        )
        live_reauthorization = (
            resume_service is not None
            and resume_authorization_before_boundary is None
            and resume_authorization_after_boundary is not None
            and resume_authorization_after_boundary.role_revision == 2
            and authorization_reader.revision == 2
            and resume_service._context.role_revision == authorization_reader.revision
        )
        resume_passed = all(
            (
                pause_started,
                pause_message_lifecycle,
                bool(pause_checkpoint_id),
                retained_checkpoint,
                live_reauthorization,
                resume_result,
                resume_terminal_success,
                resumed_status == "completed",
                bool(assistant_rows),
                assistant_message_lifecycle,
                await redis.exists(resume_key) == 0,
            )
        )
        resume_safe_hash = hashlib.sha256(
            f"{pause_checkpoint_id}:{checkpoint_after_resume.config.get('configurable', {}).get('checkpoint_id')}:{assistant_rows}:{resumed_status}".encode()
        ).hexdigest()
        resume_elapsed_ms = (perf_counter() - scenario_started) * 1000
        evidence.record_scenario(
            "fresh_authorization_resumes_retained_checkpoint",
            resume_passed,
            elapsed_ms=resume_elapsed_ms,
            safe_hash=resume_safe_hash,
            pause_phase_completed=pause_started,
            retained_checkpoint=retained_checkpoint,
            fresh_role_revision=live_reauthorization,
            live_authorization_resolved_at_resume_boundary=(
                resume_authorization_before_boundary is None
                and resume_authorization_after_boundary is not None
            ),
            role_revision_at_resume_boundary=(
                resume_authorization_after_boundary.role_revision
                if resume_authorization_after_boundary is not None
                else None
            ),
            role_revision_before_resume_boundary=(
                resume_authorization_before_boundary.role_revision
                if resume_authorization_before_boundary is not None
                else None
            ),
            pause_assistant_message_id=pause_message_ids[0] if pause_message_ids else None,
            resume_assistant_message_id=resume_message_ids[0] if resume_message_ids else None,
            assistant_message_lifecycle=assistant_message_lifecycle,
            resume_preflight_passed=not isinstance(resume_preflight, Failure),
            resume_callback_started=resume_run_started,
            resume_producer_done=(
                resume_sink._producer is not None and resume_sink._producer.done()
            ),
            resume_event_types=resume_frame_types,
            resume_error_codes=resume_error_codes,
            resume_terminal_success=resume_terminal_success,
            live_role_revision=authorization_reader.revision,
            context_role_revision=(
                resume_service._context.role_revision if resume_service is not None else None
            ),
            pause_checkpoint_present=bool(pause_checkpoint_id),
            checkpoint_id_before_resume_matches=checkpoint_id_before_resume == pause_checkpoint_id,
            assistant_rows=assistant_rows,
            resumed_session_status=resumed_status,
        )
        evidence.record(
            "agui_resume_authorization_and_message_lifecycle",
            resume_passed,
            scenario="fresh_authorization_resumes_retained_checkpoint",
        )
        evidence.record(
            "agui_3_12",
            disconnect_passed and resume_passed,
            scenarios=[
                "asgi_disconnect_cancels_owned_phase",
                "fresh_authorization_resumes_retained_checkpoint",
            ],
        )

        set_stage("scenario3_sse_overflow")
        scenario_started = perf_counter()
        overflow_thread = f"{thread_id}-overflow"
        graph_modes[overflow_thread] = "flood"
        producer_started[overflow_thread] = asyncio.Event()
        resumed_inside_node[overflow_thread] = asyncio.Event()
        overflow_key = lock_key(overflow_thread)
        redis_keys.add(overflow_key)
        redis_key_labels[overflow_key] = "sse_overflow"
        overflow_start_sink = SSERunSink(overflow_thread, f"run-overflow-start-{uuid4()}")
        sinks.append(overflow_start_sink)
        overflow_start_service = make_service(overflow_thread, overflow_start_sink, role_revision=2)
        overflow_start_command = StartSessionCommand(
            doc_id="synthetic-document",
            primary_doc_id="synthetic-document",
            allowed_doc_ids=["synthetic-document"],
            user_query="synthetic overflow then resume",
        )
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        overflow_start_preflight = await overflow_start_service.prepare_run(overflow_start_command)
        overflow_paused = False
        overflow_checkpoint_id_before: str | None = None
        overflow_checkpoint_hash_before: str | None = None
        overflow_checkpoint_id_before_overflow: str | None = None
        overflow_checkpoint_hash_before_overflow: str | None = None
        overflow_interrupt_id = ""
        overflow_interrupt_id_present = bool(overflow_interrupt_id)
        overflow_sink = SSERunSink(
            overflow_thread,
            f"run-overflow-resume-{uuid4()}",
            buffer_size=24,
            stall_seconds=5,
        )
        sinks.append(overflow_sink)
        overflow_service = make_service(overflow_thread, overflow_sink, role_revision=2)
        overflow_preflight: Any = Failure(RuntimeError())
        overflow_resume_command = ResumeCommand(thread_id=overflow_thread, action="approve")
        overflow_resume_started = False
        overflow_phase_error_type: str | None = None
        overflow_error_future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        overflow_exception_observed = False

        async def overflow_resume_phase(active: Any) -> bool:
            nonlocal overflow_resume_started, overflow_phase_error_type
            overflow_resume_started = True
            await _assert_checkpointer_pool_schema(checkpointer, schema)
            try:
                return await overflow_service.resume_run(overflow_resume_command, active=active)
            except RunConsumerOverflowError as exc:
                overflow_phase_error_type = type(exc).__name__
                if not overflow_error_future.done():
                    overflow_error_future.set_exception(exc)
                raise
            except Exception as exc:
                overflow_phase_error_type = type(exc).__name__
                raise

        overflow_frames: list[dict[str, Any]] = []

        def retain_frame(frame: Any) -> None:
            raw_data = frame.data
            event_data = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
            if isinstance(event_data, dict):
                overflow_frames.append(event_data)

        overflow_capture_timeout = False
        overflow_stream_ended_early = False
        consumed_prefix_frames = 0
        peak_queue_frames = 0
        overflow_wait_ms = 0.0
        start_event_types: list[str] = []

        try:
            # Keep the service's real active phase alive across pause and resume.
            # The overflow exception is re-raised into this owning scope after the
            # SSE producer observes it, so the service UOW records cancellation
            # before the owner-checked lease release.
            async with overflow_start_service.run_scope() as overflow_active:
                if overflow_active is None or isinstance(overflow_start_preflight, Failure):
                    overflow_capture_timeout = True
                else:

                    async def overflow_start_phase() -> bool:
                        nonlocal overflow_paused
                        await _assert_checkpointer_pool_schema(checkpointer, schema)
                        overflow_paused = await overflow_start_service.start_run(
                            overflow_start_command, active=overflow_active
                        )
                        return overflow_paused

                    async for start_frame in overflow_start_sink.events(
                        StatePatch(), overflow_start_phase
                    ):
                        raw_data = start_frame.data
                        event_data = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
                        if isinstance(event_data, dict) and isinstance(event_data.get("type"), str):
                            start_event_types.append(event_data["type"])

                    await _assert_checkpointer_pool_schema(checkpointer, schema)
                    overflow_pause_snapshot = await acceptance_graph.aget_state(
                        cast("Any", {"configurable": {"thread_id": overflow_thread}})
                    )
                    overflow_checkpoint_id_before = overflow_pause_snapshot.config.get(
                        "configurable", {}
                    ).get("checkpoint_id")
                    overflow_checkpoint_hash_before = hashlib.sha256(
                        json.dumps(
                            overflow_pause_snapshot.values, sort_keys=True, default=str
                        ).encode()
                    ).hexdigest()
                    if overflow_start_sink._terminal:
                        terminal_payload = overflow_start_sink._terminal[0].model_dump(
                            mode="json", by_alias=True
                        )
                        outcome = terminal_payload.get("outcome")
                        interrupt_payloads = (
                            outcome.get("interrupts") if isinstance(outcome, dict) else None
                        )
                        if isinstance(interrupt_payloads, list) and interrupt_payloads:
                            first_interrupt = interrupt_payloads[0]
                            raw_id = (
                                first_interrupt.get("id")
                                if isinstance(first_interrupt, dict)
                                else None
                            )
                            overflow_interrupt_id = raw_id if isinstance(raw_id, str) else ""
                    overflow_interrupt_id_present = bool(overflow_interrupt_id)
                    await _assert_checkpointer_pool_schema(checkpointer, schema)
                    overflow_preflight = await overflow_service.prepare_resume()

                    overflow_events = overflow_sink.events(
                        StatePatch(), lambda: overflow_resume_phase(overflow_active)
                    )
                    # Let RUN_STARTED and the first step reach the client, then
                    # stop draining the real 24-frame queue. The flood model is
                    # deliberately slow enough that overflow aborts before the
                    # graph node can commit its final checkpoint.
                    if not isinstance(overflow_preflight, Failure):
                        for _ in range(16):
                            try:
                                frame = await asyncio.wait_for(anext(overflow_events), timeout=12)
                                retain_frame(frame)
                                raw_data = frame.data
                                event_data = (
                                    json.loads(raw_data) if isinstance(raw_data, str) else raw_data
                                )
                                if (
                                    isinstance(event_data, dict)
                                    and event_data.get("type") == "STEP_STARTED"
                                ):
                                    await _assert_checkpointer_pool_schema(checkpointer, schema)
                                    checkpoint_at_overflow_start = (
                                        await acceptance_graph.aget_state(
                                            cast(
                                                "Any",
                                                {"configurable": {"thread_id": overflow_thread}},
                                            )
                                        )
                                    )
                                    overflow_checkpoint_id_before_overflow = (
                                        checkpoint_at_overflow_start.config.get("configurable", {})
                                    ).get("checkpoint_id")
                                    overflow_checkpoint_hash_before_overflow = hashlib.sha256(
                                        json.dumps(
                                            checkpoint_at_overflow_start.values,
                                            sort_keys=True,
                                            default=str,
                                        ).encode()
                                    ).hexdigest()
                                    break
                            except TimeoutError:
                                overflow_capture_timeout = True
                                break
                            except StopAsyncIteration:
                                overflow_stream_ended_early = True
                                break
                        else:
                            overflow_capture_timeout = True
                    else:
                        await cast("Any", overflow_events).aclose()
                        overflow_capture_timeout = True
                    consumed_prefix_frames = len(overflow_frames)
                    overflow_wait_started = perf_counter()
                    deadline = asyncio.get_running_loop().time() + 8
                    while (
                        overflow_sink._producer is not None
                        and not overflow_sink._producer.done()
                        and asyncio.get_running_loop().time() < deadline
                    ):
                        peak_queue_frames = max(
                            peak_queue_frames,
                            overflow_sink._send.statistics().current_buffer_used,
                        )
                        await asyncio.sleep(0.01)
                    if overflow_sink._producer is not None and not overflow_sink._producer.done():
                        try:
                            await asyncio.wait_for(overflow_sink._producer, timeout=10)
                        except TimeoutError:
                            overflow_capture_timeout = True
                            await overflow_sink.stop()
                    peak_queue_frames = max(
                        peak_queue_frames,
                        overflow_sink._send.statistics().current_buffer_used,
                    )
                    overflow_wait_ms = (perf_counter() - overflow_wait_started) * 1000
                    async for overflow_frame in overflow_events:
                        retain_frame(overflow_frame)
                    if overflow_error_future.done():
                        await overflow_error_future
                    else:
                        try:
                            await asyncio.wait_for(asyncio.shield(overflow_error_future), timeout=1)
                        except TimeoutError:
                            overflow_capture_timeout = True
        except RunConsumerOverflowError:
            overflow_exception_observed = True
        prefix_count = len(overflow_frames)

        overflow_status: str | None = None
        async with session_factory() as session:
            await _assert_generated_schema(await session.connection(), schema)
            overflow_status = await session.scalar(
                select(ChatSession.status).where(ChatSession.session_id == overflow_thread)
            )
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        overflow_checkpoint_after = await acceptance_graph.aget_state(
            cast("Any", {"configurable": {"thread_id": overflow_thread}})
        )
        overflow_checkpoint_id_after = overflow_checkpoint_after.config.get("configurable", {}).get(
            "checkpoint_id"
        )
        overflow_checkpoint_hash_after = hashlib.sha256(
            json.dumps(overflow_checkpoint_after.values, sort_keys=True, default=str).encode()
        ).hexdigest()
        overflow_values_before = dict(overflow_pause_snapshot.values)
        overflow_values_after = dict(overflow_checkpoint_after.values)
        overflow_changed_value_fields = sorted(
            key
            for key in overflow_values_before.keys() | overflow_values_after.keys()
            if overflow_values_before.get(key) != overflow_values_after.get(key)
        )
        overflow_checkpoint_id_unchanged = (
            overflow_checkpoint_id_before_overflow is not None
            and overflow_checkpoint_id_before_overflow == overflow_checkpoint_id_after
        )
        overflow_checkpoint_changed_by_resume = (
            overflow_checkpoint_id_before_overflow != overflow_checkpoint_id_before
            or overflow_checkpoint_hash_before_overflow != overflow_checkpoint_hash_before
        )
        overflow_pending_interrupts_after = len(
            overflow_start_service._interrupts_of(overflow_checkpoint_after)
        )
        overflow_checkpoint_unchanged = (
            overflow_checkpoint_id_before_overflow is not None
            and overflow_checkpoint_id_before_overflow == overflow_checkpoint_id_after
            and overflow_checkpoint_hash_before_overflow == overflow_checkpoint_hash_after
        )
        overflow_queue_stats = overflow_sink._send.statistics()
        overflow_queue_bounded = (
            overflow_queue_stats.max_buffer_size == 24
            and peak_queue_frames <= 24
            and overflow_queue_stats.current_buffer_used <= 24
        )
        overflow_event_types = [str(frame.get("type")) for frame in overflow_frames]
        overflow_event_codes = [
            str(frame["code"])
            for frame in overflow_frames
            if frame.get("type") == "RUN_ERROR" and isinstance(frame.get("code"), str)
        ]
        emitted_content = [
            frame.get("delta")
            for frame in overflow_frames
            if frame.get("type") == "TEXT_MESSAGE_CONTENT" and isinstance(frame.get("delta"), str)
        ]
        token_numbers = [
            int(match.group(1))
            for content in emitted_content
            if isinstance(content, str)
            and (match := re.fullmatch(r"token-(\d{2}) ", content)) is not None
        ]
        ordered_prefix = (
            prefix_count >= 5
            and "RUN_STARTED" in overflow_event_types
            and "STEP_STARTED" in overflow_event_types
            and bool(token_numbers)
            and overflow_event_types.index("RUN_STARTED")
            < overflow_event_types.index("STEP_STARTED")
            and token_numbers == sorted(token_numbers)
            and len(token_numbers) == len(set(token_numbers))
        )
        overflow_producer_done = (
            overflow_sink._producer is not None and overflow_sink._producer.done()
        )
        overflow_abort_telemetry = (
            _metric_count(
                metric_reader,
                "saul_agui_stream_aborts_total",
                "reason",
                "consumer_overflow",
            )
            >= 1
        )
        # SSERunSink records this bounded reason only after its actual
        # anyio.fail_after(_stall_seconds) deadline expires, then propagates
        # RunConsumerOverflowError. The observer stopwatch begins after the
        # prefix is consumed, so it can undercount time already spent waiting.
        overflow_timeout_expired = overflow_abort_telemetry and overflow_exception_observed
        overflow_lock_released = await redis.exists(overflow_key) == 0
        overflow_cancelled = overflow_status == "cancelled"

        # Start a fresh authorized phase from the last persisted checkpoint
        # after the consumer-overflow cancellation released its lease.
        graph_modes[overflow_thread] = "retry_complete"
        retry_sink = SSERunSink(overflow_thread, f"run-overflow-retry-{uuid4()}")
        sinks.append(retry_sink)
        retry_service = make_service(overflow_thread, retry_sink, role_revision=2)
        retry_command = StartSessionCommand(
            doc_id="synthetic-document",
            primary_doc_id="synthetic-document",
            allowed_doc_ids=["synthetic-document"],
            user_query="synthetic authorized retry after consumer overflow",
            thread_id=overflow_thread,
        )
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        retry_preflight = await retry_service.prepare_run(retry_command)
        retry_started = False
        retry_frame_types: list[str] = []
        retry_error_codes: list[str] = []

        async def retry_phase() -> bool:
            nonlocal retry_started
            retry_started = True
            await _assert_checkpointer_pool_schema(checkpointer, schema)
            return await retry_service.start_run(retry_command)

        if not isinstance(retry_preflight, Failure):
            async for retry_frame in retry_sink.events(StatePatch(), retry_phase):
                raw_data = retry_frame.data
                event_data = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
                if isinstance(event_data, dict) and isinstance(event_data.get("type"), str):
                    retry_frame_types.append(event_data["type"])
                    if event_data["type"] == "RUN_ERROR" and isinstance(
                        event_data.get("code"), str
                    ):
                        retry_error_codes.append(event_data["code"])
        retry_producer_done = retry_sink._producer is not None and retry_sink._producer.done()
        async with session_factory() as session:
            await _assert_generated_schema(await session.connection(), schema)
            overflow_final_status = await session.scalar(
                select(ChatSession.status).where(ChatSession.session_id == overflow_thread)
            )
        retry_completed = (
            retry_started
            and retry_producer_done
            and overflow_final_status == "completed"
            and "TEXT_MESSAGE_START" in retry_frame_types
            and "TEXT_MESSAGE_CONTENT" in retry_frame_types
            and "TEXT_MESSAGE_END" in retry_frame_types
            and "RUN_FINISHED" in retry_frame_types
        )
        overflow_passed = all(
            (
                overflow_paused,
                not isinstance(overflow_preflight, Failure),
                overflow_resume_started,
                overflow_exception_observed,
                not overflow_capture_timeout,
                not overflow_stream_ended_early,
                overflow_producer_done,
                overflow_queue_bounded,
                ordered_prefix,
                overflow_timeout_expired,
                overflow_queue_stats.max_buffer_size == 24,
                peak_queue_frames == 24,
                overflow_cancelled,
                overflow_lock_released,
                overflow_checkpoint_unchanged,
                not isinstance(retry_preflight, Failure),
                retry_completed,
                await redis.exists(overflow_key) == 0,
            )
        )
        overflow_safe_hash = hashlib.sha256(
            f"{overflow_checkpoint_hash_before}:{overflow_checkpoint_hash_after}:{overflow_status}:{overflow_final_status}:{peak_queue_frames}".encode()
        ).hexdigest()
        evidence.record_scenario(
            "sse_24_frame_5_second_overflow_cancels_and_resumes",
            overflow_passed,
            elapsed_ms=(perf_counter() - scenario_started) * 1000,
            safe_hash=overflow_safe_hash,
            pause_checkpoint_retained=bool(overflow_checkpoint_id_before),
            pause_interrupt_id_present=overflow_interrupt_id_present,
            bounded_queue=overflow_queue_bounded,
            queue_capacity=overflow_queue_stats.max_buffer_size,
            peak_queued_frames=peak_queue_frames,
            configured_stall_seconds=5,
            observed_wait_after_prefix_ms=round(overflow_wait_ms, 3),
            ordered_prefix=ordered_prefix,
            emitted_prefix_frames=prefix_count,
            client_consumed_prefix_frames=consumed_prefix_frames,
            emitted_text_chunks=len(token_numbers),
            capture_timeout=overflow_capture_timeout,
            stream_ended_early=overflow_stream_ended_early,
            configured_send_deadline_expired=overflow_timeout_expired,
            overflow_telemetry=overflow_abort_telemetry,
            phase_error_type=overflow_phase_error_type,
            event_types=overflow_event_types,
            start_event_types=start_event_types,
            event_error_codes=overflow_event_codes,
            retry_error_codes=retry_error_codes,
            overflow_exception_observed=overflow_exception_observed,
            start_paused=overflow_paused,
            start_preflight_passed=not isinstance(overflow_start_preflight, Failure),
            resume_preflight_passed=not isinstance(overflow_preflight, Failure),
            durable_cancelled=overflow_cancelled,
            exact_lease_released=overflow_lock_released,
            checkpoint_unchanged_since_overflow_start=overflow_checkpoint_unchanged,
            checkpoint_id_unchanged_since_overflow_start=overflow_checkpoint_id_unchanged,
            pause_to_overflow_checkpoint_changed=overflow_checkpoint_changed_by_resume,
            pause_to_overflow_changed_fields=overflow_changed_value_fields,
            pending_interrupts_after_overflow=overflow_pending_interrupts_after,
            pause_checkpoint_hash=overflow_checkpoint_hash_before,
            checkpoint_hash_before_overflow=overflow_checkpoint_hash_before_overflow,
            checkpoint_hash_after_overflow=overflow_checkpoint_hash_after,
            retry_completed=retry_completed,
            retry_event_types=retry_frame_types,
            resumed_status=overflow_final_status,
        )
        evidence.record("agui_3_16", disconnect_passed and resume_passed and overflow_passed)

        set_stage("scenario4_terminal_error")
        scenario_started = perf_counter()
        terminal_thread = f"{thread_id}-terminal-error"
        graph_modes[terminal_thread] = "terminal_error"
        producer_started[terminal_thread] = asyncio.Event()
        resumed_inside_node[terminal_thread] = asyncio.Event()
        terminal_key = lock_key(terminal_thread)
        redis_keys.add(terminal_key)
        redis_key_labels[terminal_key] = "terminal_error"
        terminal_command = StartSessionCommand(
            doc_id="synthetic-document",
            primary_doc_id="synthetic-document",
            allowed_doc_ids=["synthetic-document"],
            user_query="synthetic terminal error acceptance",
        )
        terminal_phase_calls = 0
        terminal_phase_error_type: str | None = None
        terminal_service_error_code: str | None = None
        terminal_service_error_retryable: bool | None = None
        terminal_frame_types: list[str] = []
        terminal_error_frames: list[dict[str, Any]] = []

        class ObservingTerminalSink(SSERunSink):
            @override
            async def emit(self, event: Any) -> None:
                nonlocal terminal_service_error_code, terminal_service_error_retryable
                if isinstance(event, ErrorEvent):
                    terminal_service_error_code = event.code
                    terminal_service_error_retryable = event.retryable
                await super().emit(event)

        terminal_sink = ObservingTerminalSink(terminal_thread, f"run-terminal-error-{uuid4()}")
        sinks.append(terminal_sink)
        terminal_service = make_service(terminal_thread, terminal_sink, role_revision=2)
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        terminal_preflight = await terminal_service.prepare_run(terminal_command)

        async def terminal_phase() -> bool:
            nonlocal terminal_phase_calls, terminal_phase_error_type
            terminal_phase_calls += 1
            await _assert_checkpointer_pool_schema(checkpointer, schema)
            try:
                return await terminal_service.start_run(terminal_command)
            except Exception as exc:
                terminal_phase_error_type = type(exc).__name__
                raise

        if not isinstance(terminal_preflight, Failure):
            async for terminal_frame in terminal_sink.events(StatePatch(), terminal_phase):
                raw_data = terminal_frame.data
                event_data = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
                if isinstance(event_data, dict) and isinstance(event_data.get("type"), str):
                    terminal_frame_types.append(event_data["type"])
                    if event_data["type"] == "RUN_ERROR":
                        terminal_error_frames.append(event_data)
        terminal_producer_done = (
            terminal_sink._producer is not None and terminal_sink._producer.done()
        )
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        terminal_snapshot = await acceptance_graph.aget_state(
            cast("Any", {"configurable": {"thread_id": terminal_thread}})
        )
        terminal_checkpoint_id = terminal_snapshot.config.get("configurable", {}).get(
            "checkpoint_id"
        )
        terminal_checkpoint_hash = hashlib.sha256(
            json.dumps(terminal_snapshot.values, sort_keys=True, default=str).encode()
        ).hexdigest()
        async with session_factory() as session:
            await _assert_generated_schema(await session.connection(), schema)
            terminal_session_row = (
                await session.execute(
                    select(
                        ChatSession.status,
                        ChatSession.last_checkpoint_id,
                        ChatSession.tenant_id,
                    ).where(ChatSession.session_id == terminal_thread)
                )
            ).one_or_none()
            terminal_message_rows = (
                await session.execute(
                    select(
                        ChatMessage.kind,
                        ChatMessage.extra_metadata,
                        ChatMessage.source_checkpoint_id,
                        ChatMessage.turn_seq,
                        ChatMessage.ordinal,
                    )
                    .where(ChatMessage.session_id == terminal_thread)
                    .order_by(ChatMessage.turn_seq, ChatMessage.ordinal)
                )
            ).all()
        terminal_error = terminal_error_frames[-1] if terminal_error_frames else {}
        terminal_message = terminal_error.get("message")
        terminal_wire_error = (
            len(terminal_error_frames) == 1
            and terminal_frame_types[-1:] == ["RUN_ERROR"]
            and "RUN_FINISHED" not in terminal_frame_types
            and terminal_error.get("code") == "FINAL_REPORT_MISSING"
            and terminal_service_error_code == "FINAL_REPORT_MISSING"
            and terminal_service_error_retryable is False
        )
        terminal_explanation_safe = (
            terminal_message == "The Agent Saul run could not continue."
            and "synthetic" not in str(terminal_message).lower()
        )
        terminal_closed_rows = [row for row in terminal_message_rows if row.kind == "turn_closed"]
        durable_error_markers = [
            marker
            for row in terminal_closed_rows
            for marker in (row.extra_metadata or {}).get("errors", [])
            if isinstance(marker, dict)
        ]
        terminal_durable_error = any(
            (row.extra_metadata or {}).get("outcome") == "failed" for row in terminal_closed_rows
        )
        terminal_transcript_integrity = (
            terminal_session_row is not None
            and terminal_session_row.tenant_id == "synthetic-tenant"
            and terminal_session_row.last_checkpoint_id == terminal_checkpoint_id
            and bool(terminal_closed_rows)
            and len(terminal_message_rows)
            == len({(row.turn_seq, row.ordinal) for row in terminal_message_rows})
            and [row.ordinal for row in terminal_message_rows]
            == sorted(row.ordinal for row in terminal_message_rows)
            and all(bool(row.source_checkpoint_id) for row in terminal_message_rows)
        )
        terminal_lock_released = await redis.exists(terminal_key) == 0
        terminal_session_failed = (
            terminal_session_row is not None and terminal_session_row.status == "failed"
        )
        terminal_passed = all(
            (
                not isinstance(terminal_preflight, Failure),
                terminal_phase_calls == 1,
                terminal_phase_error_type is None,
                producer_started[terminal_thread].is_set(),
                terminal_producer_done,
                terminal_wire_error,
                terminal_explanation_safe,
                terminal_durable_error,
                terminal_session_failed,
                not terminal_snapshot.next,
                terminal_transcript_integrity,
                terminal_lock_released,
            )
        )
        terminal_safe_hash = hashlib.sha256(
            f"{terminal_checkpoint_hash}:{terminal_session_row}:{terminal_message_rows}".encode()
        ).hexdigest()
        evidence.record_scenario(
            "terminal_non_retryable_final_report_missing_is_durable",
            terminal_passed,
            elapsed_ms=(perf_counter() - scenario_started) * 1000,
            safe_hash=terminal_safe_hash,
            preflight_passed=not isinstance(terminal_preflight, Failure),
            phase_calls=terminal_phase_calls,
            phase_error_type=terminal_phase_error_type,
            producer_started=producer_started[terminal_thread].is_set(),
            producer_done=terminal_producer_done,
            wire_event_types=terminal_frame_types,
            wire_error_code=terminal_error.get("code"),
            wire_retryable=terminal_error.get("retryable"),
            service_error_code=terminal_service_error_code,
            service_error_retryable=terminal_service_error_retryable,
            client_explanation_fixed=terminal_explanation_safe,
            persisted_error_classification=terminal_durable_error,
            persisted_error_markers=durable_error_markers,
            durable_session_status=terminal_session_row.status if terminal_session_row else None,
            terminal_checkpoint_reached=not terminal_snapshot.next,
            transcript_rows=len(terminal_message_rows),
            transcript_integrity=terminal_transcript_integrity,
            exact_lease_released=terminal_lock_released,
        )
        evidence.record(
            "agui_6_9",
            disconnect_passed and resume_passed and terminal_passed,
            scenarios=[
                "asgi_disconnect_cancels_owned_phase",
                "fresh_authorization_resumes_retained_checkpoint",
                "terminal_non_retryable_final_report_missing_is_durable",
            ],
        )

        set_stage("scenario4_flag_rollback_legacy_ws")
        scenario_started = perf_counter()
        rollback_thread = f"{thread_id}-ws"
        flag_scope_threads = [
            disconnect_thread,
            resume_thread,
            overflow_thread,
            terminal_thread,
            rollback_thread,
        ]

        async def flag_durable_snapshot(label: str) -> dict[str, Any]:
            nonlocal current_stage
            set_stage(f"scenario4_snapshot_{label}")
            async with session_factory() as session:
                await _assert_generated_schema(await session.connection(), schema)
                sessions = [
                    tuple(row)
                    for row in (
                        await session.execute(
                            select(
                                ChatSession.session_id,
                                ChatSession.user_id,
                                ChatSession.tenant_id,
                                ChatSession.document_scope,
                                ChatSession.status,
                                ChatSession.last_checkpoint_id,
                            ).where(ChatSession.tenant_id == "synthetic-tenant")
                        )
                    ).all()
                ]
                messages = [
                    tuple(row)
                    for row in (
                        await session.execute(
                            select(
                                ChatMessage.session_id,
                                ChatMessage.user_id,
                                ChatMessage.role,
                                ChatMessage.kind,
                                ChatMessage.source_key,
                                ChatMessage.source_checkpoint_id,
                                ChatMessage.turn_seq,
                                ChatMessage.ordinal,
                                ChatMessage.content,
                                ChatMessage.extra_metadata,
                            )
                            .join(ChatSession, ChatSession.session_id == ChatMessage.session_id)
                            .where(ChatSession.tenant_id == "synthetic-tenant")
                            .order_by(
                                ChatMessage.session_id,
                                ChatMessage.turn_seq,
                                ChatMessage.ordinal,
                            )
                        )
                    ).all()
                ]
                audits = [
                    tuple(row)
                    for row in (
                        await session.execute(
                            select(
                                AuditLog.id,
                                AuditLog.entity_type,
                                AuditLog.entity_id,
                                AuditLog.action,
                                AuditLog.user_id,
                                AuditLog.changes,
                                AuditLog.metadata_,
                                AuditLog.created_at,
                            ).order_by(AuditLog.id)
                        )
                    ).all()
                ]
            checkpoint_rows: dict[str, list[tuple[Any, ...]]] = {}
            async with await AsyncConnection.connect(scoped_dsn) as connection:
                await _assert_generated_schema(connection, schema)
                quoted_schema = sql.Identifier(schema)
                query_specs = {
                    "checkpoints": sql.SQL(
                        "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
                        "type, md5(checkpoint::text), md5(metadata::text) FROM {}.{} "
                        "WHERE thread_id = ANY(%s) "
                        "ORDER BY thread_id, checkpoint_ns, checkpoint_id"
                    ),
                    "checkpoint_blobs": sql.SQL(
                        "SELECT thread_id, checkpoint_ns, channel, version, type, md5(blob) "
                        "FROM {}.{} WHERE thread_id = ANY(%s) "
                        "ORDER BY thread_id, checkpoint_ns, channel, version"
                    ),
                    "checkpoint_writes": sql.SQL(
                        "SELECT thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, "
                        "type, md5(blob) FROM {}.{} WHERE thread_id = ANY(%s) "
                        "ORDER BY thread_id, checkpoint_ns, checkpoint_id, task_id, idx"
                    ),
                }
                for table_name, statement in query_specs.items():
                    result = await connection.execute(
                        statement.format(quoted_schema, sql.Identifier(table_name)),
                        (flag_scope_threads,),
                    )
                    checkpoint_rows[table_name] = await result.fetchall()
            return {
                "sessions": sessions,
                "messages": messages,
                "audit": audits,
                **checkpoint_rows,
            }

        def flag_snapshot_hash(snapshot: dict[str, Any]) -> str:
            return hashlib.sha256(
                json.dumps(snapshot, sort_keys=True, default=str, separators=(",", ":")).encode()
            ).hexdigest()

        flag_before = await flag_durable_snapshot("before_flag_on")
        os.environ["AGENT_CONSOLE_ENABLED"] = "true"
        get_settings.cache_clear()
        set_stage("scenario4_flag_on_app_rebuild")
        import httpx  # noqa: PLC0415 — runtime acceptance client

        from app.main import create_app  # noqa: PLC0415 — build real app after each flag change

        enabled_app = create_app()
        enabled_transport = httpx.ASGITransport(app=enabled_app)
        enabled_probe_headers = {
            "x-agent-console": "synthetic-acceptance",
            "origin": "http://acceptance.invalid",
        }
        enabled_http_statuses: list[int] = []
        set_stage("scenario4_flag_on_route_probes")
        async with httpx.AsyncClient(
            transport=enabled_transport, base_url="http://acceptance.invalid"
        ) as client:
            enabled_console = await client.get("/console/")
            enabled_probe_paths = (
                ("GET", "/api/v2/agent-saul/agui/bootstrap", None),
                (
                    "POST",
                    "/api/v2/agent-saul/agui/runs",
                    {
                        "threadId": str(uuid4()),
                        "runId": str(uuid4()),
                        "messages": [],
                        "state": {"allowedDocIds": ["synthetic-document"]},
                    },
                ),
                ("GET", "/api/v2/agent-saul/sessions", None),
                (
                    "GET",
                    f"/api/v2/agent-saul/sessions/{thread_id}/transcript",
                    None,
                ),
                (
                    "GET",
                    f"/api/v2/agent-saul/sessions/{thread_id}/export",
                    None,
                ),
            )
            for method, path, payload in enabled_probe_paths:
                response = await client.request(
                    method,
                    path,
                    json=payload,
                    headers=enabled_probe_headers,
                )
                enabled_http_statuses.append(response.status_code)
        flag_on_passed = enabled_console.status_code == 200 and all(
            status != 404 for status in enabled_http_statuses
        )

        os.environ["AGENT_CONSOLE_ENABLED"] = "false"
        get_settings.cache_clear()
        set_stage("scenario4_flag_off_app_rebuild")
        disabled_app = create_app()
        disabled_transport = httpx.ASGITransport(app=disabled_app)
        rollback_uuid = uuid4()
        run_request = {
            "threadId": str(rollback_uuid),
            "runId": str(uuid4()),
            "messages": [],
            "state": {"allowedDocIds": ["synthetic-document"]},
        }
        rollback_paths = (
            ("GET", "/console/", None),
            ("GET", "/console/assets/acceptance.js", None),
            ("GET", "/api/v2/agent-saul/agui/bootstrap", None),
            ("POST", "/api/v2/agent-saul/agui/runs", run_request),
            ("GET", "/api/v2/agent-saul/sessions", None),
            (
                "GET",
                f"/api/v2/agent-saul/sessions/{rollback_thread}/transcript",
                None,
            ),
            (
                "GET",
                f"/api/v2/agent-saul/sessions/{rollback_thread}/export",
                None,
            ),
        )
        rollback_statuses: list[int] = []
        set_stage("scenario4_flag_off_http_probes")
        async with httpx.AsyncClient(
            transport=disabled_transport, base_url="http://acceptance.invalid"
        ) as client:
            for method, path, payload in rollback_paths:
                response = await client.request(method, path, json=payload)
                rollback_statuses.append(response.status_code)
        flag_before_ws = await flag_durable_snapshot("before_legacy_ws")
        flag_http_no_mutation = flag_before == flag_before_ws

        # Exercise the unchanged legacy WebSocket route through FastAPI's
        # dependency graph, production WebSocketSessionTransport, and the same
        # service/checkpointer/transcript/Redis boundaries as the SSE path.
        from app.features.agent_saul.adapters.inbound.http.dependencies import (  # noqa: PLC0415 — route overrides only synthetic adapters
            get_agent_saul_deps_ws,
            get_agent_saul_ws_security_context,
            get_document_content_source_ws,
        )
        from app.features.agent_saul.application.runtime import (  # noqa: PLC0415 — synthetic runtime bundle override
            AgentSaulDeps,
        )
        from app.features.auth.adapters.inbound.http.dependencies import (  # noqa: PLC0415 — route overrides only synthetic identity
            get_current_websocket_authorization_context,
            get_tenant_membership_service,
        )
        from app.features.auth.adapters.outbound.security.websocket import (  # noqa: PLC0415 — production WS security boundary
            build_websocket_security_service,
        )
        from app.features.auth.application.dto.authentication import (  # noqa: PLC0415 — synthetic websocket account
            AuthAccount,
        )
        from app.features.auth.application.dto.authorization import (  # noqa: PLC0415 — synthetic authorized principal
            AuthorizationContext,
        )
        from app.features.auth.application.dto.token_claims import (  # noqa: PLC0415 — synthetic websocket claims
            TokenClaims,
        )
        from app.features.documents.adapters.inbound.http.dependencies import (  # noqa: PLC0415 — route override only synthetic capability
            get_document_authorization_ws,
        )

        claims = TokenClaims(
            sub="synthetic-user",
            jti=f"agui-{uuid4()}",
            sid=None,
            role="user",
            permissions=[],
            token_type="access",  # noqa: S106 — synthetic protocol discriminator, not a secret
        )
        account = AuthAccount.model_construct(id="synthetic-user")
        websocket_authorization = AuthorizationContext(
            claims=claims,
            account=account,
            authoritative_tenant_id="synthetic-tenant",
            authoritative_legal_roles=(LegalRole.REVIEWER,),
            authoritative_self_review_allowed=True,
            authoritative_role_revision=2,
            allowed_doc_ids=("synthetic-document",),
            allowed_operations=("read",),
            capabilities=("synthetic",),
        )
        websocket_settings = get_settings()
        websocket_security = await build_websocket_security_service(None, websocket_settings, None)
        websocket_origin = websocket_settings.FRONTEND_URL
        security_context = websocket_security.build_context(
            claims=claims,
            origin=websocket_origin,
            connection_id=f"agui-{uuid4()}",
            tenant_id="synthetic-tenant",
        )

        class SyntheticMembershipService:
            @staticmethod
            async def get_live_authorization(*, tenant_id: str, user_id: str) -> Any:
                _ = tenant_id, user_id
                return Success(((LegalRole.REVIEWER,), True, 2))

        websocket_membership = SyntheticMembershipService()
        websocket_deps = AgentSaulDeps(
            graph=acceptance_graph,
            checkpointer=checkpointer,
            redis=redis,
            session_factory=session_factory,
        )
        disabled_app.state.websocket_security = websocket_security
        disabled_app.dependency_overrides[get_agent_saul_deps_ws] = lambda: websocket_deps
        disabled_app.dependency_overrides[get_agent_saul_ws_security_context] = lambda: (
            security_context
        )
        disabled_app.dependency_overrides[get_current_websocket_authorization_context] = lambda: (
            websocket_authorization
        )
        disabled_app.dependency_overrides[get_document_authorization_ws] = lambda: (
            websocket_authorization
        )
        disabled_app.dependency_overrides[get_document_content_source_ws] = lambda: source
        disabled_app.dependency_overrides[get_tenant_membership_service] = lambda: (
            websocket_membership
        )

        graph_modes[rollback_thread] = "complete"
        producer_started[rollback_thread] = asyncio.Event()
        resumed_inside_node[rollback_thread] = asyncio.Event()
        rollback_key = lock_key(rollback_thread)
        redis_keys.add(rollback_key)
        redis_key_labels[rollback_key] = "legacy_websocket"
        ws_messages = [
            {
                "type": "start",
                "thread_id": rollback_thread,
                "allowed_doc_ids": ["synthetic-document"],
                "primary_doc_id": "synthetic-document",
                "user_query": "synthetic legacy websocket acceptance",
            },
            {"type": "resume", "thread_id": rollback_thread, "action": "approve"},
        ]
        ws_inbound = iter(
            [
                {"type": "websocket.connect"},
                *(
                    {"type": "websocket.receive", "text": json.dumps(message)}
                    for message in ws_messages
                ),
            ]
        )
        ws_outbound: list[dict[str, Any]] = []

        async def ws_receive() -> dict[str, Any]:
            try:
                return next(ws_inbound)
            except StopIteration:
                return {"type": "websocket.disconnect", "code": 1000}

        async def ws_send(message: Mapping[str, Any]) -> None:
            if message.get("type") == "websocket.send" and isinstance(message.get("text"), str):
                payload = json.loads(message["text"])
                if isinstance(payload, dict):
                    ws_outbound.append(payload)

        ws_scope = {
            "type": "websocket",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "scheme": "ws",
            "path": f"/api/v2/agent-saul/ws/{rollback_thread}",
            "raw_path": f"/api/v2/agent-saul/ws/{rollback_thread}".encode(),
            "query_string": b"",
            "headers": [(b"origin", websocket_origin.encode())],
            "client": ("127.0.0.1", 50001),
            "server": ("127.0.0.1", 8000),
            "subprotocols": [],
            "app": disabled_app,
        }
        set_stage("scenario4_legacy_ws_asgi_run")
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        await asyncio.wait_for(disabled_app(ws_scope, ws_receive, ws_send), timeout=120)
        websocket_security.close()
        ws_frame_types = [str(frame.get("type")) for frame in ws_outbound]
        set_stage("scenario4_legacy_ws_projection_check")
        async with session_factory() as session:
            await _assert_generated_schema(await session.connection(), schema)
            ws_session_row = (
                await session.execute(
                    select(ChatSession.status, ChatSession.tenant_id).where(
                        ChatSession.session_id == rollback_thread
                    )
                )
            ).one_or_none()
            ws_message_rows = (
                await session.execute(
                    select(
                        ChatMessage.role,
                        ChatMessage.user_id,
                        ChatMessage.source_checkpoint_id,
                        ChatMessage.kind,
                    ).where(ChatMessage.session_id == rollback_thread)
                )
            ).all()
        flag_after_ws = await flag_durable_snapshot("after_legacy_ws")
        unchanged_thread_ids = {
            disconnect_thread,
            resume_thread,
            overflow_thread,
            terminal_thread,
        }
        ws_other_sessions_unchanged = [
            row for row in flag_before_ws["sessions"] if row[0] != rollback_thread
        ] == [row for row in flag_after_ws["sessions"] if row[0] != rollback_thread]
        ws_other_messages_unchanged = [
            row for row in flag_before_ws["messages"] if row[0] != rollback_thread
        ] == [row for row in flag_after_ws["messages"] if row[0] != rollback_thread]
        ws_audit_unchanged = flag_before_ws["audit"] == flag_after_ws["audit"]
        ws_other_checkpoints_unchanged = all(
            [row for row in flag_before_ws[group] if row[0] in unchanged_thread_ids]
            == [row for row in flag_after_ws[group] if row[0] in unchanged_thread_ids]
            for group in ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
        )
        ws_new_sessions = [row for row in flag_after_ws["sessions"] if row[0] == rollback_thread]
        ws_new_messages = [row for row in flag_after_ws["messages"] if row[0] == rollback_thread]
        ws_new_checkpoint_rows = sum(
            row[0] == rollback_thread
            for group in ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
            for row in flag_after_ws[group]
        )
        ws_only_expected_mutations = (
            flag_http_no_mutation
            and ws_other_sessions_unchanged
            and ws_other_messages_unchanged
            and ws_audit_unchanged
            and ws_other_checkpoints_unchanged
            and not any(row[0] == rollback_thread for row in flag_before_ws["sessions"])
            and not any(row[0] == rollback_thread for row in flag_before_ws["messages"])
            and len(ws_new_sessions) == 1
            and len(ws_new_messages) == 2
            and ws_new_checkpoint_rows > 0
        )
        ws_lock_released = await redis.exists(rollback_key) == 0
        ws_projection_complete = (
            ws_frame_types
            == ["token", "token", "node_start", "token", "token", "token", "node_end", "done"]
            and ws_session_row is not None
            and ws_session_row[0] == "completed"
            and ws_session_row[1] == "synthetic-tenant"
            and len(ws_message_rows) == 2
            and all(
                row.user_id == "synthetic-user" and bool(row.source_checkpoint_id)
                for row in ws_message_rows
            )
            and ws_lock_released
        )
        flag_off_passed = (
            all(status == 404 for status in rollback_statuses)
            and ws_projection_complete
            and ws_only_expected_mutations
        )
        evidence.record_scenario(
            "flag_off_rebuild_hides_http_surfaces_and_legacy_ws_completes",
            flag_on_passed and flag_off_passed,
            elapsed_ms=(perf_counter() - scenario_started) * 1000,
            safe_hash=hashlib.sha256(
                json.dumps(
                    [rollback_statuses, ws_frame_types, len(ws_message_rows), ws_session_row],
                    sort_keys=True,
                    default=str,
                ).encode()
            ).hexdigest(),
            flag_on_console_status=enabled_console.status_code,
            flag_on_http_statuses=enabled_http_statuses,
            flag_on_surfaces_reached=True,
            flag_on_all_expected_paths_not_found=all(
                status != 404 for status in enabled_http_statuses
            ),
            flag_off_http_statuses=rollback_statuses,
            flag_off_http_paths=[path for _, path, _ in rollback_paths],
            legacy_ws_projection_complete=ws_projection_complete,
            legacy_ws_frame_types=ws_frame_types,
            legacy_ws_message_rows=len(ws_message_rows),
            legacy_ws_lock_released=ws_lock_released,
            legacy_ws_timeout_seconds=120,
            flag_http_no_durable_mutation=flag_http_no_mutation,
            only_expected_ws_durable_mutations=ws_only_expected_mutations,
            prior_synthetic_rows_unchanged=(
                ws_other_sessions_unchanged
                and ws_other_messages_unchanged
                and ws_audit_unchanged
                and ws_other_checkpoints_unchanged
            ),
            durable_snapshot_before_hash=flag_snapshot_hash(flag_before_ws),
            durable_snapshot_after_hash=flag_snapshot_hash(flag_after_ws),
            durable_rows_before={name: len(rows) for name, rows in flag_before_ws.items()},
            durable_rows_after={name: len(rows) for name, rows in flag_after_ws.items()},
            new_ws_session_rows=len(ws_new_sessions),
            new_ws_message_rows=len(ws_new_messages),
            new_ws_checkpoint_rows=ws_new_checkpoint_rows,
            durable_session_status=ws_session_row[0] if ws_session_row else None,
            only_synthetic_message_provenance=all(
                row.user_id == "synthetic-user" and bool(row.source_checkpoint_id)
                for row in ws_message_rows
            ),
        )
        evidence.record("agui_8_5", flag_on_passed and flag_off_passed)
        set_stage("scenario9_7_scoped_read_graph_and_queued_status")
        scenario_started = perf_counter()
        from app.features.agent_saul.adapters.outbound.documents.document_source import (  # noqa: PLC0415 — real Postgres read adapter
            PostgresDocumentContentSource,
        )
        from app.features.agent_saul.application.reconcile import (  # noqa: PLC0415 — production read graph
            build_saul_read_graph,
        )
        from app.features.agent_saul.graph.nodes import (  # noqa: PLC0415 — legacy source adapter seam
            _fetch_canonical_chunks,  # noqa: PLC2701 — exercise the production compatibility seam
        )
        from app.features.agent_saul.graph.state import (  # noqa: PLC0415 — real v7 hydration
            STATE_SCHEMA_VERSION,
            hydrate_state,
        )

        legacy_thread = f"{thread_id}-legacy-v7"
        queued_thread = f"{thread_id}-queued-read"
        legacy_key = lock_key(legacy_thread)
        queued_key = lock_key(queued_thread)
        redis_keys.update((legacy_key, queued_key))
        redis_key_labels[legacy_key] = "legacy_v7_checkpoint"
        redis_key_labels[queued_key] = "queued_read_only_preflight"
        audit_fixture = AuditLog(
            entity_type="agent_saul_run",
            entity_id=legacy_thread,
            action="synthetic_acceptance_fixture",
            user_id="synthetic-user",
            changes={"fixture": True},
            metadata_={"tenant_id": "synthetic-tenant"},
        )
        async with session_factory.begin() as session:
            await _assert_generated_schema(await session.connection(), schema)
            session.add(audit_fixture)

        async def schema_snapshot(  # noqa: PLR0914 — report groups multiple schema boundaries
            thread_ids: list[str],
        ) -> dict[str, Any]:
            nonlocal current_stage
            async with await AsyncConnection.connect(scoped_dsn) as connection:
                await _assert_generated_schema(connection, schema)
                table_names = (
                    "chat_sessions",
                    "chat_messages",
                    "audit_logs",
                    "checkpoints",
                    "checkpoint_blobs",
                    "checkpoint_writes",
                    "checkpoint_migrations",
                    "documents",
                    "chunks",
                )
                for table_name in table_names:
                    set_stage(f"scenario9_7_snapshot_table_check_{table_name}")
                    check = await connection.execute(
                        sql.SQL("SELECT to_regclass({})").format(
                            sql.Literal(f"{schema}.{table_name}")
                        )
                    )
                    table_row = await check.fetchone()
                    if table_row is None or table_row[0] is None:
                        _raise_acceptance_error(
                            "required acceptance table is absent from generated schema"
                        )

                async def rows(
                    label: str,
                    statement: Any,
                    params: tuple[Any, ...],
                ) -> list[tuple[Any, ...]]:
                    nonlocal current_stage
                    set_stage(f"scenario9_7_snapshot_{label}")
                    result = await connection.execute(statement, params)
                    return await result.fetchall()

                quoted_schema = sql.Identifier(schema)
                tenant_rows = await rows(
                    "tenant_sessions",
                    sql.SQL(
                        "SELECT session_id, user_id, tenant_id, document_scope, status, "
                        "last_checkpoint_id FROM {}.{} WHERE tenant_id = %s ORDER BY session_id"
                    ).format(quoted_schema, sql.Identifier("chat_sessions")),
                    ("synthetic-tenant",),
                )
                provenance_rows = await rows(
                    "provenance_messages",
                    sql.SQL(
                        "SELECT m.session_id, m.user_id, m.role::text, m.kind, m.source_key, "
                        "m.source_checkpoint_id, m.turn_seq, m.ordinal, m.content, "
                        "m.extra_metadata FROM {}.{} AS m JOIN {}.{} AS s "
                        "ON s.session_id = m.session_id WHERE s.tenant_id = %s "
                        "ORDER BY m.session_id, m.turn_seq, m.ordinal, m.id"
                    ).format(
                        quoted_schema,
                        sql.Identifier("chat_messages"),
                        quoted_schema,
                        sql.Identifier("chat_sessions"),
                    ),
                    ("synthetic-tenant",),
                )
                audit_rows = await rows(
                    "audit",
                    sql.SQL(
                        "SELECT id::text, entity_type, entity_id, action, user_id, changes, "
                        "metadata_, created_at::text FROM {}.{} WHERE user_id = %s "
                        "OR entity_id = ANY(%s) OR entity_id = %s ORDER BY id"
                    ).format(quoted_schema, sql.Identifier("audit_logs")),
                    ("synthetic-user", thread_ids, "synthetic-tenant"),
                )
                checkpoint_rows = await rows(
                    "checkpoints",
                    sql.SQL(
                        "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
                        "type, md5(checkpoint::text), metadata::text FROM {}.{} "
                        "WHERE thread_id = ANY(%s) ORDER BY thread_id, checkpoint_ns, checkpoint_id"
                    ).format(quoted_schema, sql.Identifier("checkpoints")),
                    (thread_ids,),
                )
                blob_rows = await rows(
                    "checkpoint_blobs",
                    sql.SQL(
                        "SELECT thread_id, checkpoint_ns, channel, version, type, md5(blob) "
                        "FROM {}.{} WHERE thread_id = ANY(%s) "
                        "ORDER BY thread_id, checkpoint_ns, channel, version"
                    ).format(quoted_schema, sql.Identifier("checkpoint_blobs")),
                    (thread_ids,),
                )
                write_rows = await rows(
                    "checkpoint_writes",
                    sql.SQL(
                        "SELECT thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, "
                        "type, md5(blob) FROM {}.{} WHERE thread_id = ANY(%s) "
                        "ORDER BY thread_id, checkpoint_ns, checkpoint_id, task_id, idx"
                    ).format(quoted_schema, sql.Identifier("checkpoint_writes")),
                    (thread_ids,),
                )
                migration_rows = await rows(
                    "checkpoint_migrations",
                    sql.SQL("SELECT v FROM {}.{} ORDER BY v").format(
                        quoted_schema, sql.Identifier("checkpoint_migrations")
                    ),
                    (),
                )
                document_rows = await rows(
                    "queued_document",
                    sql.SQL(
                        "SELECT id::text, tenant_id, user_id, status, content_hash "
                        "FROM {}.{} WHERE id = %s ORDER BY id"
                    ).format(quoted_schema, sql.Identifier("documents")),
                    (document_id,),
                )
                chunk_rows = await rows(
                    "chunk_provenance",
                    sql.SQL(
                        "SELECT id::text, document_id::text, tenant_id, user_id, document_version, "
                        "contract_index, chunk_index, chunk_kind, pipeline_version, "
                        "graphiti_verified, quality_warnings, deleted_at::text "
                        "FROM {}.{} WHERE document_id = %s ORDER BY id"
                    ).format(quoted_schema, sql.Identifier("chunks")),
                    (document_id,),
                )

            selected_rows = {
                "tenant_sessions": tenant_rows,
                "provenance_messages": provenance_rows,
                "audit": audit_rows,
                "checkpoints": checkpoint_rows,
                "checkpoint_blobs": blob_rows,
                "checkpoint_writes": write_rows,
                "checkpoint_migrations": migration_rows,
                "queued_document": document_rows,
                "chunk_provenance": chunk_rows,
            }
            counts = {name: len(value) for name, value in selected_rows.items()}
            hashes = {
                name: hashlib.sha256(
                    json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()
                ).hexdigest()
                for name, value in selected_rows.items()
            }
            return {"counts": counts, "hashes": hashes}

        scoped_threads = [
            thread_id,
            disconnect_thread,
            resume_thread,
            overflow_thread,
            rollback_thread,
            legacy_thread,
            queued_thread,
        ]
        set_stage("scenario9_7_before_schema_snapshot")
        before_9_7 = await schema_snapshot(scoped_threads)
        v7_state = {
            "schema_version": 7,
            "doc_id": str(document_id),
            "user_id": "synthetic-user",
            "thread_id": legacy_thread,
            "tenant_id": "synthetic-tenant",
            "legal_roles": [LegalRole.REVIEWER.value],
        }
        legacy_config = {"configurable": {"thread_id": legacy_thread}}
        set_stage("scenario9_7_legacy_v7_checkpoint_write")
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        _ = await acceptance_graph.aupdate_state(legacy_config, v7_state)
        read_graph = build_saul_read_graph(checkpointer)
        set_stage("scenario9_7_legacy_v7_read_graph")
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        legacy_snapshot = await read_graph.aget_state(cast("Any", legacy_config))
        legacy_values = dict(legacy_snapshot.values)
        hydrated_values = hydrate_state(legacy_values)
        v7_hydration_passed = (
            legacy_values.get("schema_version") == 7
            and legacy_values.get("doc_id") == str(document_id)
            and hydrated_values.get("schema_version") == STATE_SCHEMA_VERSION
            and hydrated_values.get("allowed_doc_ids") == [str(document_id)]
            and hydrated_values.get("primary_doc_id") == str(document_id)
            and legacy_values.get("schema_version") == 7
        )

        class SyntheticLegacyRetrievalSource:
            def __init__(self) -> None:
                self.received: dict[str, Any] = {}

            async def fetch_canonical_chunks(
                self, *, user_id: str, allowed_doc_ids: tuple[str, ...]
            ) -> Any:
                self.received = {"user_id": user_id, "allowed_doc_ids": allowed_doc_ids}
                return Success(("synthetic-legacy-chunk",))

        legacy_source = SyntheticLegacyRetrievalSource()
        set_stage("scenario9_7_legacy_retrieval_adapter")
        legacy_result = await _fetch_canonical_chunks(
            legacy_source,
            user_id="synthetic-user",
            doc_ids=(str(document_id),),
            tenant_id="synthetic-tenant",
        )
        legacy_adapter_passed = (
            legacy_result is not None
            and legacy_result.unwrap() == ("synthetic-legacy-chunk",)
            and legacy_source.received
            == {"user_id": "synthetic-user", "allowed_doc_ids": (str(document_id),)}
        )

        queued_source = PostgresDocumentContentSource(session_factory)
        set_stage("scenario9_7_queued_status_read")
        async with session_factory() as session:
            await _assert_generated_schema(await session.connection(), schema)
        queued_readiness = await queued_source.check_readiness(
            user_id="synthetic-user",
            doc_id=str(document_id),
            tenant_id="synthetic-tenant",
        )
        queued_service = make_service(
            queued_thread,
            SSERunSink(queued_thread, f"run-queued-{uuid4()}"),
            role_revision=2,
            current_source=queued_source,
            allowed_doc_ids=(str(document_id),),
        )
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        queued_preflight = await queued_service.prepare_run(
            StartSessionCommand(
                doc_id=str(document_id),
                primary_doc_id=str(document_id),
                allowed_doc_ids=[str(document_id)],
                user_query="synthetic queued status read",
            )
        )
        queued_status = (
            queued_readiness.unwrap().status
            if not isinstance(queued_readiness, Failure)
            else "unavailable"
        )
        queued_preflight_refused = isinstance(queued_preflight, Failure)
        set_stage("scenario9_7_queued_read_only_checkpoint")
        await _assert_checkpointer_pool_schema(checkpointer, schema)
        queued_checkpoint = await read_graph.aget_state(
            cast("Any", {"configurable": {"thread_id": queued_thread}})
        )
        queued_read_only = (
            queued_status == "not_ready"
            and queued_preflight_refused
            and not queued_checkpoint.values
            and await redis.exists(queued_key) == 0
        )
        set_stage("scenario9_7_after_schema_snapshot")
        after_9_7 = await schema_snapshot(scoped_threads)
        expected_read_only_hashes_unchanged = all(
            before_9_7["hashes"][name] == after_9_7["hashes"][name]
            for name in (
                "tenant_sessions",
                "provenance_messages",
                "chunk_provenance",
                "audit",
                "queued_document",
            )
        )
        checkpoint_migration_observed = (
            after_9_7["counts"]["checkpoints"] > before_9_7["counts"]["checkpoints"]
            and after_9_7["counts"]["checkpoint_blobs"] >= before_9_7["counts"]["checkpoint_blobs"]
            and after_9_7["hashes"]["checkpoints"] != before_9_7["hashes"]["checkpoints"]
        )
        harden_9_7_passed = all(
            (
                v7_hydration_passed,
                legacy_adapter_passed,
                queued_read_only,
                expected_read_only_hashes_unchanged,
                checkpoint_migration_observed,
                await redis.exists(legacy_key) == 0,
                await redis.exists(queued_key) == 0,
            )
        )
        harden_safe_hash = hashlib.sha256(
            json.dumps(
                [
                    before_9_7,
                    after_9_7,
                    legacy_values.get("schema_version"),
                    hydrated_values.get("schema_version"),
                ],
                sort_keys=True,
                default=str,
            ).encode()
        ).hexdigest()
        evidence.record_scenario(
            "harden_9_7_schema_scoped_legacy_hydration_and_read_only_preflight",
            harden_9_7_passed,
            elapsed_ms=(perf_counter() - scenario_started) * 1000,
            safe_hash=harden_safe_hash,
            v7_checkpoint_hydrated=v7_hydration_passed,
            legacy_retrieval_adapter=legacy_adapter_passed,
            queued_document_status=queued_status,
            queued_prepare_run_refused_read_only=queued_read_only,
            expected_read_only_hashes_unchanged=expected_read_only_hashes_unchanged,
            checkpoint_migration_observed=checkpoint_migration_observed,
            before_schema_scoped=before_9_7,
            after_schema_scoped=after_9_7,
        )
        evidence.record("harden_9_7", harden_9_7_passed)
    except Exception as exc:  # noqa: BLE001 — safe JSON boundary; exception text may contain DSNs
        safe_facts: dict[str, Any] = {}
        boundary_checks = getattr(exc, "checks", None)
        if isinstance(boundary_checks, dict) and all(
            isinstance(value, bool) for value in boundary_checks.values()
        ):
            safe_facts["schema_boundary_checks"] = boundary_checks
        evidence.record(
            "runner",
            False,
            error_type=type(exc).__name__,
            error_tree=_safe_exception_tree(exc),
            stage=current_stage,
            error_shape=_safe_error_shape(exc),
            **safe_facts,
        )
        required_scenarios = (
            "asgi_disconnect_cancels_owned_phase",
            "fresh_authorization_resumes_retained_checkpoint",
            "sse_24_frame_5_second_overflow_cancels_and_resumes",
            "terminal_non_retryable_final_report_missing_is_durable",
            "flag_off_rebuild_hides_http_surfaces_and_legacy_ws_completes",
            "harden_9_7_schema_scoped_legacy_hydration_and_read_only_preflight",
        )
        for name in required_scenarios:
            if name not in evidence.scenarios:
                evidence.record_scenario(
                    name,
                    False,
                    elapsed_ms=0,
                    safe_hash=None,
                    blocker_stage=current_stage,
                    blocker_type=type(exc).__name__,
                )
        for clause in ("agui_3_12", "agui_3_16", "agui_6_9", "agui_8_5", "harden_9_7"):
            if clause not in evidence.checks:
                evidence.record(
                    clause,
                    False,
                    blocker_stage=current_stage,
                    blocker_type=type(exc).__name__,
                )
    finally:
        if original_console_flag is None:
            os.environ.pop("AGENT_CONSOLE_ENABLED", None)
        else:
            os.environ["AGENT_CONSOLE_ENABLED"] = original_console_flag
        get_settings.cache_clear()
        for sink in sinks:
            try:
                await sink.stop()
            except Exception:  # noqa: BLE001 — best-effort task cleanup before key verification
                evidence.cleanup["sse_sink_stopped"] = False
        if sinks and "sse_sink_stopped" not in evidence.cleanup:
            evidence.cleanup["sse_sink_stopped"] = True
        if lock is not None and lock.is_held:
            try:
                await lock.release()
            except Exception:  # noqa: BLE001 — cleanup keeps progressing without endpoint details
                evidence.cleanup["base_lock_release_attempted"] = False
        if redis is not None:
            try:
                present_keys = [key for key in redis_keys if await redis.exists(key) == 1]
                evidence.cleanup["all_scenario_locks_released_before_cleanup"] = not present_keys
                present_labels = [redis_key_labels[key] for key in present_keys]
                if present_keys:
                    # These invocation-generated exact names are the entire cleanup target.
                    await redis.delete(*present_keys)
                remaining_keys = [key for key in redis_keys if await redis.exists(key) == 1]
                remaining_labels = [redis_key_labels[key] for key in remaining_keys]
                evidence.cleanup["exact_redis_key_absent"] = not remaining_keys
                evidence.record(
                    "redis_exact_key_cleanup",
                    not remaining_keys,
                    scenario_keys_present_before_cleanup=present_labels,
                    scenario_keys_remaining_after_cleanup=remaining_labels,
                )
            except Exception:  # noqa: BLE001 — redact Redis endpoint details
                evidence.cleanup["exact_redis_key_absent"] = False
                evidence.cleanup["all_scenario_locks_released_before_cleanup"] = False
            finally:
                try:
                    await redis.aclose()
                except Exception:  # noqa: BLE001 — continue to PostgreSQL cleanup
                    evidence.cleanup["redis_client_closed"] = False
                else:
                    evidence.cleanup["redis_client_closed"] = True
        else:
            evidence.cleanup["exact_redis_key_absent"] = True
        if engine is not None:
            try:
                await engine.dispose()
            except Exception:  # noqa: BLE001 — continue to PostgreSQL cleanup
                evidence.cleanup["orm_engine_closed"] = False
            else:
                evidence.cleanup["orm_engine_closed"] = True
        if checkpointer is not None:
            try:
                result = await teardown_langgraph_checkpointer(checkpointer)
            except Exception:  # noqa: BLE001 — continue to PostgreSQL cleanup
                evidence.cleanup["checkpointer_closed"] = False
            else:
                evidence.cleanup["checkpointer_closed"] = result.value == "pool_closed"
        if schema_created:
            try:
                async with await AsyncConnection.connect(admin_dsn, autocommit=True) as connection:
                    await connection.execute(
                        sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
                    )
                    exists = await connection.execute(
                        "SELECT EXISTS (SELECT 1 FROM information_schema.schemata WHERE schema_name = %s)",
                        (schema,),
                    )
                    remaining = await exists.fetchone()
                    evidence.cleanup["schema_absent"] = remaining is not None and not bool(
                        remaining[0]
                    )
            except Exception:  # noqa: BLE001 — never serialize driver diagnostics
                evidence.cleanup["schema_absent"] = False
        else:
            evidence.cleanup["schema_absent"] = True

    result = {
        "utility": "agui_rollout_acceptance",
        "environment": os.environ.get("ENVIRONMENT"),
        "scope": "synthetic_dev_only",
        "checks": evidence.checks,
        "scenarios": evidence.scenarios,
        "cleanup": evidence.cleanup,
        "rollout_tasks_markable": {
            name: evidence.checks.get(name, {}).get("passed", False)
            for name in ("agui_3_12", "agui_3_16", "agui_6_9", "agui_8_5", "harden_9_7")
        },
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))  # noqa: T201 — safe JSON is the CLI artifact
    all_clean = all(evidence.cleanup.values())
    all_clauses_passed = all(
        evidence.checks.get(name, {}).get("passed", False)
        for name in ("agui_3_12", "agui_3_16", "agui_6_9", "agui_8_5", "harden_9_7")
    )
    return 0 if all_clean and all_clauses_passed else 1


def main() -> None:
    try:
        code = asyncio.run(_run())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 — do not leak configured endpoint details
        print(  # noqa: T201 — safe JSON refusal result; exception text is omitted
            json.dumps(
                {"utility": "agui_rollout_acceptance", "error_type": type(exc).__name__},
                separators=(",", ":"),
            )
        )
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
