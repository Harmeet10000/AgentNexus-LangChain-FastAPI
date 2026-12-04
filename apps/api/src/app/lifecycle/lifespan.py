"""Application lifespan management."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import redis
from celery import Celery
from fastapi import FastAPI
from kombu.exceptions import OperationalError
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from neo4j import AsyncDriver
from neo4j.exceptions import ConfigurationError, GqlError, ServiceUnavailable
from playwright.async_api import Error as PlaywrightError
from redis.asyncio import Redis
from redis_fastapi import get_async_redis
from starlette.requests import Request

from app.capabilities.ai.generation import LangChainTextGenerator
from app.capabilities.ai.llm import build_chat_model
from app.features.auth.adapters.outbound.mongodb.account_repository import (
    RedisRefreshTokenRepository,
)
from app.features.auth.adapters.outbound.mongodb.models import UserDocument
from app.features.auth.adapters.outbound.security.websocket import build_websocket_security_service
from app.features.auth.application.token_audit_log import TokenAuditLog
from app.features.billing.providers import RazorpayBillingProvider
from app.features.crawler.adapters.outbound.crawl4ai.connection import (
    close_crawl4ai_crawler,
    create_crawl4ai_crawler,
)
from app.features.documents.module import build_evidence_service
from app.features.health.adapters.outbound.neo4j.probe import check_cognee, check_graphiti
from app.features.health.application.dto.result import DependencyHealth
from app.features.health.module import build_startup_probes
from app.lifecycle.graphs import (
    graphiti_service,
    provide_langgraph_checkpointer,
    provide_retrieval_engine,
    provide_saul_graph,
)
from app.mcp.client.manager import build_mcp_client_manager
from app.mcp.mcp import close_mcp_client_manager
from app.mcp.server.tools import bind_mcp_client_manager
from app.platform.broker.celery_producer import DirectPublicationAdapter, celery_app
from app.platform.config import get_settings
from app.platform.db.checkpointer import teardown_langgraph_checkpointer
from app.platform.db.mongodb import close_mongo_client, create_mongo_client
from app.platform.db.neo4j import close_neo4j_driver, init_neo4j
from app.platform.db.postgres import close_db_engine, init_db
from app.platform.db.redis import close_redis_client
from app.platform.graph.cognee import (
    CogneeDimensionMismatchError,
    CogneeSetupError,
    setup_cognee,
)
from app.platform.graph.graphiti import (
    close_graphiti,
    setup_graphiti,
    setup_graphiti_indices,
)
from app.platform.http.client import close_httpx_client, create_httpx_client
from app.platform.http.middleware import initialize_fastapi_guard
from app.platform.messaging import JobBus
from app.platform.observability import shutdown_otel
from app.platform.observability.logging import logger
from app.platform.outbox.factory import create_outbox_relay
from app.platform.outbox.writer import PostgresOutboxAdapter
from app.platform.resilience.circuit_breaker import CircuitBreakerService, RedisCircuitBreakerStore
from app.platform.search.tavily import close_tavily_http_client, create_tavily_http_client
from app.utils import ServiceUnavailableException
from app.utils.storage import create_object_store

if TYPE_CHECKING:
    from graphiti_core import Graphiti


async def setup_redis(app: FastAPI) -> Redis | None:
    """Get the SDK-managed Redis client and verify its connection."""
    try:
        client = await get_async_redis(Request({"type": "http", "app": app}))
        if not isinstance(client, Redis):
            msg = "Redis Cluster mode is not supported by the application Redis adapter"
            raise TypeError(msg)
        await client.ping()
    except (ConnectionError, TimeoutError, OSError, redis.exceptions.RedisError) as exc:
        logger.bind(component="redis", error=str(exc)).warning(
            "Redis startup failed, continuing without cache"
        )
        return None

    logger.info("Redis connected")
    return client


async def setup_mongodb(
    uri: str, db_name: str, document_models: list[type]
) -> tuple[AsyncIOMotorClient[Any], AsyncIOMotorDatabase[Any]] | None:
    """Initialize MongoDB with health check."""
    try:
        mongo_client, db = await create_mongo_client(
            uri=uri,
            db_name=db_name,
            document_models=document_models,
        )
        await mongo_client.admin.command(command="ping")
        server_info = await mongo_client.server_info()
    except (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
        logger.bind(component="mongodb", error=str(exc)).warning(
            "MongoDB startup failed, continuing without document store"
        )
        return None

    logger.info(
        "MongoDB connected",
        database=db_name,
        version=server_info.get("version", "unknown"),
    )
    return mongo_client, db


async def setup_neo4j() -> AsyncDriver | None:
    """Initialize Neo4j with connectivity verification."""
    try:
        neo4j_driver = await init_neo4j()
        await neo4j_driver.verify_connectivity()
    except (
        ConnectionError,
        TimeoutError,
        OSError,
        RuntimeError,
        ValueError,
        ServiceUnavailable,
        ConfigurationError,
    ) as exc:
        logger.bind(component="neo4j", error=str(exc)).warning(
            "Neo4j startup failed, continuing without graph features"
        )
        return None

    logger.info("Neo4j driver initialized")
    return neo4j_driver


def setup_celery() -> Celery | None:
    """Verify Celery connection to RabbitMQ."""
    try:
        conn = celery_app.connection()
        conn.ensure_connection(max_retries=1, timeout=2)
        conn.release()
        logger.info("Celery connected to RabbitMQ")
    except (ServiceUnavailableException, OperationalError, OSError) as exc:
        exc.add_note("component=celery, operation=connection_health_check")
        logger.bind(component="celery", error=str(exc)).warning(
            "Celery connection failed, tasks will be unavailable"
        )
        return None
    else:
        return celery_app


async def _init_object_storage(app: FastAPI, settings: Any) -> None:
    app.state.object_store = await create_object_store(settings)


def _dev_environment(settings: Any) -> bool:
    """True when publication may fall back to the in-memory JobBus.

    Production never publishes into process memory: a job only recorded in RAM
    is a job silently lost.  Outside production the README's uvicorn-only dev
    loop has no broker, so the in-memory bus keeps the single publication
    entrypoint usable.  Startup policy substitutes a bare SimpleNamespace in
    tests, which carries no environment and resolves to the real settings.
    """
    environment = getattr(settings, "ENVIRONMENT", None)
    if not environment:
        environment = get_settings().ENVIRONMENT
    return environment != "production"


async def _init_outbox_relay(
    app: FastAPI,
    publisher: DirectPublicationAdapter,
    listener_notification_timeout_seconds: float | None,
) -> None:
    relay_kwargs: dict[str, float] = {}
    if listener_notification_timeout_seconds is not None:
        relay_kwargs["listener_notification_timeout_seconds"] = (
            listener_notification_timeout_seconds
        )
    relay = await create_outbox_relay(publisher, app.state.db_session_local, **relay_kwargs)
    app.state.outbox_relay_task = asyncio.create_task(coro=relay.run_listener())
    app.state.outbox_relay = relay


class StartupPolicy(NamedTuple):
    """One optional-dependency boot block as data.

    `setup` does the work against `app.state`; `fatal_on` types propagate out
    of boot; `degrade_on` types are reported via `report` and land
    `state_attr` on None. `probe` links the policies whose dependency maps 1:1
    to a deep-health probe to that same function object in
    `health.module.build_startup_probes()` (the canonical inventory) instead of
    restating the name; policies with no 1:1 probe leave it None.
    """

    name: str
    setup: Callable[[FastAPI, Any], Awaitable[None]]
    state_attr: str
    fatal_on: tuple[type[BaseException], ...]
    degrade_on: tuple[type[BaseException], ...]
    report: Callable[[BaseException], None]
    probe: Callable[[FastAPI], Awaitable[DependencyHealth]] | None = None


async def _setup_cognee_state(app: FastAPI, settings: Any) -> None:
    """Configure episodic memory; the hard-fail class propagates to the runner."""
    app.state.cognee_config = await setup_cognee(settings)
    logger.info("Cognee configured")


async def _setup_graphiti_state(app: FastAPI, settings: Any) -> None:
    """Initialise the legal knowledge graph and its indices."""
    graphiti: Graphiti = await setup_graphiti(
        neo4j_uri=settings.NEO4J_URI,
        neo4j_user=settings.NEO4J_USERNAME,
        neo4j_password=settings.NEO4J_PASSWORD.get_secret_value(),
        neo4j_database=settings.NEO4J_DATABASE,
    )
    await setup_graphiti_indices(graphiti)
    app.state.graphiti = graphiti
    logger.info("Graphiti initialized")


async def _setup_crawl4ai_state(app: FastAPI, _settings: Any) -> None:
    """Initialise the Crawl4AI browser."""
    from app.features.crawler.application.processor import (  # noqa: PLC0415 — deferred DI binding breaks the feature↔lifecycle import cycle
        get_processor,
    )

    app.state.crawl4ai_crawler = await create_crawl4ai_crawler()
    app.state.crawler_processor = await get_processor()
    logger.info("Crawl4AI browser initialized")


async def _setup_object_storage_state(app: FastAPI, settings: Any) -> None:
    """Initialise object storage; access-verification failure degrades inside."""
    await _init_object_storage(app, settings)


def _setup_rate_limit_identity_state(app: FastAPI) -> None:
    """Bind Auth's token adapter to the platform rate-limit identity port."""
    from app.features.auth.adapters.outbound.security.tokens import (  # noqa: PLC0415 — deferred DI binding breaks the feature↔lifecycle import cycle
        resolve_rate_limit_identity,
    )

    app.state.rate_limit_identity_resolver = resolve_rate_limit_identity


def _setup_profile_auth_state(app: FastAPI) -> None:
    """Bind auth's concrete collaborators for profile's public-only seam.

    Phase 4 limits profile to importing ``auth.public``. This composition root
    is the only place that binds auth's persistence, security, and HTTP
    transport adapters for that slice.
    """
    from app.features.auth.adapters.inbound.http.dependencies import (  # noqa: PLC0415 — deferred DI binding breaks the feature↔lifecycle import cycle
        resolve_profile_principal,
    )
    from app.features.auth.adapters.outbound.mongodb.user_store import (  # noqa: PLC0415 — deferred DI binding breaks the feature↔lifecycle import cycle
        BeanieAuthAccountStore,
    )
    from app.features.auth.adapters.outbound.security.passwords import (  # noqa: PLC0415 — deferred DI binding breaks the feature↔lifecycle import cycle
        Argon2PasswordHasher,
    )

    redis_client = getattr(app.state, "redis", None)
    app.state.profile_auth = SimpleNamespace(
        account_store=BeanieAuthAccountStore(),
        session_port=RedisRefreshTokenRepository(redis_client)
        if redis_client is not None
        else None,
        password_hasher=Argon2PasswordHasher(),
    )
    app.state.profile_principal_resolver = resolve_profile_principal


def _setup_text_generator_state(app: FastAPI, settings: Any) -> None:
    """Construct the process-scoped text generator from lifespan-owned resources."""
    redis_client = getattr(app.state, "redis", None)
    if redis_client is None:
        app.state.text_generator = None
        logger.bind(component="text_generation", reason="redis_unavailable").warning(
            "Optional text generation disabled"
        )
        return

    api_key = settings.GEMINI_API_KEY.get_secret_value()
    if not api_key:
        app.state.text_generator = None
        logger.bind(component="text_generation", reason="provider_not_configured").warning(
            "Optional text generation disabled"
        )
        return

    try:
        breaker = CircuitBreakerService(RedisCircuitBreakerStore(redis_client))
        app.state.text_generator = LangChainTextGenerator(
            model=build_chat_model(model_tier="reasoning"),
            breaker=breaker,
            # Request-level temperature/model overrides (e.g. a grader pinning
            # temperature) rebuild a model here; the unbound default model above
            # keeps settings.GEMINI_TEMPERATURE as its construction default.
            model_factory=lambda model_name, temperature: build_chat_model(
                model_name=model_name, temperature=temperature
            ),
        )
    except (ImportError, TypeError, ValueError, redis.exceptions.RedisError) as exc:
        exc.add_note("capability=text_generation, operation=lifespan_construct")
        app.state.text_generator = None
        logger.bind(
            component="text_generation",
            reason="construction_failed",
            error_type=type(exc).__name__,
        ).warning("Optional text generation disabled")


async def _setup_celery_state(app: FastAPI, _settings: Any) -> None:
    """Verify the Celery/RabbitMQ connection without blocking boot."""
    try:
        celery: Celery | None = await asyncio.wait_for(asyncio.to_thread(setup_celery), timeout=3.0)
    except (TimeoutError, ServiceUnavailableException) as exc:
        # Health verification is advisory. Keep the configured producer app and
        # construct the adapter so route attempts surface the broker error and
        # the relay can recover durable events after RabbitMQ returns.
        _report_celery_degraded(exc)
        celery = None

    producer = celery or celery_app
    app.state.celery = producer
    adapter = DirectPublicationAdapter(producer)
    app.state.direct_publication_adapter = adapter
    if celery is None and _dev_environment(_settings):
        # Dev runs uvicorn-only with zero broker (see README). In that mode
        # publication continues through an in-memory JobBus so every producer
        # path keeps a single entrypoint; the real adapter stays on app.state
        # for the outbox relay, which keeps retrying recoverable events.
        from app.platform.messaging.in_memory import (  # noqa: PLC0415 — deferred DI binding breaks the feature↔lifecycle import cycle
            InMemoryJobBus,
        )

        app.state.job_bus = InMemoryJobBus()
        logger.bind(component="job_bus", mode="in_memory").info(
            "Broker unavailable outside production; dev publication uses the in-memory JobBus"
        )
    else:
        app.state.job_bus = JobBus(adapter, PostgresOutboxAdapter())


async def _setup_outbox_relay_state(app: FastAPI, settings: Any) -> None:
    """Start the outbox relay listener on the existing session factory."""
    publisher = getattr(app.state, "direct_publication_adapter", None)
    if publisher is None:
        app.state.outbox_relay = None
        return
    await _init_outbox_relay(
        app,
        publisher,
        getattr(settings, "POSTGRES_LISTENER_NOTIFICATION_TIMEOUT_SECONDS", None),
    )


async def _setup_checkpointer_state(app: FastAPI, _settings: Any) -> None:
    """Provision the process-owned LangGraph checkpointer pool."""
    from app.platform.db.postgres import (  # noqa: PLC0415 — deferred DI binding breaks the feature↔lifecycle import cycle
        get_database_url,
    )

    app.state.langgraph_checkpointer = await provide_langgraph_checkpointer(
        get_database_url(flavour="plain")
    )
    logger.info("LangGraph checkpointer initialized")


async def _setup_retrieval_engine_state(app: FastAPI, _settings: Any) -> None:
    """Compile the retrieval graph once; collaborators arrive per invocation.

    Provisioned before Agent Saul so the qna node's engine provider can be
    bound at graph-build time. A provisioning failure degrades via the policy
    registry to ``app.state.retrieval_engine is None``, where both serving
    doors (the ask endpoints and the qna node) fail closed with a typed
    unavailability — never a fallback answering path.
    """
    session_factory = getattr(app.state, "db_session_local", None)
    if session_factory is None:
        message = "PostgreSQL session factory is unavailable for the retrieval engine"
        raise ServiceUnavailableException(message)
    app.state.retrieval_engine = provide_retrieval_engine(
        session_factory=session_factory,
        redis=getattr(app.state, "redis", None),
        graphiti=getattr(app.state, "graphiti", None),
        grader=getattr(app.state, "text_generator", None),
    )
    logger.info("Retrieval engine initialized")


async def _setup_saul_graph_state(app: FastAPI, settings: Any) -> None:
    """Compile Agent Saul after every collaborator it requires exists."""
    checkpointer = getattr(app.state, "langgraph_checkpointer", None)
    redis_client = getattr(app.state, "redis", None)
    graphiti = getattr(app.state, "graphiti", None)
    if checkpointer is None:
        message = "LangGraph checkpointer is unavailable for Agent Saul"
        raise ServiceUnavailableException(message)
    if redis_client is None:
        message = "Redis is unavailable for Agent Saul"
        raise ServiceUnavailableException(message)
    if graphiti is None:
        message = "Graphiti is unavailable for Agent Saul"
        raise ServiceUnavailableException(message)
    app.state.evidence_service = build_evidence_service(
        session_factory=app.state.db_session_local,
        redis=redis_client,
        handle_ttl_seconds=settings.EVIDENCE_HANDLE_TTL_SECONDS,
        graphiti=graphiti,
    )
    app.state.saul_graph = await provide_saul_graph(
        settings=settings,
        checkpointer=checkpointer,
        redis=redis_client,
        db_engine=app.state.db_engine,
        session_factory=app.state.db_session_local,
        graphiti=graphiti_service(graphiti),
        evidence_service=app.state.evidence_service,
        retrieval_engine=getattr(app.state, "retrieval_engine", None),
    )
    logger.info("Agent Saul graph initialized")


def _report_cognee_degraded(exc: BaseException) -> None:
    """Cognee degrade path: misconfiguration and unexpected failure log differently."""
    exc.add_note("operation=setup_cognee")
    if isinstance(exc, CogneeSetupError):
        logger.bind(component="cognee", operation="setup_cognee", error=str(exc)).warning(
            "Cognee misconfigured, continuing without episodic memory"
        )
    else:
        logger.bind(component="cognee", operation="setup_cognee", error=str(exc)).warning(
            "Cognee startup failed, continuing without episodic memory"
        )


def _report_graphiti_degraded(exc: BaseException) -> None:
    """Graphiti degrade path."""
    exc.add_note("operation=setup_graphiti")
    logger.bind(component="graphiti", operation="setup_graphiti", error=str(exc)).warning(
        "Graphiti startup failed, continuing without graph features"
    )


def _report_crawl4ai_degraded(_exc: BaseException) -> None:
    """Crawl4AI degrade path: keeps the original `logger.exception` shape."""
    logger.exception("Crawl4AI browser startup failed, continuing without crawl capability")


def _report_object_storage_degraded(_exc: BaseException) -> None:
    """Object-storage degrade path: keeps the original `logger.exception` shape."""
    logger.exception("Object storage startup failed, continuing without")


def _report_celery_degraded(exc: BaseException) -> None:
    """Celery degrade path: a slow broker and a refusing broker log differently."""
    exc.add_note("component=celery, operation=setup_celery_state")
    if isinstance(exc, TimeoutError):
        logger.warning("Celery setup timed out, continuing without task queue")
    else:
        logger.bind(component="celery", error=str(exc)).exception("Celery setup failed")


def _report_outbox_relay_degraded(exc: BaseException) -> None:
    """Outbox-relay degrade path."""
    exc.add_note("operation=setup_outbox_relay")
    logger.bind(component="outbox_relay", operation="setup_outbox_relay", error=str(exc)).warning(
        "Outbox relay startup failed, continuing without outbox"
    )


# Optional-dependency boot order. Each entry replaces one hand-rolled
# try/except-degrade block: adding an optional dependency is one entry here
# plus its two small functions — no new try/except inside `lifespan`.
STARTUP_POLICIES: tuple[StartupPolicy, ...] = (
    StartupPolicy(
        name="langgraph_checkpointer",
        setup=_setup_checkpointer_state,
        state_attr="langgraph_checkpointer",
        fatal_on=(),
        degrade_on=(Exception,),
        report=lambda exc: logger.bind(
            component="langgraph_checkpointer", error_type=type(exc).__name__
        ).warning("LangGraph checkpointer unavailable; continuing without Agent Saul"),
    ),
    StartupPolicy(
        name="cognee",
        setup=_setup_cognee_state,
        state_attr="cognee_config",
        fatal_on=(CogneeDimensionMismatchError,),
        # Single catch-all for the optional dep: anything that is not the
        # hard-fail class degrades without episodic memory.
        degrade_on=(Exception,),
        report=_report_cognee_degraded,
        probe=check_cognee,
    ),
    StartupPolicy(
        name="graphiti",
        setup=_setup_graphiti_state,
        state_attr="graphiti",
        fatal_on=(),
        # GqlError is the driver's GQL base: it covers ServiceUnavailable
        # (DriverError) and ClientError/DatabaseError — e.g. queries against a
        # missing database (DatabaseNotFound 22N51) answered successfully at the
        # socket level, so the connection-shaped classes never see it.
        degrade_on=(ConnectionError, TimeoutError, OSError, GqlError),
        report=_report_graphiti_degraded,
        probe=check_graphiti,
    ),
    StartupPolicy(
        name="crawl4ai",
        setup=_setup_crawl4ai_state,
        state_attr="crawl4ai_crawler",
        fatal_on=(),
        # An optional dep's missing integration package (ImportError —
        # ModuleNotFoundError subclasses it) must degrade, not stop boot: the
        # crawler package can be present while the LLM provider packages it
        # composes at import time are not.
        degrade_on=(ConnectionError, TimeoutError, OSError, PlaywrightError, ImportError),
        report=_report_crawl4ai_degraded,
    ),
    StartupPolicy(
        name="object_storage",
        setup=_setup_object_storage_state,
        state_attr="object_store",
        fatal_on=(),
        degrade_on=(ConnectionError, TimeoutError, OSError),
        report=_report_object_storage_degraded,
    ),
    StartupPolicy(
        name="celery",
        setup=_setup_celery_state,
        state_attr="celery",
        fatal_on=(),
        degrade_on=(TimeoutError, ServiceUnavailableException),
        report=_report_celery_degraded,
    ),
    StartupPolicy(
        name="outbox_relay",
        setup=_setup_outbox_relay_state,
        state_attr="outbox_relay",
        fatal_on=(),
        degrade_on=(ConnectionError, TimeoutError, OSError, RuntimeError, ValueError),
        report=_report_outbox_relay_degraded,
    ),
    StartupPolicy(
        name="retrieval_engine",
        setup=_setup_retrieval_engine_state,
        state_attr="retrieval_engine",
        fatal_on=(),
        degrade_on=(Exception,),
        report=lambda exc: logger.bind(
            component="retrieval_engine", error_type=type(exc).__name__
        ).warning("Retrieval engine unavailable; ask endpoints will fail closed"),
    ),
    StartupPolicy(
        name="agent_saul_graph",
        setup=_setup_saul_graph_state,
        state_attr="saul_graph",
        fatal_on=(),
        degrade_on=(Exception,),
        report=lambda exc: logger.bind(
            component="agent_saul_graph", error_type=type(exc).__name__
        ).warning("Agent Saul unavailable; continuing without capability"),
    ),
)

_POLICY_PROBES = frozenset(policy.probe for policy in STARTUP_POLICIES if policy.probe is not None)
if not _POLICY_PROBES.issubset(build_startup_probes()):
    msg = "STARTUP_POLICIES probes must be members of health_check.ALL_PROBES"
    raise RuntimeError(msg)


async def _run_startup_policy(app: FastAPI, settings: Any, policy: StartupPolicy) -> None:
    """Run one boot policy: fatal types propagate, degrade types degrade in place.

    The `fatal_on` clause comes first deliberately: `CogneeDimensionMismatchError`
    subclasses `CogneeSetupError`, which the cognee policy also degrades on — a
    broad-first order would swallow the one hard-fail class and silently degrade
    retrieval quality instead of stopping the boot.
    """
    try:
        await policy.setup(app, settings)
    except policy.fatal_on:
        raise
    except policy.degrade_on as exc:
        policy.report(exc)
        setattr(app.state, policy.state_attr, None)


async def _shutdown_resources(app: FastAPI) -> None:
    """Close application resources. Called under a timeout; OTEL flushes in the caller."""
    try:
        if hasattr(app.state, "langgraph_checkpointer"):
            await teardown_langgraph_checkpointer(app.state.langgraph_checkpointer)

        outbox_relay = getattr(app.state, "outbox_relay", None)
        if outbox_relay is not None:
            drained = await outbox_relay.drain()
            logger.bind(drained=drained).info("Outbox relay drained")

        outbox_relay_task = getattr(app.state, "outbox_relay_task", None)
        if outbox_relay_task is not None:
            outbox_relay_task.cancel()
            await asyncio.gather(outbox_relay_task, return_exceptions=True)
            logger.info("Outbox relay stopped")

        revocation_task = getattr(app.state, "websocket_revocation_task", None)
        if revocation_task is not None:
            revocation_task.cancel()
            await asyncio.gather(revocation_task, return_exceptions=True)
            logger.info("WebSocket revocation loop stopped")

        revocation_listener_task = getattr(app.state, "websocket_revocation_listener_task", None)
        if revocation_listener_task is not None:
            revocation_listener_task.cancel()
            await asyncio.gather(revocation_listener_task, return_exceptions=True)
            logger.info("WebSocket revocation listener stopped")

        websocket_security = getattr(app.state, "websocket_security", None)
        if websocket_security is not None:
            websocket_security.close()
            logger.info("WebSocket rate limiters closed")

        mcp_manager = getattr(app.state, "mcp_manager", None)
        if mcp_manager is not None:
            await close_mcp_client_manager(mcp_manager)
            logger.info("MCP upstream client sessions closed")

        await close_httpx_client(getattr(app.state, "httpx_client", None))

        tavily_http_client = getattr(app.state, "tavily_http_client", None)
        if tavily_http_client is not None:
            await close_tavily_http_client(tavily_http_client)

        if hasattr(app.state, "graphiti"):
            await close_graphiti(app.state.graphiti)

        if hasattr(app.state, "crawl4ai_crawler"):
            await close_crawl4ai_crawler(app.state.crawl4ai_crawler)

        close_mongo_client(getattr(app.state, "mongo_client", None))

        async with asyncio.TaskGroup() as tg:
            tg.create_task(coro=close_redis_client(getattr(app.state, "redis", None)))

            tg.create_task(coro=close_db_engine(getattr(app.state, "db_engine", None)))

            neo4j_driver = getattr(app.state, "neo4j_driver", None)
            if neo4j_driver is not None:
                tg.create_task(coro=close_neo4j_driver(driver=neo4j_driver))
    finally:
        logger.bind(status="stopped").info("Application shutdown complete")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:  # noqa: PLR0912, PLR0915
    """Manage application startup and shutdown with parallel execution.

    Exception families survived (per-policy degrade tuples in `STARTUP_POLICIES`;
    single catch-all is the cognee policy's `degrade_on=(Exception,)`):
    Redis (ConnectionError, TimeoutError, OSError, redis.exceptions.RedisError),
    MongoDB (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError),
    Neo4j (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError, ServiceUnavailable, ConfigurationError),
    Celery (ServiceUnavailableException, OperationalError, OSError),
    TaskGroup ExceptionGroup, PostgreSQL startup (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError),
    CogneeDimensionMismatchError (hard-fail), Graphiti (ConnectionError, TimeoutError, OSError, GqlError),
    Crawl4AI (ConnectionError, TimeoutError, OSError, PlaywrightError, ImportError),
    Object storage (ConnectionError, TimeoutError, OSError), Celery TimeoutError,
    Celery ServiceUnavailableException, Outbox (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError).
    """
    settings = get_settings()
    logger.bind(app_name=app.title, version=app.version).info("Application starting")

    # STARTUP: Parallel execution for optional services; PostgreSQL remains required for the app to function.
    try:
        async with asyncio.TaskGroup() as tg:
            pg_task = tg.create_task(coro=init_db())
            mongo_task = tg.create_task(
                coro=setup_mongodb(
                    uri=settings.MONGODB_URI,
                    db_name=settings.MONGODB_DB_NAME,
                    document_models=[UserDocument, TokenAuditLog],
                )
            )
            redis_task = tg.create_task(coro=setup_redis(app=app))
            neo_task = tg.create_task(coro=setup_neo4j())
    except ExceptionGroup as exc_group:
        logger.bind(error=str(exc_group)).warning(
            "One or more startup tasks failed, continuing with available services"
        )
        pg_task = None
        mongo_task = None
        redis_task = None
        neo_task = None

    # Critical dependency: PostgreSQL
    if pg_task is None:
        msg = "PostgreSQL startup failed"
        raise ServiceUnavailableException(msg)

    try:
        app.state.db_engine, app.state.db_session_local = pg_task.result()
    except (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
        msg = f"PostgreSQL startup failed: {exc}"
        raise ServiceUnavailableException(msg) from exc

    # Non-critical deps: use None if unavailable
    if mongo_task is not None:
        mongo_result = mongo_task.result()
        if mongo_result is not None:
            app.state.mongo_client, app.state.db = mongo_result
        else:
            app.state.mongo_client = None
            app.state.db = None
    else:
        app.state.mongo_client = None
        app.state.db = None

    if redis_task is not None:
        redis_result = redis_task.result()
        app.state.redis = redis_result
    else:
        app.state.redis = None

    _setup_rate_limit_identity_state(app)
    _setup_profile_auth_state(app)

    _setup_text_generator_state(app, settings)

    if neo_task is not None:
        neo_result = neo_task.result()
        app.state.neo4j_driver = neo_result
    else:
        app.state.neo4j_driver = None

    # Task 3.1/3.4: the security service needs the token repo so it can
    # re-read session state (pull-based revocation) for active connections.
    ws_redis = getattr(app.state, "redis", None)
    app.state.websocket_security = await build_websocket_security_service(
        redis=ws_redis,
        settings=settings,
        token_repo=RedisRefreshTokenRepository(ws_redis) if ws_redis is not None else None,
    )
    app.state.websocket_revocation_task = asyncio.create_task(
        coro=app.state.websocket_security.run_revocation_loop(),
    )
    app.state.websocket_revocation_listener_task = asyncio.create_task(
        coro=app.state.websocket_security.run_revocation_listener(),
    )

    # MCP client manager: the lifespan owns it and closes it at shutdown
    # (app.state per architecture rules). Handlers read the explicit runtime
    # binding; the @cache singleton this replaces never released its upstream
    # sessions and could not be closed from here.
    app.state.mcp_manager = build_mcp_client_manager()
    bind_mcp_client_manager(app.state.mcp_manager)

    # Optional dependencies boot through the policy registry in order. The
    # Neo4j/Graphiti consistency warnings below stay inline: they cross-cut two
    # policies (the TaskGroup neo4j result and the graphiti policy outcome) and
    # are a check, not a setup — registry form would force behaviour change.
    for policy in STARTUP_POLICIES:
        await _run_startup_policy(app, settings, policy)

    # Warn on Neo4j/Graphiti state inconsistency
    neo4j_ok = getattr(app.state, "neo4j_driver", None) is not None
    graphiti_ok = getattr(app.state, "graphiti", None) is not None
    if not neo4j_ok and graphiti_ok:
        logger.warning(
            "State inconsistency: Neo4j driver unavailable but Graphiti initialised independently"
        )
    elif neo4j_ok and not graphiti_ok:
        logger.warning("State inconsistency: Neo4j driver available but Graphiti not initialised")

    # Initialize HTTPX client (HTTP/2 + connection pooling)
    app.state.httpx_client = create_httpx_client()
    logger.info("HTTPX client initialized with HTTP/2")
    # Initialize Tavily HTTP client
    app.state.tavily_http_client = await create_tavily_http_client()
    logger.info("Tavily HTTP client initialized")

    # Billing clients/providers are process-scoped resources.  Subscription
    # request handlers receive this seam from app state; they never construct
    # a provider while mutating a subscription.
    app.state.billing_provider = RazorpayBillingProvider()

    # FastAPI-Guard setup (depends on Redis, but non-blocking)
    await initialize_fastapi_guard(app=app, settings=settings)

    logger.bind(status="running").info("Application ready")

    try:
        yield
    finally:
        logger.bind(status="stopping").info("Application shutting down")
        # Resource closes can themselves hang (e.g. a driver close against a
        # wedged network); bound the whole drain so uvicorn's connection cap
        # is never what decides whether OTEL and final logs get flushed.
        try:
            async with asyncio.timeout(settings.APP_SHUTDOWN_TIMEOUT):
                await _shutdown_resources(app)
        except TimeoutError:
            logger.bind(
                timeout_seconds=settings.APP_SHUTDOWN_TIMEOUT,
            ).error("Shutdown drain timed out — forcing exit, some resources may be leaked")
        finally:
            shutdown_otel()
