# ruff: noqa: E402 — dotenv must load before modules that cache Settings

import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables before importing modules that construct cached
# settings at import time (models, LangChain callbacks, and routers).
load_dotenv(dotenv_path=".env.development")

from typing import TYPE_CHECKING

from fastapi import FastAPI, Request, status
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import Response
from guard import SecurityMiddleware
from opentelemetry.instrumentation.asgi import OpenTelemetryMiddleware
from redis_fastapi import FastAPIRedis
from returns.result import Success

from app.platform.http.console_static import mount_agent_console
from app.platform.http.result.render import APIResponse, http_error, render_result
from app.platform.observability import setup_otel
from app.platform.observability.logging import logger, setup_logging

from .api import v1_router, v2_router
from .capabilities.ai.langchain import configure_langsmith
from .features.health.adapters.inbound.http.build_info import resolve_git_sha
from .features.health.adapters.inbound.http.router import deep_health_router
from .lifecycle import lifespan
from .platform.config import get_settings
from .platform.http.middleware import (
    ApiDeprecationMiddleware,
    RequestStateLoggingMiddleware,
    build_fastapi_guard_config,
    default_span_details,
    get_metrics,
    register_exception_handlers,
)

if TYPE_CHECKING:
    from guard.models import SecurityConfig

    from app.platform.config.settings import Settings

configure_langsmith()
setup_logging()

if get_settings().OTEL_ENABLED:
    setup_otel(service_name="langchain-fastapi")


def _local_console_dist_dir() -> Path:
    """Find the repository's console build for local API development.

    The API can also run from an installed wheel where the console source is
    absent; in that case return a stable nonexistent path and let the static
    mount keep its existing no-bundle behavior.
    """
    module_path = Path(__file__).resolve()
    for candidate in module_path.parents:
        console = candidate / "apps" / "console"
        if (console / "package.json").is_file():
            return console / "dist"
    return module_path.parent / "console" / "dist"


def create_app() -> FastAPI:
    """Create and configure FastAPI application with proper middleware order."""

    settings: Settings = get_settings()
    guard_config: SecurityConfig = build_fastapi_guard_config(settings)

    app: FastAPI = FastAPI(
        title="Langchain FastAPI Server",
        version=settings.APP_VERSION,
        lifespan=lifespan,
        docs_url="/api-docs",
        redoc_url="/api-redoc",
        openapi_url="/swagger.json",
    )
    # G8: the API's SDK-managed pool reads its budget from the SDK's env
    # contract (REDIS_MAX_CONNECTIONS).  Mirror the app-level setting into it
    # before the lifespan constructs the pool so every process is bounded —
    # an unbounded pool crossed Redis Cloud's plan client cap during the
    # 2026-11-15 40-parallel burst and the server then refused all
    # connections for ~22 minutes with no self-recovery.
    os.environ.setdefault("REDIS_MAX_CONNECTIONS", str(settings.REDIS_MAX_CONNECTIONS))
    FastAPIRedis(app).lifespan()

    # ============================================================================
    # Add middlewares in REVERSE order of execution
    # Last added = First executed
    #
    # Execution order (outermost → innermost):
    #   1. RequestStateLoggingMiddleware — correlation ID, request state
    #   2. SecurityMiddleware (Guard) — IP checks, rate limiting, pen-test detection, CORS headers
    #   3. GZipMiddleware — response compression
    #   4. ApiDeprecationMiddleware — Deprecation/Sunset headers on v1
    #   5. CORSMiddleware (injected by SecurityMiddleware.configure_cors())
    #      Guard's SecurityMiddleware deduplicates CORS headers internally.
    #      Do NOT add another CORSMiddleware directly.
    #   6. Route handler
    # ============================================================================

    # 1. CORS (managed by FastAPI Guard's helper — injects CORSMiddleware internally)
    SecurityMiddleware.configure_cors(app=app, config=guard_config)

    # 3. Compression (Performance optimization)
    app.add_middleware(GZipMiddleware, minimum_size=15000, compresslevel=6)

    # 4. API deprecation headers (v1 → v2 migration support)
    app.add_middleware(
        ApiDeprecationMiddleware,
        sunset_date=settings.API_SUNSET_DATE,
        v2_base_path=settings.API_V2_BASE_PATH,
    )

    # 5. Security middleware (headers, rate limiting, penetration detection)
    app.add_middleware(SecurityMiddleware, config=guard_config)

    # 6. Request state logging (Keep tracing context alive for streaming responses)
    app.add_middleware(RequestStateLoggingMiddleware)

    # 7. OTel ASGI instrumentation (auto-creates HTTP server spans)
    if settings.OTEL_ENABLED:
        app.add_middleware(
            OpenTelemetryMiddleware,
            default_span_details=default_span_details,
            excluded_urls="healthz,readyz,metrics",
        )

    # ============================================================================
    # EXCEPTION HANDLERS (Register after middleware, before routes)
    #
    # One call, four registrations, and every one of them is required: Starlette resolves
    # non-`Exception` handlers by walking the raised class's MRO, and FastAPI has already
    # `setdefault`-ed its own entries for `HTTPException` and `RequestValidationError`. The
    # single `add_exception_handler(Exception, ...)` that used to live on this line therefore
    # left three of `global_exception_handler`'s four branches unreachable and the documented
    # error envelope absent from every response except an unhandled 500. See
    # `register_exception_handlers` for the full mechanism before editing this.
    # ============================================================================
    register_exception_handlers(app)
    app.include_router(deep_health_router)

    # ============================================================================
    # ROUTES
    # ============================================================================

    @app.get(path="/", tags=["Root"])
    async def root(response: Response) -> APIResponse[dict[str, str]]:
        """Root endpoint - health check."""
        return render_result(
            Success(
                inner_value={
                    "message": "Root Route🚀",
                    "status": "healthy",
                    "version": settings.APP_VERSION,
                    # Same resolver the deep-health payload uses: native
                    # systemd-run boots have no baked GIT_SHA and must report
                    # the working-tree commit, never a bare "unknown" (F3).
                    "git_sha": resolve_git_sha(),
                    "build_date": settings.BUILD_DATE,
                }
            ),
            response,
            message="Root route retrieved",
        )

    @app.get(path="/metrics", tags=["Monitoring"])
    async def metrics() -> Response:
        """Prometheus metrics endpoint — served via OTel PrometheusMetricReader."""
        data, content_type = get_metrics()
        return Response(content=data, media_type=content_type)

    # Include feature routers
    app.include_router(router=v1_router)
    app.include_router(router=v2_router)
    mount_agent_console(
        app,
        enabled=settings.AGENT_CONSOLE_ENABLED,
        retrieval_feedback_enabled=settings.RETRIEVAL_FEEDBACK_CONSOLE_ENABLED,
        dist_dir=_local_console_dist_dir(),
    )

    # 404 handler (Catch-all route)
    @app.api_route(
        path="/{path_name:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
        include_in_schema=False,
        response_model=APIResponse[None],
        status_code=status.HTTP_404_NOT_FOUND,
    )
    async def catch_all(request: Request, path_name: str, response: Response) -> APIResponse[None]:
        """Handle 404 errors for undefined routes."""
        correlation_id = getattr(request.state, "correlation_id", "unknown")
        logger.bind(
            correlation_id=correlation_id,
            method=request.method,
            path=request.url.path,
            path_name=path_name,
        ).warning("404 Not Found")

        response.status_code = status.HTTP_404_NOT_FOUND
        return http_error(
            message=f"Can't find {request.url.path} on this server",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="NOT_FOUND",
            data={
                "path": request.url.path,
                "correlation_id": correlation_id,
            },
            correlation_id=correlation_id,
        )

    return app


app: FastAPI = create_app()
