import traceback
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.platform.http.result.render import render_exception
from app.platform.messaging.errors import CircuitBreakerOpenError, IdempotencyLockError
from app.platform.observability.logging import execution_path, logger
from app.utils import APIException, ErrorCode


def _correlation_id_from_scope(request: Request) -> str | None:
    """Read the correlation id straight from the ASGI scope.

    ``RequestStateLoggingMiddleware`` copies it into ``scope["state"]`` precisely because the
    ``request_state`` ContextVar it also sets is reset in its ``finally`` block before
    ``ServerErrorMiddleware`` (which owns the catch-all branch) invokes this handler — the
    ContextVar read inside :func:`app.platform.http.result.render._build_request_meta` therefore
    comes back
    empty and the envelope's ``request.correlationId`` was ``null`` on every 500 (F1).
    """
    state = request.scope.get("state") or {}
    correlation_id = state.get("correlation_id")
    return str(correlation_id) if correlation_id is not None else None


def _apply_deferred_response_headers(request: Request, response: Response) -> Response:
    """Preserve route response headers when exception rendering replaces it."""
    for name, value in getattr(request.state, "deferred_response_headers", ()):
        response.headers.append(name, value)
    return response


async def global_exception_handler(request: Request, exc: Exception) -> Response:
    # Extract the current function chain from our ContextVar.
    #
    # The `[]` default is load-bearing, not defensive padding. `execution_path` is set by
    # `RequestStateLoggingMiddleware`, which resets it in a `finally` block on the way out.
    # An exception that escapes `ExceptionMiddleware` therefore passes *through* that reset
    # before `ServerErrorMiddleware` invokes this handler, so by the time branch 4 runs the
    # ContextVar is unset again and a bare `.get()` raises `LookupError` — inside the very
    # handler `ServerErrorMiddleware` called to render the error. Starlette does not catch
    # that, so the client received a bodiless 500: the catch-all branch was registered but
    # could never emit its envelope. Same reasoning covers `request_state` in
    # `app.platform.http.result.render._build_request_meta`.
    current_flow = " -> ".join(execution_path.get([]))

    # ────────────────────────────────────────────────
    # 1. Custom APIException family
    # ────────────────────────────────────────────────
    if isinstance(exc, APIException):
        status_code = exc.status_code
        error_code = exc.error_code
        message = (
            exc.detail.get("message", str(exc.detail))
            if isinstance(exc.detail, dict)
            else str(exc.detail)
        )
        data = exc.detail.get("data") if isinstance(exc.detail, dict) else None

        return _apply_deferred_response_headers(
            request,
            render_exception(
                message=message,
                status_code=status_code,
                error_code=error_code,
                data=data,
                flow=current_flow,
                headers=exc.headers,
            ),
        )

    # ────────────────────────────────────────────────
    # 2. Pydantic / FastAPI validation errors (422)
    # ────────────────────────────────────────────────
    if isinstance(exc, RequestValidationError):
        status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
        error_code = ErrorCode.VALIDATION_ERROR
        message = "Request validation failed"

        validation_errors = [
            {
                "field": " → ".join(map(str, err["loc"])),
                "message": err["msg"],
                "type": err["type"],
            }
            for err in exc.errors()
        ]

        logger.bind(status_code=status_code, validation_errors=validation_errors[:3]).warning(
            message,
        )

        return _apply_deferred_response_headers(
            request,
            render_exception(
                message=message,
                status_code=status_code,
                data={"errors": validation_errors},
                error_code=error_code,
                flow=current_flow,
            ),
        )

    # ────────────────────────────────────────────────
    # 3. Plain HTTPException / Starlette exceptions
    # ────────────────────────────────────────────────
    if isinstance(exc, StarletteHTTPException):
        status_code = exc.status_code
        error_code = f"HTTP_{status_code}"
        message = exc.detail if isinstance(exc.detail, str) else "HTTP error"

        log_call = logger.bind(status_code=status_code)
        if status_code < 500:
            log_call.warning(message)
        else:
            log_call.error(message)

        return _apply_deferred_response_headers(
            request,
            render_exception(
                message=message,
                status_code=status_code,
                error_code=error_code,
                flow=current_flow,
                headers=exc.headers,
            ),
        )

    # ────────────────────────────────────────────────
    # 3b. Celery reliability families — RuntimeError-rooted by design,
    # unreachable by the APIException branch above. Named here so a request
    # path raising them renders a deliberate status, not the 500 catch-all.
    # ────────────────────────────────────────────────
    if isinstance(exc, CircuitBreakerOpenError):
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        error_code = ErrorCode.SERVICE_UNAVAILABLE
        message = "Downstream service is temporarily unavailable"

        logger.bind(status_code=status_code, error_code=error_code).warning(
            message,
            error=str(exc),
        )

        return _apply_deferred_response_headers(
            request,
            render_exception(
                message=message,
                status_code=status_code,
                error_code=error_code,
                flow=current_flow,
            ),
        )

    if isinstance(exc, IdempotencyLockError):
        status_code = status.HTTP_409_CONFLICT
        error_code = ErrorCode.CONFLICT
        message = "Operation is already processing"

        logger.bind(status_code=status_code, error_code=error_code).warning(
            message,
            error=str(exc),
        )

        return _apply_deferred_response_headers(
            request,
            render_exception(
                message=message,
                status_code=status_code,
                error_code=error_code,
                flow=current_flow,
            ),
        )

    # ────────────────────────────────────────────────
    # 4. Catch-all — unexpected server errors (500)
    # ────────────────────────────────────────────────
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code = ErrorCode.INTERNAL_SERVER_ERROR
    message = "An unexpected error occurred"

    # The formatted traceback belongs in server diagnostics ONLY — never in the HTTP body
    # (F1: the smoke run showed starlette + app frames serialized into `error.trace`). It
    # reaches the journal twice over: `logger.exception` attaches the live exception, and the
    # bound `internal_trace` field keeps the exact formatted trace queryable in the sink.
    trace = traceback.format_exc()
    exc_type = type(exc).__name__
    path = execution_path.get([])
    last_function = path[-1] if path else "unknown_layer"
    dynamic_message = f"Unhandled {exc_type} crashed in {last_function}"

    logger.bind(
        status_code=status_code,
        error_code=error_code,
        crashed_at_flow=current_flow,
        internal_trace=trace,
    ).exception(dynamic_message)

    return _apply_deferred_response_headers(
        request,
        render_exception(
            message=message,
            status_code=status_code,
            error_code=error_code,
            correlation_id=_correlation_id_from_scope(request),
            flow=current_flow,
        ),
    )


def exception_handler_bindings() -> tuple[
    tuple[type[Exception], Callable[[Request, Exception], Awaitable[Response]]], ...
]:
    """The installation contract for the global exception handler.

    **Load-bearing. Deleting a row here silently deletes a branch of the
    handler above — no exception, no warning, no failing import, no lint
    finding.** The application shipped for months with three of that
    handler's four branches unreachable for exactly this reason. Do not
    "simplify" this to the single ``Exception`` registration it replaced.

    Starlette splits ``add_exception_handler`` across two middlewares, and they are not
    interchangeable:

    * ``Exception`` — that exact key, nothing else — is pulled out and given to
      ``ServerErrorMiddleware``, the *outermost* wrapper. It is a last-resort 500 net for
      whatever escaped everything below it, and it re-raises after responding.
    * Every other key goes to ``ExceptionMiddleware``, the *innermost* wrapper. When an
      exception reaches it, it walks ``type(exc).__mro__`` and dispatches to the handler
      registered for the first class it finds in its registry.

    That MRO walk is why ``Exception`` alone was not enough. ``FastAPI.__init__`` pre-seeds
    the registry with ``setdefault(HTTPException, http_exception_handler)`` and
    ``setdefault(RequestValidationError, request_validation_exception_handler)``. Since
    ``APIException`` inherits from ``HTTPException``, the walk for e.g.
    ``ServiceUnavailableException`` hit FastAPI's entry three classes early and returned
    ``{"detail": ...}``; the elaborate ``APIException`` branch never executed for any
    request. And because ``setdefault`` only fills a gap, *omitting* a registration is
    silently accepted — there is nothing to notice.

    **The key object matters more than the class name.** FastAPI keys its default entry on
    ``starlette.exceptions.HTTPException``, *not* ``fastapi.exceptions.HTTPException``. Those
    are two distinct class objects and both sit in the MRO. Registering Starlette's class
    replaces FastAPI's entry (same dict key) and so covers FastAPI's subclass, the
    ``APIException`` family, and code that raises Starlette's class directly. Registering
    FastAPI's subclass instead would leave FastAPI's entry in place, and a bare
    ``starlette.HTTPException`` — which Starlette's own router raises — would still bypass
    us. Verify with ``FastAPI().exception_handlers`` keys' ``__module__`` before changing
    this line.

    ``APIException`` is registered explicitly even though the ``HTTPException`` key already
    covers the family by inheritance. Being the most-derived key, it wins whatever else is
    later registered against either ``HTTPException`` class: this family is the project's
    primary error channel and its envelope must not be contingent on a broader registration
    staying put.

    ``WebSocketRequestValidationError`` is deliberately left with FastAPI's own handler. It
    closes the socket with a code; a websocket scope cannot send an HTTP JSON envelope.

    Order is irrelevant — resolution is by MRO specificity, not insertion — but is kept
    broad-to-narrow to read as the fallback chain it behaves like.
    """
    return (
        (Exception, global_exception_handler),
        (StarletteHTTPException, global_exception_handler),
        (RequestValidationError, global_exception_handler),
        (APIException, global_exception_handler),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Install the rows from :func:`exception_handler_bindings` on the app.

    ``tests/unit/middleware/test_exception_handler_registry_closure.py`` asserts every
    row lands in ``app.exception_handlers`` and that the MRO dispatch resolves each
    branch back to this module's handler — a deleted row now fails CI instead of
    rendering a branch unreachable in production for months.
    """
    for exc_class, handler in exception_handler_bindings():
        app.add_exception_handler(exc_class, handler)
