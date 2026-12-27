import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Annotated, NamedTuple, NoReturn, assert_never

from fastapi import Depends, Path, Request, WebSocket, WebSocketException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from returns.result import Failure, Success
from starlette.requests import HTTPConnection

from app.features.auth.adapters.outbound.mongodb.account_repository import (
    RedisRefreshTokenRepository,
)
from app.features.auth.adapters.outbound.mongodb.user_store import BeanieAuthAccountStore
from app.features.auth.adapters.outbound.postgres.personal_tenant_store import (
    build_personal_tenant_store,
)
from app.features.auth.adapters.outbound.postgres.tenancy_repository import (
    TenantMembershipService,
)
from app.features.auth.adapters.outbound.security.passwords import (
    Argon2PasswordHasher,
    Sha256OneTimeTokenDigester,
    UrlSafeOneTimeTokenIssuer,
)
from app.features.auth.adapters.outbound.security.tokens import (
    HmacRefreshTokenMaterialDeriver,
    ItsDangerousOAuthStateSigner,
    ItsDangerousOAuthStateVerifier,
    JwtAccessTokenIssuer,
    JwtRefreshTokenDecoder,
    JwtRefreshTokenIssuer,
    decode_token,
)
from app.features.auth.application.dto.authentication import AuthAccount
from app.features.auth.application.dto.authorization import AuthorizationContext
from app.features.auth.application.dto.token_claims import TokenClaims
from app.features.auth.application.personal_tenant_provisioning import (
    PersonalTenantProvisioner,
)
from app.features.auth.application.ports.accounts import AuthAccountStore
from app.features.auth.application.ports.sessions import RefreshTokenRepository
from app.features.auth.application.service import AuthService
from app.features.auth.domain.enums import Permission, UserRole
from app.features.auth.domain.errors import (
    AuthAdminAuthorizationError,
    AuthAdminConflictError,
    AuthAdminInfrastructureError,
    AuthAuthenticationError,
    AuthAuthorizationError,
    AuthConflictError,
    AuthInfrastructureError,
    AuthNotFoundError,
    AuthProvisioningPendingError,
    AuthRefreshReuseError,
    AuthResult,
    AuthSessionNotFoundError,
    AuthValidationError,
)
from app.features.auth.domain.tenancy import LegalRole
from app.platform.db.redis import get_redis
from app.platform.observability.logging import set_request_actor
from app.utils import (
    ConflictException,
    ForbiddenException,
    InfrastructureException,
    NotFoundException,
    UnauthorizedException,
    ValidationException,
)

_http_bearer = HTTPBearer(auto_error=False)
_ACCESS_TOKEN_TYPE = "access"  # noqa: S105 — token type constant, not a password
_TENANT_SELECTOR_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,254}$")
_TENANT_SUBPROTOCOL_PREFIXES = (
    "tenant.",
    "tenant:",
    "tenant-id.",
    "tenant-id:",
    "tenant_id=",
    "tenant-id=",
)


def _allowed_operations(account: AuthAccount, roles: tuple[LegalRole, ...]) -> tuple[str, ...]:
    """Derive document/evidence capabilities from live account + SQL roles."""
    operations = {
        "document.read",
        "document.search",
        "evidence.search",
        "evidence.read",
        "ingestion.status",
    }
    if Permission.CONTENT_WRITE.value in account.permissions:
        operations.update({"document.upload", "document.manage"})
    if Permission.CONTENT_DELETE.value in account.permissions:
        operations.add("document.delete")
    # Review authority is reviewer-only (openspec harden-agent-saul-evidence-
    # pipeline 3.6): a corpus admin manages documents and the tenant, but MUST
    # NOT approve, reject, or override a report solely by being an admin. A
    # member who genuinely holds the reviewer role approves through that role.
    if LegalRole.REVIEWER in roles:
        operations.update({"report.approve", "report.reject", "report.override"})
    if LegalRole.CORPUS_ADMIN in roles:
        operations.add("tenant.manage")
    return tuple(sorted(operations))


def _build_authorization_context(
    *,
    claims: TokenClaims,
    account: AuthAccount,
    tenant_id: str,
    roles: tuple[LegalRole, ...],
    self_review_allowed: bool,
    role_revision: int,
    thread_id: str = "",
) -> AuthorizationContext:
    allowed_operations = _allowed_operations(account, roles)
    return AuthorizationContext(
        claims=claims,
        account=account,
        authoritative_tenant_id=tenant_id,
        authoritative_legal_roles=roles,
        authoritative_self_review_allowed=self_review_allowed,
        authoritative_role_revision=role_revision,
        allowed_operations=allowed_operations,
        capabilities=allowed_operations,
        thread_id=thread_id,
    )


# ── Repository and service wiring ─────────────────────────────────────────────


async def get_account_store() -> AuthAccountStore:
    """Production MongoDB/Beanie adapter for AuthAccountStore."""
    return BeanieAuthAccountStore()


async def get_refresh_token_repository(
    redis=Depends(get_redis),
) -> RefreshTokenRepository:
    return RedisRefreshTokenRepository(redis)


async def get_optional_refresh_token_repository(
    connection: HTTPConnection,
) -> RefreshTokenRepository | None:
    """Build the session repository when Redis is available.

    Token claims decode before deciding whether a Redis session lookup is
    needed.  This preserves the intentional stateless ``sid=None``
    impersonation path during a Redis startup outage while stateful tokens
    still fail closed in ``get_token_claims``.
    """
    redis = getattr(connection.app.state, "redis", None)
    return RedisRefreshTokenRepository(redis) if redis is not None else None


async def get_auth_service(
    account_store: Annotated[AuthAccountStore, Depends(get_account_store)],
    token_repo: Annotated[RefreshTokenRepository, Depends(get_refresh_token_repository)],
    connection: HTTPConnection,
) -> AuthService:
    session_factory = getattr(connection.app.state, "db_session_local", None)
    provisioner = (
        PersonalTenantProvisioner(session_factory, build_personal_tenant_store, account_store)
        if session_factory is not None
        else None
    )
    return AuthService(
        account_store,
        token_repo,
        session_factory=session_factory,
        password_hasher=Argon2PasswordHasher(),
        token_issuer=UrlSafeOneTimeTokenIssuer(),
        token_digester=Sha256OneTimeTokenDigester(),
        access_token_issuer=JwtAccessTokenIssuer(),
        refresh_token_issuer=JwtRefreshTokenIssuer(),
        refresh_token_material_deriver=HmacRefreshTokenMaterialDeriver(),
        refresh_token_decoder=JwtRefreshTokenDecoder(),
        oauth_state_signer=ItsDangerousOAuthStateSigner(),
        oauth_state_verifier=ItsDangerousOAuthStateVerifier(),
        provisioner=provisioner,
    )


async def get_tenant_membership_service(
    connection: HTTPConnection,
    account_store: Annotated[AuthAccountStore, Depends(get_account_store)],
) -> TenantMembershipService:
    """Build the authoritative SQL membership service for tenant APIs."""
    session_factory = getattr(connection.app.state, "db_session_local", None)
    if session_factory is None:
        message = "PostgreSQL is unavailable"
        raise InfrastructureException(message)
    return TenantMembershipService(session_factory, account_store=account_store)


# ── Token extraction ──────────────────────────────────────────────────────────


async def _extract_raw_token(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_http_bearer)],
) -> str:
    """Console requests use their session cookie; API clients can use bearer auth."""
    console = "x-agent-console" in request.headers
    if console and "authorization" in request.headers:
        msg = "Console requests require a session cookie"
        raise UnauthorizedException(msg)
    if credentials is not None:
        return credentials.credentials
    cookie_token: str | None = request.cookies.get("access_token")
    if cookie_token:
        return cookie_token
    msg = "Not authenticated"
    raise UnauthorizedException(msg)


def _read_authorization_header_token(connection: HTTPConnection) -> str | None:
    authorization = connection.headers.get("authorization")
    if not authorization:
        return None

    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    return token


def extract_raw_token_from_connection(connection: HTTPConnection) -> str:
    """Read a bearer token from an HTTP or WebSocket connection."""
    header_token = _read_authorization_header_token(connection)
    if header_token:
        return header_token

    cookie_token: str | None = connection.cookies.get("access_token")
    if cookie_token:
        return cookie_token

    msg = "Not authenticated"
    raise UnauthorizedException(msg)


def _requires_console_session(request: Request) -> bool:
    return "x-agent-console" in request.headers


async def get_token_claims(
    raw_token: Annotated[str, Depends(_extract_raw_token)],
    token_repo: Annotated[
        RefreshTokenRepository | None, Depends(get_optional_refresh_token_repository)
    ],
    requires_console_session: Annotated[bool, Depends(_requires_console_session)] = False,
) -> TokenClaims:
    """Decode claims and verify the Redis-backed session before user hydration.

    ``sid=None`` is reserved for short-lived stateless impersonation tokens,
    which intentionally use their JWT expiry as the revocation boundary.
    """
    claims: TokenClaims = decode_token(raw_token)
    if claims.token_type != _ACCESS_TOKEN_TYPE:
        msg = "Expected an access token"
        raise UnauthorizedException(msg)
    if requires_console_session and claims.sid is None:
        msg = "Console requests require a revocable session"
        raise UnauthorizedException(msg)
    await _verify_access_session(claims, token_repo)
    set_request_actor(claims.sub)
    return claims


async def _verify_access_session(
    claims: TokenClaims, token_repo: RefreshTokenRepository | None
) -> None:
    """Shared revocation gate for HTTP and WebSocket access tokens.

    ``sid=None`` (stateless impersonation) skips the store by design; any
    session-bound token must resolve to a live session whose authorization
    revision still matches — a missing ``authz_revision`` fails closed.
    """
    if claims.sid is None:
        return
    if token_repo is None:
        raise InfrastructureException(
            detail="Session store unavailable",
            retryable=True,
            data={"operation": "session_verification"},
        )
    session_result = await token_repo.get_session(claims.sid)
    if isinstance(session_result, Failure):
        error = session_result.failure()
        if isinstance(error, AuthInfrastructureError):
            raise InfrastructureException(
                detail="Session store unavailable",
                error_code=error.code,
                retryable=error.retryable,
                data=error.details,
            )
        msg = "Unable to verify session"
        raise UnauthorizedException(msg)
    session = session_result.unwrap()
    if (
        session is None
        or session.user_id != claims.sub
        or session.expires_at <= datetime.now(UTC)
        or claims.authz_revision is None
        or session.authz_revision != claims.authz_revision
    ):
        msg = "Session expired or revoked"
        raise UnauthorizedException(msg)


async def _decode_and_verify_ws_token(
    websocket: WebSocket, token_repo: RefreshTokenRepository | None
) -> TokenClaims:
    raw_token = extract_raw_token_from_connection(websocket)
    claims = decode_token(raw_token)
    if claims.token_type != _ACCESS_TOKEN_TYPE:
        msg = "Expected an access token"
        raise UnauthorizedException(msg)
    await _verify_access_session(claims, token_repo)
    return claims


async def get_websocket_token_claims(
    websocket: WebSocket,
    token_repo: Annotated[
        RefreshTokenRepository | None, Depends(get_optional_refresh_token_repository)
    ] = None,
) -> TokenClaims:
    """Decode access-token claims during WebSocket handshake.

    Runs the same revocation gate as HTTP, so a revoked session cannot open
    a socket that the sweeper would only close later. Rejections ride the
    WebSocket close contract (1008 + the shared session-rejected reason the
    Agent Saul handshake uses), not HTTP errors: the dependency runs before
    the endpoint's own handshake checks, and browsers cannot read an HTTP
    handshake failure's status or body.
    """
    try:
        claims = await _decode_and_verify_ws_token(websocket, token_repo)
    except (UnauthorizedException, InfrastructureException) as exc:
        raise WebSocketException(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Session expired or revoked",
        ) from exc
    set_request_actor(claims.sub)
    return claims


def _websocket_tenant_selector(websocket: WebSocket) -> str | None:
    """Read the browser-safe tenant selector without widening authority.

    Browsers cannot set arbitrary handshake headers, so ``tenant_id`` in the
    WebSocket URL complements ``x-tenant-id``.  If both are present they must
    agree; the selected value is still passed through SQL membership
    resolution below and is never treated as authority by itself.
    """
    candidates: list[str] = []

    def add_candidate(value: object) -> None:
        if not isinstance(value, str):
            message = "Invalid tenant selector"
            raise ForbiddenException(message)
        if not _TENANT_SELECTOR_PATTERN.fullmatch(value):
            message = "Invalid tenant selector"
            raise ForbiddenException(message)
        candidates.append(value)

    header_values = websocket.headers.getlist("x-tenant-id")
    query_values = websocket.query_params.getlist("tenant_id")
    for value in (*header_values, *query_values):
        add_candidate(value)

    # A browser may offer subprotocols during the handshake but cannot set a
    # custom header.  Only an explicitly namespaced protocol is interpreted as
    # a selector; ordinary application protocols (``json``, ``graphql-ws``)
    # remain transport negotiation and never become authority input.
    scope = getattr(websocket, "scope", {})
    offered = scope.get("subprotocols", ()) if isinstance(scope, dict) else ()
    if not isinstance(offered, (list, tuple)):
        message = "Invalid tenant selector"
        raise ForbiddenException(message)
    for protocol in offered:
        if not isinstance(protocol, str):
            message = "Invalid tenant selector"
            raise ForbiddenException(message)
        for prefix in _TENANT_SUBPROTOCOL_PREFIXES:
            if protocol.startswith(prefix):
                add_candidate(protocol[len(prefix) :])
                break

    if not candidates:
        return None
    selected = candidates[0]
    if any(value != selected for value in candidates[1:]):
        message = "Conflicting tenant selectors"
        raise ForbiddenException(message)
    return selected


async def get_current_websocket_authorization_context(
    websocket: WebSocket,
    claims: Annotated[TokenClaims, Depends(get_websocket_token_claims)],
    account_store: Annotated[AuthAccountStore, Depends(get_account_store)],
    membership_service: Annotated[TenantMembershipService, Depends(get_tenant_membership_service)],
) -> AuthorizationContext:
    """Resolve live tenant/legal authority for a WebSocket session.

    A WebSocket can remain open across a role change, so the JWT is only an
    identity/session hint here.  The account store is consulted at admission;
    Agent Saul re-resolves it again before each HITL resume.
    """
    result = await account_store.find_by_id(claims.sub)
    if isinstance(result, Failure):
        error = result.failure()
        if isinstance(error, AuthInfrastructureError):
            raise InfrastructureException(
                detail="Unable to resolve live authorization",
                error_code=error.code,
                retryable=error.retryable,
                data=error.details,
            )
        message = "User not found"
        raise UnauthorizedException(message)
    account = result.unwrap()
    if account is None or not account.is_active:
        message = "Account is disabled or unavailable"
        raise UnauthorizedException(message)
    tenant_id = _websocket_tenant_selector(websocket)
    selected = await membership_service.resolve_tenant(
        user_id=account.id,
        requested_tenant_id=tenant_id,
    )
    if isinstance(selected, Failure):
        _raise_tenant_selection_failure(selected.failure())
    tenant_id = selected.unwrap()
    live = await membership_service.get_live_authorization(
        tenant_id=tenant_id,
        user_id=account.id,
    )
    if isinstance(live, Failure):
        error = live.failure()
        if isinstance(error, AuthInfrastructureError):
            # SQL being unreachable is a retryable outage (503), never a 403
            # denial: the retryability bit must survive the mapping.
            raise InfrastructureException(
                detail=error.message,
                error_code=error.code,
                retryable=error.retryable,
                data=error.details,
            )
        message = "Tenant authorization is unavailable"
        raise ForbiddenException(message)
    legal_roles, self_review_allowed, role_revision = live.unwrap()
    return _build_authorization_context(
        claims=claims,
        account=account,
        tenant_id=tenant_id,
        roles=legal_roles,
        self_review_allowed=self_review_allowed,
        role_revision=role_revision,
    )


async def get_current_user_result(
    claims: Annotated[TokenClaims, Depends(get_token_claims)],
    account_store: Annotated[AuthAccountStore, Depends(get_account_store)],
) -> AuthResult[AuthAccount]:
    """Hydrate the current user while preserving repository failures as typed Results."""
    result = await account_store.find_by_id(claims.sub)
    if isinstance(result, Failure):
        error = result.failure()
        if isinstance(error, AuthNotFoundError | AuthValidationError):
            return Failure(
                AuthAuthenticationError(
                    message="User not found",
                    details={"user_id": claims.sub},
                    source="auth_dependency",
                )
            )
        return Failure(error)
    account = result.unwrap()
    if account is None:
        return Failure(
            AuthAuthenticationError(
                message="User not found",
                details={"user_id": claims.sub},
                source="auth_dependency",
            )
        )
    return Success(account)


async def get_current_user(
    result: Annotated[AuthResult[AuthAccount], Depends(get_current_user_result)],
) -> AuthAccount:
    """Resolve the typed user result at FastAPI's exception-native dependency boundary."""
    if isinstance(result, Failure):
        error = result.failure()
        match error:
            case AuthValidationError():
                raise ValidationException(
                    detail=error.message, error_code=error.code, data=error.details
                )
            case AuthNotFoundError() | AuthSessionNotFoundError():
                raise NotFoundException(
                    resource="Auth resource", identifier=None, error_code=error.code
                )
            case AuthConflictError() | AuthAdminConflictError():
                raise ConflictException(
                    detail=error.message, error_code=error.code, data=error.details
                )
            case AuthAuthenticationError() | AuthRefreshReuseError():
                raise UnauthorizedException(detail=error.message, error_code=error.code)
            case AuthAuthorizationError() | AuthAdminAuthorizationError():
                raise ForbiddenException(detail=error.message, error_code=error.code)
            case AuthProvisioningPendingError():
                # Durable provisioning pending: retryable conflict, never a
                # denial and never invalid credentials.
                raise ConflictException(
                    detail=error.message, error_code=error.code, data=error.details
                )
            case AuthInfrastructureError() | AuthAdminInfrastructureError():
                raise InfrastructureException(
                    detail=error.message,
                    error_code=error.code,
                    retryable=error.retryable,
                    data=error.details,
                )
            case _ as unreachable:
                assert_never(unreachable)
    return result.unwrap()


async def get_current_active_user(
    account: Annotated[AuthAccount, Depends(get_current_user)],
) -> AuthAccount:
    if not account.is_active:
        msg = "Account is disabled"
        raise UnauthorizedException(msg)
    return account


async def get_current_authorization_context(
    claims: Annotated[TokenClaims, Depends(get_token_claims)],
    account: Annotated[AuthAccount, Depends(get_current_active_user)],
    membership_service: Annotated[TenantMembershipService, Depends(get_tenant_membership_service)],
    connection: HTTPConnection,
) -> AuthorizationContext:
    """Resolve the live tenant and legal roles for the current principal.

    Token claims identify a session, but they are deliberately not the source
    of current tenant authorization.  SQL membership and tenant policy are
    loaded on every request, so this context remains safe after legal-role
    changes or a long-lived WebSocket resume.  Platform session revisions are
    validated separately against the Mongo account/session store.
    """
    # ``x-tenant-id`` is a selector, not authority: the SQL membership query
    # below validates it.  With one membership SQL selects it automatically;
    # with multiple memberships omitting the selector fails closed.
    selected = await membership_service.resolve_tenant(
        user_id=account.id,
        requested_tenant_id=connection.headers.get("x-tenant-id"),
    )
    if isinstance(selected, Failure):
        _raise_tenant_selection_failure(selected.failure())
    tenant_id = selected.unwrap()
    live = await membership_service.get_live_authorization(
        tenant_id=tenant_id,
        user_id=account.id,
    )
    if isinstance(live, Failure):
        error = live.failure()
        if isinstance(error, AuthInfrastructureError):
            # Infrastructure failure must stay retryable (503), never degrade
            # into a 403 denial or a non-retryable 500.
            raise InfrastructureException(
                detail=error.message,
                error_code=error.code,
                retryable=error.retryable,
                data=error.details,
            )
        message = "Tenant authorization is unavailable"
        raise ForbiddenException(message)
    legal_roles, self_review_allowed, role_revision = live.unwrap()
    return _build_authorization_context(
        claims=claims,
        account=account,
        tenant_id=tenant_id,
        roles=legal_roles,
        self_review_allowed=self_review_allowed,
        role_revision=role_revision,
    )


def _raise_tenant_selection_failure(error: object) -> NoReturn:
    """Translate SQL tenant-selection failures at the HTTP/WS boundary."""
    if isinstance(error, AuthInfrastructureError):
        raise InfrastructureException(
            detail=error.message,
            error_code=error.code,
            retryable=error.retryable,
            data=error.details,
        )
    if isinstance(error, AuthAuthorizationError | AuthConflictError):
        raise ForbiddenException(detail=error.message, error_code=error.code)
    raise ForbiddenException(detail="Tenant authorization is unavailable")


async def get_current_verified_user(
    account: Annotated[AuthAccount, Depends(get_current_active_user)],
) -> AuthAccount:
    if not account.is_verified:
        msg = "Email not verified"
        raise UnauthorizedException(msg)
    return account


class ProfilePrincipal(NamedTuple):
    """Identity and session correlation handed to HTTP consumer slices."""

    user_id: str
    session_id: str | None


async def resolve_profile_principal(request: Request) -> ProfilePrincipal:
    """Authenticate a request for a consumer slice through the existing chain.

    Consumer HTTP adapters may import only ``auth.public``, which is
    transport-neutral. The composition root stores this resolver on app state
    so those adapters can reuse the exact dependency chain below without
    importing auth's transport or security internals.
    """
    raw_token = extract_raw_token_from_connection(request)
    token_repo = await get_optional_refresh_token_repository(request)
    claims = await get_token_claims(raw_token, token_repo)
    account = await get_current_user(
        await get_current_user_result(claims, await get_account_store())
    )
    verified = await get_current_verified_user(await get_current_active_user(account))
    return ProfilePrincipal(user_id=verified.id, session_id=claims.sid)


# ── RBAC guards (live account state) ─────────────────────────────────────────


def require_permission(*permissions: Permission) -> Callable[..., Awaitable[AuthorizationContext]]:
    """Dependency factory that checks live permissions after session validation.

    The returned context deliberately exposes live account state separately
    from token claims. Handlers needing identity should use ``context.user_id``
    rather than reaching into claim role/permission fields.

    Usage: Depends(require_permission(Permission.USERS_READ, Permission.USERS_WRITE))
    """

    async def _guard(
        claims: Annotated[TokenClaims, Depends(get_token_claims)],
        account: Annotated[AuthAccount, Depends(get_current_active_user)],
        authorization: Annotated[
            AuthorizationContext | None, Depends(get_current_authorization_context)
        ] = None,
    ) -> AuthorizationContext:
        if authorization is None:
            # Direct invocation compatibility for non-FastAPI callers.  The
            # production dependency graph always supplies live SQL context.
            if claims.authz_revision is not None and account.role_revision != claims.authz_revision:
                msg = "Authorization changed; please authenticate again"
                raise ForbiddenException(msg)
            for perm in permissions:
                if perm.value not in account.permissions:
                    msg = f"Missing required permission: {perm.value}"
                    raise ForbiddenException(msg)
            return AuthorizationContext(
                claims=claims,
                account=account,
                authoritative_tenant_id=getattr(account, "tenant_id", ""),
                authoritative_legal_roles=getattr(account, "legal_roles", (LegalRole.ANALYST,)),
                authoritative_self_review_allowed=False,
                authoritative_role_revision=account.role_revision,
            )
        claims = authorization.claims
        account = authorization.account
        if claims.authz_revision is not None and account.role_revision != claims.authz_revision:
            msg = "Authorization changed; please authenticate again"
            raise ForbiddenException(msg)
        for perm in permissions:
            if perm.value not in account.permissions:
                msg = f"Missing required permission: {perm.value}"
                raise ForbiddenException(msg)
        return authorization

    return _guard


def require_role(*roles: UserRole) -> Callable[..., Awaitable[AuthorizationContext]]:
    """Dependency factory that checks the live account role after session validation.

    Usage: Depends(require_role(UserRole.ADMIN, UserRole.MODERATOR))
    """

    async def _guard(
        claims: Annotated[TokenClaims, Depends(get_token_claims)],
        account: Annotated[AuthAccount, Depends(get_current_active_user)],
        authorization: Annotated[
            AuthorizationContext | None, Depends(get_current_authorization_context)
        ] = None,
    ) -> AuthorizationContext:
        if authorization is None:
            if claims.authz_revision is not None and account.role_revision != claims.authz_revision:
                msg = "Authorization changed; please authenticate again"
                raise ForbiddenException(msg)
            if account.role not in roles:
                msg = "Insufficient role for this operation"
                raise ForbiddenException(msg)
            return AuthorizationContext(
                claims=claims,
                account=account,
                authoritative_tenant_id=getattr(account, "tenant_id", ""),
                authoritative_legal_roles=getattr(account, "legal_roles", (LegalRole.ANALYST,)),
                authoritative_self_review_allowed=False,
                authoritative_role_revision=account.role_revision,
            )
        claims = authorization.claims
        account = authorization.account
        if claims.authz_revision is not None and account.role_revision != claims.authz_revision:
            msg = "Authorization changed; please authenticate again"
            raise ForbiddenException(msg)
        if account.role not in roles:
            msg = "Insufficient role for this operation"
            raise ForbiddenException(msg)
        return authorization

    return _guard


def require_legal_role(*roles: LegalRole) -> Callable[..., Awaitable[AuthorizationContext]]:
    """Require a tenant-scoped legal role, independent of platform RBAC."""

    async def _guard(
        claims: Annotated[TokenClaims, Depends(get_token_claims)],
        account: Annotated[AuthAccount, Depends(get_current_active_user)],
        authorization: Annotated[
            AuthorizationContext | None, Depends(get_current_authorization_context)
        ] = None,
    ) -> AuthorizationContext:
        if authorization is None:
            if claims.authz_revision is not None and account.role_revision != claims.authz_revision:
                msg = "Authorization changed; please authenticate again"
                raise ForbiddenException(msg)
            if not account.legal_roles or not any(
                legal_role in account.legal_roles for legal_role in roles
            ):
                msg = "Insufficient legal role for this operation"
                raise ForbiddenException(msg)
            return AuthorizationContext(
                claims=claims,
                account=account,
                authoritative_tenant_id=getattr(account, "tenant_id", ""),
                authoritative_legal_roles=getattr(account, "legal_roles", (LegalRole.ANALYST,)),
                authoritative_self_review_allowed=False,
                authoritative_role_revision=account.role_revision,
            )
        claims = authorization.claims
        account = authorization.account
        if claims.authz_revision is not None and account.role_revision != claims.authz_revision:
            msg = "Authorization changed; please authenticate again"
            raise ForbiddenException(msg)
        if not authorization.legal_roles or not any(
            legal_role in authorization.legal_roles for legal_role in roles
        ):
            msg = "Insufficient legal role for this operation"
            raise ForbiddenException(msg)
        return authorization

    return _guard


def require_platform_admin() -> Callable[..., Awaitable[AuthorizationContext]]:
    """Explicit platform-administration guard (never a legal-role alias)."""
    return require_role(UserRole.ADMIN)


def require_tenant_corpus_admin() -> Callable[..., Awaitable[AuthorizationContext]]:
    """Require corpus-admin authority for the route's exact tenant."""

    async def _guard(
        tenant_id: Annotated[str, Path(min_length=1, max_length=255)],
        authorization: Annotated[AuthorizationContext, Depends(get_current_authorization_context)],
    ) -> AuthorizationContext:
        if authorization.tenant_id != tenant_id:
            message = "Tenant membership does not grant access to this tenant"
            raise ForbiddenException(message)
        if not authorization.has_legal_role(LegalRole.CORPUS_ADMIN):
            message = "Corpus-admin authority is required"
            raise ForbiddenException(message)
        return authorization

    return _guard


def require_tenant_membership_admin() -> Callable[..., Awaitable[AuthorizationContext]]:
    """Allow tenant corpus admins, with an explicit platform-admin override.

    The override is intentionally based on ``UserRole.ADMIN`` (platform RBAC),
    never on the tenant-scoped ``corpus_admin`` legal role.
    """

    async def _guard(
        tenant_id: Annotated[str, Path(min_length=1, max_length=255)],
        authorization: Annotated[AuthorizationContext, Depends(get_current_authorization_context)],
    ) -> AuthorizationContext:
        if authorization.account.role == UserRole.ADMIN:
            return authorization
        if authorization.tenant_id != tenant_id:
            message = "Tenant membership does not grant access to this tenant"
            raise ForbiddenException(message)
        if not authorization.has_legal_role(LegalRole.CORPUS_ADMIN):
            message = "Corpus-admin authority is required"
            raise ForbiddenException(message)
        return authorization

    return _guard


# ── Annotated aliases — import and use directly in router signatures ───────────

CurrentUser = Annotated[AuthAccount, Depends(get_current_active_user)]
CurrentVerifiedUser = Annotated[AuthAccount, Depends(get_current_verified_user)]
CurrentClaims = Annotated[TokenClaims, Depends(get_token_claims)]
CurrentAuthorizationContext = Annotated[
    AuthorizationContext, Depends(get_current_authorization_context)
]
WebSocketClaims = Annotated[TokenClaims, Depends(get_websocket_token_claims)]
WebSocketAuthorizationContext = Annotated[
    AuthorizationContext, Depends(get_current_websocket_authorization_context)
]
AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]
TenantMembershipServiceDep = Annotated[
    TenantMembershipService, Depends(get_tenant_membership_service)
]
