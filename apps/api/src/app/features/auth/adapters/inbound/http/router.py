import re
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, Path, Query, Request
from fastapi.responses import RedirectResponse, Response
from pydantic import ValidationError
from returns.result import Failure, Success

from app.features.auth.adapters.outbound.mongodb.account_repository import (
    RedisRefreshTokenRepository,
)
from app.features.auth.adapters.outbound.postgres.personal_tenant_store import (
    build_personal_tenant_store,
)
from app.features.auth.adapters.outbound.security.passwords import (
    Argon2PasswordHasher,
    Sha256OneTimeTokenDigester,
    UrlSafeOneTimeTokenIssuer,
)
from app.features.auth.adapters.outbound.security.tokens import (
    OAUTH_STATE_COOKIE,
    HmacRefreshTokenMaterialDeriver,
    ItsDangerousOAuthStateSigner,
    ItsDangerousOAuthStateVerifier,
    JwtAccessTokenIssuer,
    JwtRefreshTokenDecoder,
    JwtRefreshTokenIssuer,
    decode_token,
)
from app.features.auth.application.dto.authentication import (
    LoginRequest,
    OAuthLinkConfirmationResponse,
    RegisterRequest,
    SessionResponse,
    TokenResponse,
    UserResponse,
)
from app.features.auth.application.personal_tenant_provisioning import (
    PersonalTenantProvisioner,
)
from app.features.auth.application.service import AuthService
from app.features.auth.domain.errors import AuthAuthenticationError, AuthValidationError
from app.platform.config import get_settings
from app.platform.db.redis import get_redis
from app.platform.http.result.render import APIResponse, http_response, render_result
from app.platform.http.same_origin import has_same_origin
from app.platform.resilience.rate_limit import get_rate_limiter
from app.utils import ForbiddenException, UnauthorizedException

from .dependencies import (
    AuthServiceDep,
    CurrentClaims,
    CurrentUser,
    CurrentVerifiedUser,
    TenantMembershipServiceDep,
    get_account_store,
)
from .dto import (
    ForgotPasswordRequest,
    LogoutRequest,
    OAuthAuthorizeResponse,
    OAuthLinkConfirmRequest,
    RefreshRequest,
    ResendVerificationRequest,
    ResetPasswordRequest,
    TenantChoiceResponse,
    TenantChoicesResponse,
    VerifyEmailRequest,
)

router = APIRouter(prefix="/auth", tags=["auth"])

_ACCESS_TOKEN_COOKIE = "access_token"
_CONSOLE_REFRESH_COOKIE = "__Secure-console_refresh"
_CONSOLE_REFRESH_PATH = "/api/v2/auth"
_OAUTH_RETURN_COOKIE = "__Secure-console_return"
_CONSOLE_RETURN_PATH = re.compile(
    r"/console/(?:|account|search|administration|retrieval-feedback|"
    r"(?:documents|agent-saul|crawler|billing)(?:/[a-zA-Z0-9_:-][a-zA-Z0-9._:-]{0,254})?)"
)


def _console_return_path(path: str | None) -> str:
    return path if path and _CONSOLE_RETURN_PATH.fullmatch(path) else "/console/"


def _console_auth_request(request: Request) -> bool:
    if "x-agent-console" not in request.headers:
        return False
    if not has_same_origin(request) or "authorization" in request.headers:
        raise ForbiddenException(detail="A same-origin console cookie request is required")
    return True


def _set_auth_cookies(response: Response, tokens: TokenResponse, *, console: bool) -> None:
    response.set_cookie(
        _ACCESS_TOKEN_COOKIE,
        tokens.access_token,
        httponly=True,
        secure=True,
        samesite="lax",
        max_age=tokens.expires_in,
    )
    if console:
        response.set_cookie(
            _CONSOLE_REFRESH_COOKIE,
            tokens.refresh_token,
            path=_CONSOLE_REFRESH_PATH,
            httponly=True,
            secure=True,
            samesite="strict",
            max_age=get_settings().REFRESH_TOKEN_EXPIRE_DAYS * 86_400,
        )


def _delete_console_refresh_cookie(response: Response) -> None:
    response.delete_cookie(
        _CONSOLE_REFRESH_COOKIE,
        path=_CONSOLE_REFRESH_PATH,
        secure=True,
        httponly=True,
        samesite="strict",
    )


@router.get("/tenants")
async def list_tenant_choices(
    account: CurrentUser,
    service: TenantMembershipServiceDep,
    response: Response,
) -> APIResponse[TenantChoicesResponse]:
    """List this principal's tenant choices for the console selector."""
    result = await service.list_tenant_choices_for_user(user_id=account.id)
    if isinstance(result, Failure):
        return render_result(
            Failure(result.failure()), response, message="Tenant choices unavailable"
        )
    tenants = [
        TenantChoiceResponse(
            tenant_id=choice.tenant_id,
            display_name=choice.display_name,
            can_manage_corpus=choice.can_manage_corpus,
        )
        for choice in result.unwrap()
    ]
    return render_result(
        Success(TenantChoicesResponse(tenants=tenants)), response, message="Tenant choices loaded"
    )


def _delete_access_token_cookie(response: Response) -> None:
    response.delete_cookie(
        _ACCESS_TOKEN_COOKIE,
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )


def _defer_access_token_cookie_deletion(request: Request, *, console: bool = False) -> None:
    """Carry the deletion header through the global exception response."""
    cookie_response = Response()
    _delete_access_token_cookie(cookie_response)
    if console:
        _delete_console_refresh_cookie(cookie_response)
    request.state.deferred_response_headers = [
        ("set-cookie", value) for value in cookie_response.headers.getlist("set-cookie")
    ]


# Per-endpoint-class scopes keep each quota independent per IP: without a
# scope, register consumption depletes the shared bucket and login gets
# throttled before its own limit is touched.
limit_register = get_rate_limiter(burst=3, rate=3, period=60, scope="register")
limit_login = get_rate_limiter(burst=5, rate=5, period=60, scope="login")
# Same scoping rule as register/login: forgot-password and resend-verification
# are 300s-window classes whose budgets must not bleed into each other (or
# into any future unscoped limiter) through the raw `rl:gcra:{ip}` bucket.
limit_forgot_password = get_rate_limiter(burst=3, rate=3, period=300, scope="forgot-password")
limit_resend_verification = get_rate_limiter(
    burst=2, rate=2, period=300, scope="resend-verification"
)


# Read this before you read the code: The auth router is the most complex part of the codebase, so it's worth a high-level overview before diving in. The main goals here are:
# 1. Handle all authentication-related routes: registration, login, logout, token refresh, email verification, password reset, and OAuth2.
# 2. Implement robust RBAC guards against live account state on protected routes.
# 3. Apply rate limiting to sensitive endpoints to mitigate abuse (e.g. login, registration, password reset).
# The code is organized into three main sections:
# 1. Dependencies: Wiring up repositories and services, plus token extraction and claims decoding.
# 2. Public routes: Registration, login, email verification, password reset, and OAuth2 endpoints that don't require authentication.
# 3. Protected routes: Endpoints that require a valid JWT and appropriate permissions, with the guards implemented as dependencies that hydrate live account state.

# Protected Routes
# Everything chains through FastAPI's dependency injection. The base chain is:
# _extract_raw_token          # Bearer header OR cookie fallback
#     → get_token_claims      # decode + validate JWT + Redis session
#         → get_current_user  # MongoDB lookup for live user state
#             → get_current_active_user
#                 → get_current_verified_user
# Each step is a dependency that calls the one above it. You pick the right entry point for how much validation a route needs:
# python# Only needs a valid JWT and live Redis session
# async def endpoint(claims: CurrentClaims): ...

# # Needs live user object + active check
# async def endpoint(user: CurrentVerifiedUser): ...
# CurrentClaims, CurrentVerifiedUser etc. are just Annotated aliases — they make the chain invisible at the call site.

# RBAC
# Two dependency factories — require_permission and require_role. Both validate live account state after JWT/session checks and return AuthorizationContext:
# def require_permission(*permissions: Permission):
#     async def _guard(...) -> AuthorizationContext:
#         user_perms = set(account.permissions)
#         for perm in permissions:
#             if perm.value not in user_perms:
#                 raise ForbiddenException(...)
#         return AuthorizationContext(claims=claims, account=account)
#     return _guard
# require_role does the same but checks account.role. Use a typed context parameter when the handler needs the authenticated subject:
# python# Via dependencies= (no return value needed in handler)
# @router.get("/", dependencies=[Depends(require_permission(Permission.USERS_READ))])

# # Via parameter (when handler needs the live-authorized subject)
# async def update_role(
#     authorization: Annotated[AuthorizationContext, Depends(require_permission(Permission.USERS_WRITE))]
# ):
#     await service.update_role(..., requesting_admin_id=authorization.user_id)
# Permissions remain embedded in the JWT for context, but live account state is authoritative for privileged routes. This ensures role changes and deactivation take effect after session invalidation.


# Live RBAC costs a MongoDB account lookup, but closes the stale-claims window for privileged routes. FastAPI dependency caching avoids repeating that chain within one request. Keep route-level dependencies for handlers that do not need the returned context; use the typed context alone when the handler needs the requester identity.


# ── Registration and login ─────────────────────────────────────────────────────


@router.post(
    "/register",
    status_code=201,
    dependencies=[Depends(limit_register)],
)
async def register(
    body: RegisterRequest,
    service: AuthServiceDep,
    response: Response,
) -> APIResponse[UserResponse]:
    result = await service.register(body)
    return render_result(
        result,
        response,
        message="Registration successful. Check your email to verify your account.",
        success_status=201,
    )


@router.post("/login", dependencies=[Depends(limit_login)])
async def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    service: AuthServiceDep,
) -> APIResponse[TokenResponse]:
    console = _console_auth_request(request)
    ip: str | None = request.client.host if request.client else None
    user_agent: str | None = request.headers.get("user-agent")

    result = await service.login(body, ip=ip, user_agent=user_agent)
    if isinstance(result, Failure):
        return render_result(result, response, message="Login successful")
    _set_auth_cookies(response, result.unwrap(), console=console)
    if console:
        return http_response("Login successful")
    return render_result(result, response, message="Login successful")


async def _revoke_legacy_console_session(
    request: Request, response: Response, service: AuthService
) -> APIResponse[None]:
    """End sessions established before the separate console refresh cookie existed."""
    access = request.cookies.get(_ACCESS_TOKEN_COOKIE)
    if access:
        try:
            claims = decode_token(access)
        except (UnauthorizedException, ValidationError, KeyError):
            return http_response("Logged out successfully")
        if claims.token_type == "access" and claims.sid:
            result = await service.revoke_session(claims.sid, claims.sub)
            return render_result(result, response, message="Logged out successfully")
    return http_response("Logged out successfully")


@router.post("/logout", response_model=APIResponse[None])
async def logout(
    request: Request,
    response: Response,
    service: AuthServiceDep,
    body: LogoutRequest | None = None,
) -> APIResponse[None]:
    console = _console_auth_request(request)
    if console and body is not None:
        raise ForbiddenException(detail="Console logout uses the session cookie")
    _delete_access_token_cookie(response)
    if console:
        _delete_console_refresh_cookie(response)
    _defer_access_token_cookie_deletion(request, console=console)
    token = (
        request.cookies.get(_CONSOLE_REFRESH_COOKIE)
        if console
        else (body.refresh_token if body else None)
    )
    if not token:
        if console:
            return await _revoke_legacy_console_session(request, response, service)
        raise ForbiddenException(detail="A refresh credential is required")
    result = await service.logout(token)
    return render_result(result, response, message="Logged out successfully")


@router.post("/refresh")
async def refresh_token(
    request: Request,
    response: Response,
    service: AuthServiceDep,
    body: RefreshRequest | None = None,
) -> APIResponse[TokenResponse]:
    console = _console_auth_request(request)
    if console and body is not None:
        raise ForbiddenException(detail="Console refresh uses the session cookie")
    token = (
        request.cookies.get(_CONSOLE_REFRESH_COOKIE)
        if console
        else (body.refresh_token if body else None)
    )
    if not token:
        return render_result(
            Failure(AuthAuthenticationError(message="Sign in to continue")),
            response,
            message="Session unavailable",
        )
    result = await service.refresh(token)
    if isinstance(result, Failure):
        return render_result(result, response, message="Token refreshed")
    _set_auth_cookies(response, result.unwrap(), console=console)
    if console:
        return http_response("Session refreshed")
    return render_result(result, response, message="Token refreshed")


# ── Email verification ─────────────────────────────────────────────────────────


@router.post("/verify-email", response_model=APIResponse[None])
async def verify_email(
    body: VerifyEmailRequest,
    service: AuthServiceDep,
    response: Response,
) -> APIResponse[None]:
    result = await service.verify_email(body.token)
    return render_result(result, response, message="Email verified successfully")


@router.post(
    "/resend-verification",
    response_model=APIResponse[None],
    dependencies=[Depends(limit_resend_verification)],
)
async def resend_verification(
    body: ResendVerificationRequest,
    service: AuthServiceDep,
    response: Response,
) -> APIResponse[None]:
    result = await service.resend_verification(body.email)
    return render_result(
        result, response, message="If that email is registered, a verification link has been sent"
    )


# ── Password reset ─────────────────────────────────────────────────────────────


@router.post(
    "/forgot-password",
    response_model=APIResponse[None],
    dependencies=[Depends(limit_forgot_password)],
)
async def forgot_password(
    body: ForgotPasswordRequest,
    service: AuthServiceDep,
    response: Response,
) -> APIResponse[None]:
    result = await service.forgot_password(body.email)
    return render_result(
        result, response, message="If that email is registered, a reset link has been sent"
    )


@router.post("/reset-password", response_model=APIResponse[None])
async def reset_password(
    body: ResetPasswordRequest,
    service: AuthServiceDep,
    response: Response,
) -> APIResponse[None]:
    result = await service.reset_password(body.token, body.new_password)
    return render_result(
        result, response, message="Password reset successfully. All sessions have been revoked."
    )


# ── OAuth2 ─────────────────────────────────────────────────────────────────────


@router.get("/oauth/{provider}/authorize")
async def oauth_authorize(
    provider: Annotated[str, Path()],
    response: Response,
    service: AuthServiceDep,
    return_to: Annotated[str | None, Query(max_length=300)] = None,
) -> APIResponse[OAuthAuthorizeResponse] | APIResponse[tuple[str, str]]:
    result = await service.oauth_get_authorization_url(provider)
    if isinstance(result, Failure):
        return render_result(result, response, message="Authorization URL generation failed")
    url, signed_state = result.unwrap()
    # samesite="lax" is intentional — "strict" blocks cookies on cross-site redirects,
    # which is exactly the OAuth callback redirect from the provider.
    response.set_cookie(
        OAUTH_STATE_COOKIE,
        signed_state,
        httponly=True,
        secure=True,
        samesite="lax",
        max_age=300,
    )
    if return_to is not None:
        response.set_cookie(
            _OAUTH_RETURN_COOKIE,
            _console_return_path(return_to),
            httponly=True,
            secure=True,
            samesite="lax",
            max_age=300,
        )
    return http_response(
        "Authorization URL generated",
        data=OAuthAuthorizeResponse(authorization_url=url, provider=provider),
    )


@router.get("/oauth/{provider}/link/authorize")
async def oauth_link_authorize(
    provider: Annotated[str, Path()],
    claims: CurrentClaims,
    response: Response,
    service: AuthServiceDep,
) -> APIResponse[OAuthAuthorizeResponse]:
    """Start linking a provider to the already authenticated account."""
    result = await service.oauth_link_get_authorization_url(
        provider,
        user_id=claims.sub,
        session_id=claims.sid,
        authz_revision=claims.authz_revision,
    )
    if isinstance(result, Failure):
        return render_result(result, response, message="OAuth account linking could not start")
    url, signed_state = result.unwrap()
    response.set_cookie(
        OAUTH_STATE_COOKIE,
        signed_state,
        httponly=True,
        secure=True,
        samesite="lax",
        max_age=300,
    )
    return http_response(
        "OAuth account-link authorization URL generated",
        data=OAuthAuthorizeResponse(authorization_url=url, provider=provider),
    )


def _oauth_session_redirect(
    frontend_url: str, tokens: TokenResponse, return_to: str | None
) -> RedirectResponse:
    console = return_to is not None or urlsplit(frontend_url).path.rstrip("/") == "/console"
    callback_url = (
        _console_return_path(return_to)
        if console
        else f"{frontend_url}/auth/callback#refresh_token={tokens.refresh_token}"
    )
    redirect = RedirectResponse(url=callback_url, status_code=302)
    redirect.delete_cookie(OAUTH_STATE_COOKIE)
    redirect.delete_cookie(_OAUTH_RETURN_COOKIE, secure=True, httponly=True, samesite="lax")
    _set_auth_cookies(redirect, tokens, console=console)
    return redirect


@router.get("/oauth/{provider}/callback", response_model=None)
async def oauth_callback(
    provider: Annotated[str, Path()],
    request: Request,
    response: Response,
    *,
    code: Annotated[str | None, Query()] = None,
    state: Annotated[str | None, Query()] = None,
    error: Annotated[str | None, Query()] = None,
) -> Response | APIResponse[TokenResponse | OAuthLinkConfirmationResponse | None]:
    settings = get_settings()
    frontend_url = settings.FRONTEND_URL.rstrip("/")

    if error:
        if _OAUTH_RETURN_COOKIE in request.cookies:
            return RedirectResponse(url="/console/auth/error", status_code=302)
        return RedirectResponse(url=f"{frontend_url}/auth/error?reason={error}")

    if not code or not state:
        return render_result(
            Failure(
                AuthValidationError(
                    message="Missing code or state in OAuth callback", source="auth_router"
                )
            ),
            response,
            message="OAuth callback failed",
        )

    signed_state: str | None = request.cookies.get(OAUTH_STATE_COOKIE)
    if not signed_state:
        return render_result(
            Failure(
                AuthAuthenticationError(message="Missing OAuth state cookie", source="auth_router")
            ),
            response,
            message="OAuth callback failed",
        )

    # Resolve service manually — can't use AuthServiceDep with mixed Response return types

    account_store = await get_account_store()
    token_repo = RedisRefreshTokenRepository(await get_redis(request))
    session_factory = getattr(request.app.state, "db_session_local", None)
    provisioner = (
        PersonalTenantProvisioner(session_factory, build_personal_tenant_store, account_store)
        if session_factory is not None
        else None
    )
    service = AuthService(
        account_store,
        token_repo,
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

    ip = request.client.host if request.client else None
    user_agent = request.headers.get("user-agent")

    result = await service.oauth_callback(
        provider=provider,
        code=code,
        state=state,
        signed_state=signed_state,
        ip=ip,
        user_agent=user_agent,
    )
    if isinstance(result, Failure):
        return render_result(result, response, message="OAuth callback failed")
    payload = result.unwrap()
    if isinstance(payload, OAuthLinkConfirmationResponse):
        redirect = RedirectResponse(
            # Keep the bearer-like confirmation token out of server-side
            # request logs and Referer headers; the frontend reads the hash.
            url=f"{frontend_url}/auth/link/confirm#action_token={payload.action_token}",
            status_code=302,
        )
        redirect.delete_cookie(OAUTH_STATE_COOKIE)
        return redirect
    return _oauth_session_redirect(frontend_url, payload, request.cookies.get(_OAUTH_RETURN_COOKIE))


@router.get("/oauth/link/{action_token}")
async def oauth_link_preview(
    action_token: Annotated[str, Path()],
    claims: CurrentClaims,
    service: AuthServiceDep,
    response: Response,
) -> APIResponse[OAuthLinkConfirmationResponse]:
    result = await service.oauth_link_preview(
        action_token,
        user_id=claims.sub,
        session_id=claims.sid,
    )
    return render_result(result, response, message="OAuth identity ready for confirmation")


@router.post("/oauth/link/{action_token}/confirm")
async def oauth_link_confirm(
    action_token: Annotated[str, Path()],
    body: OAuthLinkConfirmRequest,
    claims: CurrentClaims,
    service: AuthServiceDep,
    response: Response,
) -> APIResponse[None]:
    result = await service.oauth_link_confirm(
        action_token,
        user_id=claims.sub,
        session_id=claims.sid,
        authz_revision=claims.authz_revision,
        confirm=body.confirm,
    )
    return render_result(result, response, message="OAuth account linked")


@router.delete("/oauth/{provider}/link")
async def oauth_unlink(
    provider: Annotated[str, Path()],
    claims: CurrentClaims,
    service: AuthServiceDep,
    response: Response,
) -> APIResponse[None]:
    result = await service.oauth_unlink(
        provider,
        user_id=claims.sub,
        session_id=claims.sid,
        authz_revision=claims.authz_revision,
    )
    return render_result(result, response, message="OAuth account unlinked")


# ── Protected endpoints ────────────────────────────────────────────────────────


@router.get("/me")
async def get_me(user: CurrentVerifiedUser) -> APIResponse[UserResponse]:
    result = UserResponse(
        id=str(user.id),
        email=user.email,
        full_name=user.full_name,
        avatar_url=user.avatar_url,
        role=user.role.value,
        is_verified=user.is_verified,
        is_active=user.is_active,
        created_at=user.created_at,
    )
    return http_response("User profile", data=result)


@router.get("/sessions")
async def list_sessions(
    claims: CurrentClaims,
    service: AuthServiceDep,
    response: Response,
) -> APIResponse[list[SessionResponse]]:
    result = await service.list_sessions(
        user_id=claims.sub,
        current_session_id=claims.sid,
    )
    return render_result(result, response, message="Active sessions")


@router.delete("/sessions/{session_id}")
async def revoke_session(
    session_id: Annotated[str, Path()],
    claims: CurrentClaims,
    service: AuthServiceDep,
    request: Request,
    response: Response,
) -> APIResponse[list[str]]:
    # Task 3.4: revoke and close any live WebSocket connections for the session
    result = await service.revoke_session_and_close_connections(
        session_id=session_id,
        user_id=claims.sub,
        ws_security_service=request.app.state.websocket_security,
    )
    return render_result(result, response, message="Session revoked")


@router.delete("/sessions", response_model=APIResponse[None])
async def revoke_all_sessions(
    claims: CurrentClaims,
    service: AuthServiceDep,
    response: Response,
    keep_current: Annotated[bool, Query()] = True,
) -> APIResponse[None]:
    result = await service.revoke_all_sessions(
        user_id=claims.sub,
        except_session_id=claims.sid if keep_current else None,
    )
    return render_result(
        result,
        response,
        message="All other sessions revoked" if keep_current else "All sessions revoked",
    )
