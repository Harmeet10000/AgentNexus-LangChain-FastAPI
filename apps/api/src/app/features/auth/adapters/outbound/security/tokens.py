"""Concrete JWT/OAuth adapters and shared JWT decode.

Role and permissions travel as plain strings (the JWT wire format), so this
module never imports the auth feature's `UserRole`/`Permission` enums —
callers pass `.value`. The default role below is the token contract's default,
not auth policy.

`AuthService` receives the adapter classes below through application-owned
ports. The module-level `decode_token` remains the read-only decoder used by
HTTP/WebSocket adapters; the rate-limit identity adapter below delegates to
the same internal validator as `JwtRefreshTokenDecoder`.
"""

from __future__ import annotations

import hmac
import time
from datetime import timedelta
from hashlib import sha256
from typing import TYPE_CHECKING, override
from uuid import uuid4

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from joserfc.errors import ExpiredTokenError, JoseError
from joserfc.jwk import OctKey, RSAKey
from joserfc.jwt import JWTClaimsRegistry
from joserfc.jwt import decode as jwt_decode
from joserfc.jwt import encode as jwt_encode
from pydantic import ValidationError

from app.features.auth.application.dto.token_claims import TokenClaims
from app.features.auth.application.ports.oauth_state import OAuthStateSigner, OAuthStateVerifier
from app.features.auth.application.ports.session_tokens import (
    AccessTokenIssuer,
    RefreshTokenDecoder,
    RefreshTokenIssuer,
    RefreshTokenMaterialDeriver,
)
from app.platform.config import get_settings
from app.utils import UnauthorizedException

if TYPE_CHECKING:
    from typing import Any

    from app.features.auth.application.ports.session_tokens import DecodedRefreshToken

_DEFAULT_ROLE = "user"

OAUTH_STATE_COOKIE = "oauth_state"


def _jwt_key() -> bytes:
    return get_settings().JWT_SECRET_KEY.get_secret_value().encode()


def _jwt_oct_key() -> OctKey:
    k = _jwt_key()
    return OctKey(k, k)


def _jwt_key_material(value: str) -> str:
    """Accept PEM keys from environment variables and secret managers."""
    return value.replace("\\n", "\n")


def _jwt_rsa_key(*, private: bool) -> RSAKey:
    settings = get_settings()
    material = settings.JWT_PRIVATE_KEY if private else settings.JWT_PUBLIC_KEY
    if material is None or not material.get_secret_value().strip():
        kind = "private" if private else "public"
        message = f"JWT {kind} RSA key is not configured"
        raise RuntimeError(message)
    return RSAKey.import_key(_jwt_key_material(material.get_secret_value()))


def _jwt_signing_key() -> OctKey | RSAKey:
    settings = get_settings()
    if settings.JWT_ALGORITHM == "HS256":
        return _jwt_oct_key()
    return _jwt_rsa_key(private=True)


def _jwt_verification_key() -> OctKey | RSAKey:
    settings = get_settings()
    if settings.JWT_ALGORITHM == "HS256":
        return _jwt_oct_key()
    return _jwt_rsa_key(private=False)


def _jwt_header() -> dict[str, str]:
    settings = get_settings()
    return {"alg": settings.JWT_ALGORITHM, "kid": settings.JWT_KEY_ID}


def _jwt_encode(claims: dict[str, Any]) -> str:
    settings = get_settings()
    return jwt_encode(
        _jwt_header(),
        claims,
        _jwt_signing_key(),
        algorithms=[settings.JWT_ALGORITHM],
    )


def _issue_access_token(
    user_id: str,
    session_id: str,
    role: str,
    permissions: frozenset[str],
    *,
    authz_revision: int = 0,
    expire_minutes: int | None = None,
) -> tuple[str, int]:
    settings = get_settings()
    expire_mins = expire_minutes or settings.ACCESS_TOKEN_EXPIRE_MINUTES
    now = int(time.time())
    expire_secs = int(timedelta(minutes=expire_mins).total_seconds())

    claims = {
        "sub": user_id,
        "iss": settings.JWT_ISSUER,
        "iat": now,
        "exp": now + expire_secs,
        "jti": str(uuid4()),
        "sid": session_id,  # session_id for /sessions listing without a DB hit
        "role": role,
        "permissions": list(permissions),
        "authz_revision": authz_revision,
        "aud": "auth",
        "type": "access",
    }
    token = _jwt_encode(claims)
    return token, expire_secs


def _issue_refresh_token(
    user_id: str,
    session_id: str,
    device_id: str,
    expire_days: int | None = None,
    *,
    family_id: str | None = None,
    token_id: str | None = None,
    token_secret: str | None = None,
    generation: int | None = None,
    parent_jti: str | None = None,
    expire_seconds: int | None = None,
    authz_revision: int | None = None,
) -> tuple[str, int]:
    settings = get_settings()
    expire_d = expire_days or settings.REFRESH_TOKEN_EXPIRE_DAYS
    now = int(time.time())
    expire_secs = expire_seconds or int(timedelta(days=expire_d).total_seconds())

    claims = {
        "sub": user_id,
        "iss": settings.JWT_ISSUER,
        "iat": now,
        "exp": now + expire_secs,
        "jti": token_id or session_id,
        "sid": session_id if family_id is not None else None,
        "device_id": device_id,
        "aud": "auth",
        "type": "refresh",
    }
    if family_id is not None:
        claims.update(
            {
                "family_id": family_id,
                "parent_jti": parent_jti,
                "refresh_generation": generation,
                "refresh_secret": token_secret,
                "authz_revision": authz_revision,
            }
        )
    token = _jwt_encode(claims)
    return token, expire_secs


def _derive_refresh_material(family_id: str, generation: int) -> tuple[str, str]:
    key = _jwt_key()
    context = f"refresh-family:{family_id}:{generation}".encode()
    secret = hmac.new(key, context, sha256).hexdigest()
    token_id = hmac.new(key, b"id:" + context, sha256).hexdigest()
    return token_id, secret


def _decode_token(token: str) -> TokenClaims:
    try:
        settings = get_settings()
        token_obj = jwt_decode(
            token,
            _jwt_verification_key(),
            algorithms=[settings.JWT_ALGORITHM],
        )
        JWTClaimsRegistry().validate(token_obj.claims)
    except ExpiredTokenError as exc:
        msg = "Token has expired"
        raise UnauthorizedException(msg) from exc
    except JoseError as exc:
        msg = "Invalid token"
        raise UnauthorizedException(msg) from exc

    settings = get_settings()
    if token_obj.claims.get("iss") != settings.JWT_ISSUER:
        issuer_error = "Invalid token issuer"
        raise UnauthorizedException(issuer_error)
    audience = token_obj.claims.get("aud")
    if audience is not None and audience != "auth":
        audience_error = "Invalid token audience"
        raise UnauthorizedException(audience_error)

    return TokenClaims(
        sub=token_obj.claims["sub"],
        jti=token_obj.claims["jti"],
        sid=token_obj.claims.get("sid"),
        role=token_obj.claims.get("role", _DEFAULT_ROLE),
        permissions=token_obj.claims.get("permissions", []),
        token_type=token_obj.claims.get("type", "access"),
        authz_revision=token_obj.claims.get("authz_revision"),
        device_id=token_obj.claims.get("device_id"),
        impersonated_by=token_obj.claims.get("impersonated_by"),  # ← new
        audience=audience,
        family_id=token_obj.claims.get("family_id"),
        parent_jti=token_obj.claims.get("parent_jti"),
        refresh_generation=token_obj.claims.get("refresh_generation"),
        refresh_secret=token_obj.claims.get("refresh_secret"),
    )


def decode_token(token: str) -> TokenClaims:
    """Decode and validate a JWT. Raises UnauthorizedException on any failure."""
    return _decode_token(token)


def resolve_rate_limit_identity(raw_token: str) -> str | None:
    """Resolve a valid access token to its namespaced rate-limit identity."""
    try:
        claims = decode_token(raw_token)
    except (UnauthorizedException, ValidationError, KeyError):
        return None
    if claims.token_type != "access":  # noqa: S105 — JWT type discriminator, not a credential
        return None
    return f"user:{claims.sub}"


def create_impersonation_token(
    target_user_id: str,
    target_role: str,
    target_permissions: frozenset[str],
    admin_user_id: str,
    expire_minutes: int = 15,
) -> tuple[str, int]:
    """Short-lived access token embedding who impersonated whom.

    No refresh token is issued. No session is stored in Redis.
    The 15-minute TTL IS the revocation mechanism — no blacklist needed.
    """
    settings = get_settings()
    now = int(time.time())
    expire_secs = int(timedelta(minutes=expire_minutes).total_seconds())

    claims = {
        "sub": target_user_id,
        "iss": settings.JWT_ISSUER,
        "iat": now,
        "exp": now + expire_secs,
        "jti": str(uuid4()),
        "sid": None,
        "role": target_role,
        "permissions": list(target_permissions),
        "type": "access",
        "impersonated_by": admin_user_id,
    }
    token = _jwt_encode(claims)
    return token, expire_secs


def _state_signer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(get_settings().OAUTH_STATE_SECRET.get_secret_value())


def _sign_oauth_state(state: str, provider: str) -> str:
    return _state_signer().dumps({"state": state, "provider": provider})


def _verify_oauth_state(
    signed: str,
    state: str,
    provider: str,
    max_age: int = 300,
) -> bool:
    try:
        data: dict[str, Any] = _state_signer().loads(signed, max_age=max_age)
        return data.get("state") == state and data.get("provider") == provider
    except (BadSignature, SignatureExpired):
        return False


class JwtAccessTokenIssuer(AccessTokenIssuer):
    """Concrete HS256 access-token issuer."""

    @override
    def issue(
        self,
        user_id: str,
        session_id: str,
        role: str,
        permissions: frozenset[str],
        *,
        authz_revision: int = 0,
        expire_minutes: int | None = None,
    ) -> tuple[str, int]:
        return _issue_access_token(
            user_id,
            session_id,
            role,
            permissions,
            authz_revision=authz_revision,
            expire_minutes=expire_minutes,
        )


class JwtRefreshTokenIssuer(RefreshTokenIssuer):
    """Concrete HS256 refresh-token issuer."""

    @override
    def issue(
        self,
        *,
        user_id: str,
        session_id: str,
        device_id: str,
        family_id: str | None = None,
        token_id: str | None = None,
        token_secret: str | None = None,
        generation: int | None = None,
        parent_jti: str | None = None,
        expire_seconds: int | None = None,
        authz_revision: int | None = None,
    ) -> tuple[str, int]:
        return _issue_refresh_token(
            user_id,
            session_id,
            device_id,
            family_id=family_id,
            token_id=token_id,
            token_secret=token_secret,
            generation=generation,
            parent_jti=parent_jti,
            expire_seconds=expire_seconds,
            authz_revision=authz_revision,
        )


class HmacRefreshTokenMaterialDeriver(RefreshTokenMaterialDeriver):
    """Concrete HMAC-SHA256 refresh material derivation."""

    @override
    def derive(self, family_id: str, generation: int) -> tuple[str, str]:
        return _derive_refresh_material(family_id, generation)


class JwtRefreshTokenDecoder(RefreshTokenDecoder):
    """Concrete refresh-token decoder/validator."""

    @override
    def decode(self, token: str) -> DecodedRefreshToken:
        return _decode_token(token)


class ItsDangerousOAuthStateSigner(OAuthStateSigner):
    """Concrete stateless OAuth state signer."""

    @override
    def sign(self, state: str, provider: str) -> str:
        return _sign_oauth_state(state, provider)


class ItsDangerousOAuthStateVerifier(OAuthStateVerifier):
    """Concrete stateless OAuth state verifier."""

    @override
    def verify(self, signed: str, state: str, provider: str) -> bool:
        return _verify_oauth_state(signed, state, provider)


__all__ = [
    "OAUTH_STATE_COOKIE",
    "HmacRefreshTokenMaterialDeriver",
    "ItsDangerousOAuthStateSigner",
    "ItsDangerousOAuthStateVerifier",
    "JwtAccessTokenIssuer",
    "JwtRefreshTokenDecoder",
    "JwtRefreshTokenIssuer",
    "create_impersonation_token",
    "decode_token",
    "resolve_rate_limit_identity",
]
