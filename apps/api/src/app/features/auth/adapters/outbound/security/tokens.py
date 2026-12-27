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

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from joserfc.errors import DecodeError, ExpiredTokenError, JoseError
from joserfc.jwk import OctKey
from joserfc.jws import extract_compact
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

    from joserfc.jwk import RSAKey

    from app.features.auth.application.ports.session_tokens import DecodedRefreshToken

_DEFAULT_ROLE = "user"
_ACCESS_TOKEN_TYPE = "access"  # noqa: S105 — JWT type discriminator, not a credential

OAUTH_STATE_COOKIE = "oauth_state"


def _jwt_key() -> bytes:
    return get_settings().JWT_SECRET_KEY.get_secret_value().encode()


def _jwt_oct_key() -> OctKey:
    k = _jwt_key()
    return OctKey(k, k)


def _jwt_signing_key() -> OctKey | RSAKey:
    settings = get_settings()
    if settings.JWT_ALGORITHM == "HS256":
        return _jwt_oct_key()
    if settings.jwt_private_rsa_key is None:
        message = "JWT private RSA key is not available"
        raise RuntimeError(message)
    return settings.jwt_private_rsa_key


def _jwt_verification_key() -> OctKey | RSAKey:
    settings = get_settings()
    if settings.JWT_ALGORITHM == "HS256":
        return _jwt_oct_key()
    if settings.jwt_public_rsa_key is None:
        message = "JWT public RSA key is not available"
        raise RuntimeError(message)
    return settings.jwt_public_rsa_key


def _jwt_verification_keyring() -> list[tuple[str | None, OctKey | RSAKey]]:
    """Current key first, previous rotation key second (verify-only)."""
    settings = get_settings()
    ring: list[tuple[str | None, OctKey | RSAKey]] = [
        (settings.JWT_KEY_ID, _jwt_verification_key())
    ]
    previous_secret = settings.JWT_PREVIOUS_SECRET_KEY
    if (
        previous_secret is not None
        and previous_secret.get_secret_value().strip()
        and settings.JWT_ALGORITHM == "HS256"
    ):
        previous = previous_secret.get_secret_value().encode()
        ring.append((settings.JWT_PREVIOUS_KEY_ID, OctKey(previous, previous)))
    elif settings.jwt_previous_public_rsa_key is not None:
        ring.append((settings.JWT_PREVIOUS_KEY_ID, settings.jwt_previous_public_rsa_key))
    return ring


def _jwt_header(claims: dict[str, Any] | None = None) -> dict[str, str]:
    settings = get_settings()
    token_type = (claims or {}).get("type", "access")
    typ = {"access": "at+jwt", "refresh": "rt+jwt"}.get(str(token_type), "JWT")
    return {"alg": settings.JWT_ALGORITHM, "kid": settings.JWT_KEY_ID, "typ": typ}


def _jwt_encode(claims: dict[str, Any]) -> str:
    settings = get_settings()
    return jwt_encode(
        _jwt_header(claims),
        claims,
        _jwt_signing_key(),
        algorithms=[settings.JWT_ALGORITHM],
    )


def _peek_kid(token: str) -> str | None:
    """Read the unverified ``kid`` for key selection only; signature still enforced."""
    try:
        header = extract_compact(token.encode()).protected
    except Exception:  # noqa: BLE001 — malformed tokens fall through to signature failure
        return None
    kid = header.get("kid")
    return kid if isinstance(kid, str) else None


def _decode_with_keyring(token: str, settings: Any) -> Any:
    ring = _jwt_verification_keyring()
    kid = _peek_kid(token)
    if kid is not None:
        # A presented kid selects exactly one key; unknown kids fail closed
        # instead of falling back to trying every key in the ring.
        ordered = [entry for entry in ring if entry[0] == kid]
        if not ordered:
            message = "Unknown token key id"
            raise DecodeError(message)
    else:
        ordered = ring
    last_error: JoseError | None = None
    for _entry_kid, key in ordered:
        try:
            return jwt_decode(token, key, algorithms=[settings.JWT_ALGORITHM])
        except ExpiredTokenError:
            raise
        except JoseError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    message = "No JWT verification key available"
    raise RuntimeError(message)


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
        "scope": " ".join(sorted(permissions)),
        "authz_revision": authz_revision,
        "aud": settings.JWT_AUDIENCE,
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
        "aud": settings.JWT_AUDIENCE,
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


def _refresh_material_key() -> bytes:
    """Purpose-separated key so refresh derivation never reuses the signing secret raw."""
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"auth:refresh-token-material:v1",
    ).derive(_jwt_key())


def _derive_refresh_material(family_id: str, generation: int) -> tuple[str, str]:
    key = _refresh_material_key()
    context = f"refresh-family:{family_id}:{generation}".encode()
    secret = hmac.new(key, context, sha256).hexdigest()
    token_id = hmac.new(key, b"id:" + context, sha256).hexdigest()
    return token_id, secret


def _accepted_issuers(settings: Any) -> set[str]:
    """Current issuer plus the previous one during an issuer-rotation overlap."""
    issuers = {settings.JWT_ISSUER}
    previous_issuer = settings.JWT_PREVIOUS_ISSUER.strip()
    if previous_issuer:
        issuers.add(previous_issuer)
    return issuers


def _decode_token(token: str) -> TokenClaims:
    """Verify signature (keyring by ``kid``) and require the standard claims.

    Fail-closed: a token missing ``iss``/``aud``/``exp``/``iat``/``sub``/``jti``/
    ``type`` is rejected, never defaulted. A present ``typ`` must be the
    ``at+jwt``/``rt+jwt`` value matching the ``type`` claim, except the legacy
    library-default ``JWT`` typ (pre-``typ`` tokens), which the required
    ``type`` claim still separates. Token lifetime (``exp - iat``) is capped
    regardless of issuer-side overrides.
    """
    settings = get_settings()
    try:
        token_obj = _decode_with_keyring(token, settings)
        registry = JWTClaimsRegistry(
            # Issuer value is checked manually below so a previous issuer
            # (rotation overlap) also verifies; presence stays essential.
            iss={"essential": True},
            aud={"essential": True, "value": settings.JWT_AUDIENCE},
            exp={"essential": True},
            iat={"essential": True},
            sub={"essential": True},
            jti={"essential": True},
            type={"essential": True, "values": [_ACCESS_TOKEN_TYPE, "refresh"]},
        )
        registry.validate(token_obj.claims)
    except ExpiredTokenError as exc:
        msg = "Token has expired"
        raise UnauthorizedException(msg) from exc
    except JoseError as exc:
        msg = "Invalid token"
        raise UnauthorizedException(msg) from exc

    claims_dict = token_obj.claims
    if claims_dict.get("iss") not in _accepted_issuers(settings) or claims_dict.get("aud") != (
        settings.JWT_AUDIENCE
    ):
        msg = "Invalid token issuer or audience"
        raise UnauthorizedException(msg)
    token_type = claims_dict["type"]
    header_typ = token_obj.header.get("typ") if isinstance(token_obj.header, dict) else None
    if header_typ is not None and header_typ != "JWT":
        expected_typ = "at+jwt" if token_type == _ACCESS_TOKEN_TYPE else "rt+jwt"
        if header_typ != expected_typ:
            msg = "Invalid token type header"
            raise UnauthorizedException(msg)
    try:
        lifetime = int(claims_dict["exp"]) - int(claims_dict["iat"])
    except (KeyError, TypeError, ValueError) as exc:
        msg = "Invalid token claims"
        raise UnauthorizedException(msg) from exc
    max_lifetime = 3600 if token_type == _ACCESS_TOKEN_TYPE else 90 * 86_400
    if lifetime <= 0 or lifetime > max_lifetime:
        msg = "Invalid token lifetime"
        raise UnauthorizedException(msg)

    permissions = claims_dict.get("permissions", [])
    if not isinstance(permissions, list) or not all(
        isinstance(permission, str) for permission in permissions
    ):
        msg = "Invalid token permissions"
        raise UnauthorizedException(msg)
    scope_claim = claims_dict.get("scope")
    if scope_claim is not None and not isinstance(scope_claim, str):
        msg = "Invalid token scope"
        raise UnauthorizedException(msg)
    if scope_claim and set(scope_claim.split()) != set(permissions):
        msg = "Token scope does not match permissions"
        raise UnauthorizedException(msg)
    scope = scope_claim or " ".join(permissions)
    audience = claims_dict.get("aud")
    try:
        return TokenClaims(
            sub=claims_dict["sub"],
            jti=claims_dict["jti"],
            sid=claims_dict.get("sid"),
            role=claims_dict.get("role", _DEFAULT_ROLE),
            permissions=permissions,
            token_type=token_type,
            scope=scope,
            authz_revision=claims_dict.get("authz_revision"),
            device_id=claims_dict.get("device_id"),
            impersonated_by=claims_dict.get("impersonated_by"),
            audience=audience if isinstance(audience, str) else None,
            family_id=claims_dict.get("family_id"),
            parent_jti=claims_dict.get("parent_jti"),
            refresh_generation=claims_dict.get("refresh_generation"),
            refresh_secret=claims_dict.get("refresh_secret"),
        )
    except (KeyError, ValidationError, TypeError) as exc:
        msg = "Invalid token claims"
        raise UnauthorizedException(msg) from exc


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
        "scope": " ".join(sorted(target_permissions)),
        "aud": settings.JWT_AUDIENCE,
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
    """Concrete issuer for the configured JWT signing algorithm."""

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
    """Concrete refresh-token issuer for the configured JWT algorithm."""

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
