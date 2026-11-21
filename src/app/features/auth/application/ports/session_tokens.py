"""Application-owned session token capabilities.

The use case decides when a session token must be issued, decoded, or
rotated. JWT algorithms, claim encoding, and HMAC material derivation stay in
the adapter layer.
"""

from __future__ import annotations

from typing import Protocol


class DecodedRefreshToken(Protocol):
    """The refresh-claim view consumed by auth use cases."""

    @property
    def sub(self) -> str: ...

    @property
    def jti(self) -> str: ...

    @property
    def sid(self) -> str | None: ...

    @property
    def token_type(self) -> str: ...

    @property
    def family_id(self) -> str | None: ...

    @property
    def refresh_secret(self) -> str | None: ...

    @property
    def refresh_generation(self) -> int | None: ...

    @property
    def device_id(self) -> str | None: ...


class AccessTokenIssuer(Protocol):
    """Issue access tokens for authenticated sessions."""

    def issue(
        self,
        user_id: str,
        session_id: str,
        role: str,
        permissions: frozenset[str],
        *,
        authz_revision: int = 0,
        expire_minutes: int | None = None,
    ) -> tuple[str, int]: ...


class RefreshTokenIssuer(Protocol):
    """Issue legacy or family-bound refresh tokens."""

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
    ) -> tuple[str, int]: ...


class RefreshTokenMaterialDeriver(Protocol):
    """Derive refresh token id/secret without storing raw material."""

    def derive(self, family_id: str, generation: int) -> tuple[str, str]: ...


class RefreshTokenDecoder(Protocol):
    """Decode and validate refresh tokens presented to the use case."""

    def decode(self, token: str) -> DecodedRefreshToken: ...


__all__ = [
    "AccessTokenIssuer",
    "DecodedRefreshToken",
    "RefreshTokenDecoder",
    "RefreshTokenIssuer",
    "RefreshTokenMaterialDeriver",
]
