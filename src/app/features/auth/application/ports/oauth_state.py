"""Application-owned OAuth state capabilities."""

from __future__ import annotations

from typing import Protocol


class OAuthStateSigner(Protocol):
    """Sign the CSRF state bound to an OAuth transaction."""

    def sign(self, state: str, provider: str) -> str: ...


class OAuthStateVerifier(Protocol):
    """Verify a signed OAuth state against the caller-supplied state/provider."""

    def verify(self, signed: str, state: str, provider: str) -> bool: ...


__all__ = ["OAuthStateSigner", "OAuthStateVerifier"]
