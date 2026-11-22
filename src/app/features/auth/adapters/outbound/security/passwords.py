"""Concrete password and one-time-token credential adapters."""

from __future__ import annotations

import hashlib
import secrets
from typing import override

from argon2 import PasswordHasher as Argon2Hasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.features.auth.application.ports.credentials import (
    OneTimeTokenDigester,
    OneTimeTokenIssuer,
    PasswordHasher,
)

_hasher = Argon2Hasher(
    time_cost=2,
    memory_cost=65536,  # 64 MB
    parallelism=2,
    hash_len=32,
    salt_len=16,
)


class Argon2PasswordHasher(PasswordHasher):
    """Argon2id password credential adapter."""

    @override
    def hash(self, password: str) -> str:
        return _hasher.hash(password)

    @override
    def verify(self, hashed: str, plain: str) -> bool:
        try:
            return _hasher.verify(hashed, plain)
        except VerifyMismatchError:
            return False
        except (VerificationError, InvalidHashError):
            return False

    @override
    def needs_rehash(self, hashed: str) -> bool:
        """True when the stored hash uses weaker parameters than current config."""
        return _hasher.check_needs_rehash(hashed)


class UrlSafeOneTimeTokenIssuer(OneTimeTokenIssuer):
    """Issue cryptographically secure URL-safe one-time tokens."""

    @override
    def issue(self) -> str:
        return secrets.token_urlsafe(32)


class Sha256OneTimeTokenDigester(OneTimeTokenDigester):
    """SHA-256 digest stored in DB; raw tokens travel only via email."""

    @override
    def digest(self, token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()


__all__ = [
    "Argon2PasswordHasher",
    "Sha256OneTimeTokenDigester",
    "UrlSafeOneTimeTokenIssuer",
]
