"""Application-owned credential capabilities used by auth use cases.

Adapters are composed outside the application layer. These protocols carry no
library, transport, or storage detail.
"""

from __future__ import annotations

from typing import Protocol


class PasswordHasher(Protocol):
    """Hash, verify and age-check stored account passwords."""

    def hash(self, password: str) -> str: ...

    def verify(self, hashed: str, plain: str) -> bool: ...

    def needs_rehash(self, hashed: str) -> bool: ...


class OneTimeTokenIssuer(Protocol):
    """Issue a raw single-use token whose plaintext leaves via email only."""

    def issue(self) -> str: ...


class OneTimeTokenDigester(Protocol):
    """Digest a raw one-time token for storage and lookup."""

    def digest(self, token: str) -> str: ...


__all__ = [
    "OneTimeTokenDigester",
    "OneTimeTokenIssuer",
    "PasswordHasher",
]
