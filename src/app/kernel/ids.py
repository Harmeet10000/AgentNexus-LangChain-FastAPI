"""Helpers for consistent cross-feature identity values.

The project currently uses UUIDs and feature-local keys directly, but when
multiple slices need the same semantics (request IDs, correlation IDs,
customer IDs, invoice IDs) it is useful to centralize the validation and
formatting logic here instead of repeating ad hoc string handling.
"""

from __future__ import annotations

from collections import UserString
from typing import Protocol
from uuid import UUID, uuid4

__all__ = [
    "CorrelationId",
    "IdGenerator",
    "RequestId",
    "SystemIdGenerator",
    "new_uuid",
    "normalize_uuid",
]


class IdGenerator(Protocol):
    """Minimum identity capability required by domain factories."""

    def new(self) -> UUID: ...


class SystemIdGenerator:
    """Production identifier adapter backed by RFC 4122 UUID4."""

    @staticmethod
    def new() -> UUID:
        return uuid4()


_SYSTEM_ID_GENERATOR = SystemIdGenerator()


def new_uuid() -> UUID:
    """Generate a new RFC 4122 UUID."""
    return _SYSTEM_ID_GENERATOR.new()


def normalize_uuid(value: str | UUID) -> UUID:
    """Coerce a UUID-like value to a canonical UUID instance."""
    return value if isinstance(value, UUID) else UUID(str(value))


class RequestId(UserString):
    """Typed request identifier used for logs, tracing, and web requests."""

    @classmethod
    def new(cls) -> RequestId:
        return cls(str(new_uuid()))


class CorrelationId(UserString):
    """Typed correlation identifier for propagating trace context across calls."""

    @classmethod
    def new(cls) -> CorrelationId:
        return cls(str(new_uuid()))
