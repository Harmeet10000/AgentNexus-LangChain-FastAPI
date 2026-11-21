"""Redis outbound adapter for the pending-revocation pass cursor."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from redis.exceptions import RedisError

from app.features.auth.adapters.persistence.redis.pending_revocation_keys import CURSOR_KEY
from app.features.auth.application.ports.pending_revocation import (
    PendingRevocationCursorStore,
    PendingRevocationStateError,
)

if TYPE_CHECKING:
    from redis.asyncio import Redis


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class RedisPendingRevocationCursorStore(PendingRevocationCursorStore):
    """Owns cursor key, raw conversion and Redis failure translation."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    @override
    async def read_offset(self) -> int:
        try:
            raw = await self._redis.get(CURSOR_KEY)
        except RedisError as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_cursor_read"
            ) from exc
        try:
            return int(_text(raw) if raw is not None else "0")
        except (TypeError, ValueError) as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_cursor_decode"
            ) from exc

    @override
    async def write_offset(self, offset: int, *, ttl_seconds: int) -> None:
        try:
            await self._redis.set(CURSOR_KEY, str(offset), ex=ttl_seconds)
        except RedisError as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_cursor_write"
            ) from exc


__all__ = ["RedisPendingRevocationCursorStore"]
