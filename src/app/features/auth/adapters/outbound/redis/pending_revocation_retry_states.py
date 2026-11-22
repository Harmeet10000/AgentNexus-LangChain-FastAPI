"""Redis outbound adapter for pending-revocation retry and GC state."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, override

from redis.exceptions import RedisError

from app.features.auth.adapters.outbound.redis.pending_revocation_keys import (
    LEASE_PREFIX,
    RETRY_GC_CURSOR,
    RETRY_PREFIX,
)
from app.features.auth.application.ports.pending_revocation import (
    PendingRevocationRetryGcStore,
    PendingRevocationRetryStateStore,
    PendingRevocationStateError,
    RetryState,
    RetryStatePage,
)

if TYPE_CHECKING:
    from redis.asyncio import Redis

    from app.features.auth.application.ports.pending_revocation import PendingRevocationLease


_SET_RETRY_IF_OWNER_SCRIPT = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then
    return 0
end
return redis.call('SET', KEYS[2], ARGV[2])
"""
_DELETE_RETRY_IF_OWNER_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[2])
end
return 0
"""


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _retry_key(user_id: str) -> str:
    return RETRY_PREFIX + user_id


def _lease_key(user_id: str) -> str:
    return LEASE_PREFIX + user_id


def _decode_state(raw: object, revision: int) -> RetryState:
    if raw is None:
        return RetryState(revision=revision)
    try:
        value = json.loads(_text(raw))
        if not isinstance(value, dict) or int(value.get("revision", -1)) != revision:
            return RetryState(revision=revision)
        return RetryState(
            revision=revision,
            attempts=max(0, int(value.get("attempts", 0))),
            next_attempt_at=max(0.0, float(value.get("next_attempt_at", 0))),
            last_error_category=(
                str(value["last_error_category"])
                if value.get("last_error_category") is not None
                else None
            ),
            poisoned=bool(value.get("poisoned", False)),
        )
    except (TypeError, ValueError, json.JSONDecodeError):
        # A malformed operational record must never block security cleanup.
        return RetryState(revision=revision)


class RedisPendingRevocationRetryStateStore(PendingRevocationRetryStateStore):
    """Owns retry keys, JSON encoding, Lua fencing and driver errors."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    @override
    async def read(self, user_id: str, revision: int) -> RetryState:
        try:
            raw = await self._redis.get(_retry_key(user_id))
        except RedisError as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_retry_state_read", user_id=user_id
            ) from exc
        return _decode_state(raw, revision)

    @override
    async def write_if_owner(self, lease: PendingRevocationLease, state: RetryState) -> bool:
        try:
            saved = await self._redis.eval(
                _SET_RETRY_IF_OWNER_SCRIPT,
                2,
                _lease_key(lease.user_id),
                _retry_key(lease.user_id),
                lease.owner_token,
                state.model_dump_json(),
            )
        except RedisError as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_retry_state_write", user_id=lease.user_id
            ) from exc
        return bool(saved)

    @override
    async def delete_if_owner(self, lease: PendingRevocationLease) -> bool:
        try:
            deleted = await self._redis.eval(
                _DELETE_RETRY_IF_OWNER_SCRIPT,
                2,
                _lease_key(lease.user_id),
                _retry_key(lease.user_id),
                lease.owner_token,
            )
        except RedisError as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_retry_state_delete", user_id=lease.user_id
            ) from exc
        return bool(deleted)


class RedisPendingRevocationRetryGcStore(PendingRevocationRetryGcStore):
    """Owns retry-GC cursor, key scan, key decoding and driver errors."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    @override
    async def read_cursor(self) -> int:
        try:
            raw = await self._redis.get(RETRY_GC_CURSOR)
        except RedisError as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_retry_gc_cursor_read"
            ) from exc
        try:
            return int(_text(raw) if raw is not None else "0")
        except (TypeError, ValueError) as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_retry_gc_cursor_decode"
            ) from exc

    @override
    async def write_cursor(self, cursor: int, *, ttl_seconds: int) -> None:
        try:
            await self._redis.set(RETRY_GC_CURSOR, str(cursor), ex=ttl_seconds)
        except RedisError as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_retry_gc_cursor_write"
            ) from exc

    @override
    async def list_abandoned(self, *, cursor: int, limit: int) -> RetryStatePage:
        try:
            next_cursor, raw_keys = await self._redis.scan(
                cursor=cursor, match=RETRY_PREFIX + "*", count=limit
            )
        except RedisError as exc:
            raise PendingRevocationStateError(str(exc), operation="pending_retry_gc_scan") from exc
        user_ids = tuple(_text(raw_key).removeprefix(RETRY_PREFIX) for raw_key in raw_keys)
        return RetryStatePage(cursor=int(next_cursor), user_ids=user_ids)


__all__ = [
    "RedisPendingRevocationRetryGcStore",
    "RedisPendingRevocationRetryStateStore",
]
