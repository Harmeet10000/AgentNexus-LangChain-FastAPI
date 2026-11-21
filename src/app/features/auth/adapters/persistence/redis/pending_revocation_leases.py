"""Redis outbound adapter for pending-revocation lease fencing."""

from __future__ import annotations

import secrets
from typing import TYPE_CHECKING, override

from redis.exceptions import RedisError

from app.features.auth.adapters.persistence.redis.pending_revocation_keys import LEASE_PREFIX
from app.features.auth.application.ports.pending_revocation import (
    PendingRevocationLease,
    PendingRevocationLeaseStore,
    PendingRevocationStateError,
)

if TYPE_CHECKING:
    from redis.asyncio import Redis


_RELEASE_LEASE_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class RedisPendingRevocationLeaseStore(PendingRevocationLeaseStore):
    """Owns lease keys, tokens, TTL CAS, Lua release and driver errors."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    def _key(self, user_id: str) -> str:
        return LEASE_PREFIX + user_id

    @override
    async def acquire(self, user_id: str, *, ttl_seconds: int) -> PendingRevocationLease | None:
        token = secrets.token_urlsafe(18)
        try:
            claimed = await self._redis.set(
                self._key(user_id), token, nx=True, ex=ttl_seconds
            )
        except RedisError as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_lease_acquire", user_id=user_id
            ) from exc
        if not claimed:
            return None
        return PendingRevocationLease(user_id=user_id, owner_token=token)

    @override
    async def is_owner(self, lease: PendingRevocationLease) -> bool:
        try:
            current = await self._redis.get(self._key(lease.user_id))
        except RedisError as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_lease_owner_check", user_id=lease.user_id
            ) from exc
        return current is not None and _text(current) == lease.owner_token

    @override
    async def release(self, lease: PendingRevocationLease) -> bool:
        try:
            released = await self._redis.eval(
                _RELEASE_LEASE_SCRIPT, 1, self._key(lease.user_id), lease.owner_token
            )
        except RedisError as exc:
            raise PendingRevocationStateError(
                str(exc), operation="pending_lease_release", user_id=lease.user_id
            ) from exc
        return bool(released)


__all__ = ["RedisPendingRevocationLeaseStore"]
