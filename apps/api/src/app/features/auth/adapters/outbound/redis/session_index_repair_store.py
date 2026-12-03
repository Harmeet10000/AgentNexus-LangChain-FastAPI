"""Redis outbound adapter for bounded auth session-index repair.

Every Redis-specific detail lives here: key formats, Lua, SCAN/SSCAN, TTL
reads, raw value coercion and Redis exception translation. The application
receives only opaque projections and reports errors as
``SessionIndexStoreError``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, override

from redis.exceptions import RedisError, ResponseError

from app.features.auth.adapters.outbound.mongodb.account_repository import (
    _SESSION_KEY,
    _USER_SESSIONS_KEY,
)
from app.features.auth.application.ports.session_index_repair import (
    IndexMutation,
    IndexRef,
    IndexSnapshot,
    OrphanRestore,
    SessionIndexRepairStore,
    SessionIndexStoreError,
    SessionRecordRef,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from redis.asyncio import Redis

_SESSION_KEY_PREFIX = _SESSION_KEY.split("{}", 1)[0]

_REPAIR_INDEX_SCRIPT = """
local removed = 0
for i = 1, #ARGV - 2, 2 do
    local session_id = ARGV[i]
    local expected = ARGV[i + 1]
    if redis.call('SISMEMBER', KEYS[1], session_id) == 1 then
        local current = redis.call('GET', KEYS[2] .. session_id)
        if not current or current == expected then
            removed = removed + redis.call('SREM', KEYS[1], session_id)
        end
    end
end
local members = redis.call('SCARD', KEYS[1])
if members == 0 then
    redis.call('DEL', KEYS[1])
    return {removed, 0, -2}
end
local desired_ttl = tonumber(ARGV[#ARGV])
if desired_ttl > 0 then
    local current_ttl = redis.call('TTL', KEYS[1])
    if current_ttl >= 0 and current_ttl < desired_ttl then
        redis.call('EXPIRE', KEYS[1], desired_ttl)
        current_ttl = desired_ttl
    end
    return {removed, 1, current_ttl}
end
return {removed, 1, redis.call('TTL', KEYS[1])}
"""

_REPAIR_ORPHAN_SCRIPT = """
local current = redis.call('GET', KEYS[1])
if not current or current ~= ARGV[1] then
    return {0, -1}
end
local key_type = redis.call('TYPE', KEYS[2]).ok
if key_type ~= 'none' and key_type ~= 'set' then
    return {0, -3}
end
local index_existed = key_type ~= 'none'
redis.call('SADD', KEYS[2], ARGV[2])
local desired_ttl = tonumber(ARGV[3])
local current_ttl = redis.call('TTL', KEYS[2])
if (not index_existed and current_ttl < desired_ttl) or (index_existed and current_ttl >= 0 and current_ttl < desired_ttl) then
    redis.call('EXPIRE', KEYS[2], desired_ttl)
    current_ttl = desired_ttl
end
return {1, current_ttl}
"""


@asynccontextmanager
async def _translated(operation: str, *, cursor: int | None = None) -> AsyncGenerator[None, None]:
    """Translate Redis failures into an application-owned exception."""
    try:
        yield
    except RedisError as exc:
        raise SessionIndexStoreError(str(exc), operation=operation, cursor=cursor) from exc


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class RedisSessionIndexRepairStore(SessionIndexRepairStore):
    """Redis implementation of the session-index repair port."""

    def __init__(self, redis: Redis, *, key_prefix: str = "") -> None:
        if any(character in key_prefix for character in "*?[]"):
            message = "key_prefix must not contain Redis glob characters"
            raise ValueError(message)
        self._redis = redis
        self._key_prefix = key_prefix

    @property
    def _index_pattern(self) -> str:
        return f"{self._key_prefix}{_USER_SESSIONS_KEY.format('*')}"

    @property
    def _session_pattern(self) -> str:
        return f"{self._key_prefix}{_SESSION_KEY.format('*')}"

    def _session_key(self, session_id: str) -> str:
        return f"{self._key_prefix}{_SESSION_KEY.format(session_id)}"

    def _user_index_key(self, user_id: str) -> str:
        return f"{self._key_prefix}{_USER_SESSIONS_KEY.format(user_id)}"

    @property
    def _session_key_prefix(self) -> str:
        return f"{self._key_prefix}{_SESSION_KEY_PREFIX}"

    @override
    async def scan_indexes(
        self, *, cursor: int, limit: int, scan_count: int
    ) -> tuple[int, tuple[IndexRef, ...]]:
        async with _translated("index_scan", cursor=cursor):
            current, keys = await self._redis.scan(
                cursor=cursor,
                match=self._index_pattern,
                count=min(scan_count, limit),
            )
        refs = tuple(
            IndexRef(key=_text(key), user_id=_text(key).rsplit(":", 1)[-1]) for key in keys
        )
        return int(current), refs

    @override
    async def read_index(
        self,
        ref: IndexRef,
        *,
        member_limit: int,
        scan_count: int,
    ) -> IndexSnapshot:
        async with _translated("index_read"):
            ttl = int(await self._redis.ttl(ref.key))
            member_count = int(await self._redis.scard(ref.key))
            if member_count > member_limit:
                return IndexSnapshot(
                    ttl=ttl,
                    member_count=member_count,
                    members=(),
                    record_values=(),
                    deferred=True,
                )

            raw_ids: list[str] = []
            member_cursor = 0
            while True:
                member_cursor, page = await self._redis.sscan(
                    ref.key,
                    cursor=member_cursor,
                    count=min(scan_count, member_limit - len(raw_ids) + 1),
                )
                raw_ids.extend(_text(item) for item in page)
                if len(raw_ids) > member_limit:
                    return IndexSnapshot(
                        ttl=ttl,
                        member_count=len(raw_ids),
                        members=(),
                        record_values=(),
                        deferred=True,
                    )
                if member_cursor == 0:
                    break
            raw_ids.sort()

            async with self._redis.pipeline(transaction=False) as pipe:
                for session_id in raw_ids:
                    pipe.get(self._session_key(session_id))
                raw_values = await pipe.execute()

            return IndexSnapshot(
                ttl=ttl,
                member_count=len(raw_ids),
                members=tuple(raw_ids),
                record_values=tuple(None if raw is None else _text(raw) for raw in raw_values),
            )

    @override
    async def remove_stale_members(
        self,
        ref: IndexRef,
        stale_pairs: Sequence[tuple[str, str]],
        *,
        desired_ttl: int,
    ) -> IndexMutation:
        argv: list[str] = []
        for session_id, expected in stale_pairs:
            argv.extend((session_id, expected))
        argv.append(str(desired_ttl))
        async with _translated("index_remove"):
            result = await self._redis.eval(
                _REPAIR_INDEX_SCRIPT,
                2,
                ref.key,
                self._session_key_prefix,
                *argv,
            )
        return IndexMutation(
            removed=int(result[0]),
            exists=int(result[1]) == 1,
            ttl=int(result[2]),
        )

    @override
    async def scan_sessions(
        self, *, cursor: int, limit: int, scan_count: int
    ) -> tuple[int, tuple[SessionRecordRef, ...]]:
        current = cursor
        checked = 0
        records: list[SessionRecordRef] = []
        while checked < limit:
            try:
                current, keys = await self._redis.scan(
                    cursor=current,
                    match=self._session_pattern,
                    count=min(scan_count, limit - checked),
                )
            except RedisError as exc:
                raise SessionIndexStoreError(
                    str(exc), operation="orphan_scan", cursor=int(current)
                ) from exc

            if not keys:
                if current == 0:
                    break
                continue

            try:
                async with self._redis.pipeline(transaction=False) as pipe:
                    for key in keys:
                        pipe.get(key)
                    raw_values = await pipe.execute(raise_on_error=False)
            except RedisError as exc:
                raise SessionIndexStoreError(
                    str(exc), operation="orphan_page", cursor=int(current)
                ) from exc

            for key, raw in zip(keys, raw_values, strict=True):
                checked += 1
                if raw is None:
                    records.append(SessionRecordRef(key=_text(key), raw_value=None))
                elif isinstance(raw, ResponseError):
                    records.append(SessionRecordRef(key=_text(key), raw_value=None, error=str(raw)))
                else:
                    records.append(SessionRecordRef(key=_text(key), raw_value=_text(raw)))
            if current == 0 or checked >= limit:
                break
        return int(current), tuple(records)

    @override
    async def is_member(self, user_id: str, session_id: str) -> bool:
        async with _translated("orphan_check"):
            indexed = await self._redis.sismember(self._user_index_key(user_id), session_id)
        return bool(indexed)

    @override
    async def restore_orphan(
        self, session_id: str, *, user_id: str, raw_value: str, ttl: int
    ) -> OrphanRestore:
        async with _translated("orphan_repair"):
            result = await self._redis.eval(
                _REPAIR_ORPHAN_SCRIPT,
                2,
                self._session_key(session_id),
                self._user_index_key(user_id),
                raw_value,
                session_id,
                str(ttl),
            )
        return OrphanRestore(restored=int(result[0]) == 1, ttl=int(result[1]))


__all__ = ["RedisSessionIndexRepairStore"]
