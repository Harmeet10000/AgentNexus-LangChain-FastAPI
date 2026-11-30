"""
Idempotency primitives for agent tool execution.

`ToolResult` is the normalized envelope returned by tools. `IdempotencyGuard`
provides a two-layer cache backed by Redis for the hot path and Postgres for
durable audit/history.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from operator import itemgetter
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text

from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from redis.asyncio import Redis
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from redis.exceptions import RedisError

_REDIS_TTL_SECONDS = 86_400
_POSTGRES_TTL_DAYS = 30
_REDIS_KEY_PREFIX = "idempotency:v2:"
_SCOPED_KEY_SCHEMA_VERSION = 2


class IdempotencyPersistenceError(RuntimeError):
    """Durable idempotency state could not be read or written."""


class ToolResult(BaseModel):
    """Normalized tool output envelope."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    success: bool
    unavailable: bool = False
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def ok(cls, data: dict[str, Any], **meta: Any) -> ToolResult:
        return cls(success=True, data=data, metadata=meta)

    @classmethod
    def fail(cls, error: str, **meta: Any) -> ToolResult:
        return cls(success=False, data={}, error=error, metadata=meta)

    @classmethod
    def unavailable_result(cls, reason: str, **meta: Any) -> ToolResult:
        """A dependency was not configured / not reachable — distinct from a failure.

        The agent can act on this (skip, degrade, ask the user) where a bare
        failure reads as "the tool is broken".
        """
        return cls(success=False, unavailable=True, data={}, error=reason, metadata=meta)


class IdempotencyGuard:
    """Postgres-backed idempotency guard with an optional Redis hot path."""

    def __init__(
        self,
        redis: Redis | None,
        db_engine: AsyncEngine,
        *,
        require_durable: bool = False,
        db_session: AsyncSession | None = None,
        db_lock: asyncio.Lock | None = None,
    ) -> None:
        self._redis = redis
        self._db_engine = db_engine
        self._require_durable = require_durable
        self._db_session = db_session
        self._db_lock = db_lock
        self._log = logger.bind(component="idempotency_guard")

    def for_session(self, session: AsyncSession) -> IdempotencyGuard:
        """Return a job-scoped guard sharing an existing database transaction."""
        return IdempotencyGuard(
            redis=self._redis,
            db_engine=self._db_engine,
            require_durable=self._require_durable,
            db_session=session,
            db_lock=asyncio.Lock(),
        )

    @staticmethod
    def _canon(value: Any) -> Any:
        """Canonicalise free-text so trivial wording differences share a key."""
        if isinstance(value, str):
            return " ".join(value.lower().split())
        if isinstance(value, dict):
            return {k: IdempotencyGuard._canon(v) for k, v in sorted(value.items())}
        if isinstance(value, list):
            return [IdempotencyGuard._canon(v) for v in value]
        return value

    @staticmethod
    def make_key(
        *,
        step_id: str,
        structural: dict[str, Any],
        user_id: str,
        content: dict[str, Any] | None = None,
        tool_name: str = "",
        tenant_id: str | None = None,
        allowed_doc_ids: tuple[str, ...] | list[str] = (),
        evidence_policy: str | None = None,
        document_versions: tuple[tuple[str, int, str | None], ...]
        | list[tuple[str, int, str | None]] = (),
        thread_id: str | None = None,
        run_id: str | None = None,
        checkpoint_id: str | None = None,
    ) -> str:
        """Build a deterministic SHA-256 key for a tool invocation.

        ``structural`` carries the identity parameters that must match exactly;
        ``content`` carries free-text input, canonicalised before hashing so
        wording-only drift neither splits the cache nor collides across
        meaning. Write paths pass ``content=None`` — replaying an identical
        write must hit.
        """
        # The first deployment of this contract persisted keys made from only
        # step/structural/content/user.  Keep producing that exact digest for
        # unscoped callers so a checkpoint already in flight can resume after
        # deploy.  Once a scope is supplied, use an explicit versioned payload;
        # a scoped invocation must never fall back to the unscoped key because
        # that would permit a cross-tenant/document replay.
        scoped = any(
            (
                tool_name,
                tenant_id is not None,
                bool(allowed_doc_ids),
                evidence_policy is not None,
                bool(document_versions),
                thread_id is not None,
                run_id is not None,
                checkpoint_id is not None,
            )
        )
        payload: dict[str, Any] = {
            "step_id": step_id,
            "structural": IdempotencyGuard._canon(structural),
            "content": IdempotencyGuard._canon(content),
            "user_id": user_id,
        }
        if scoped:
            payload = {
                "schema_version": _SCOPED_KEY_SCHEMA_VERSION,
                **payload,
                "tool_name": tool_name,
                "tenant_id": tenant_id or user_id,
                "allowed_doc_ids": sorted(str(item) for item in allowed_doc_ids),
                "evidence_policy": evidence_policy,
                "document_versions": sorted(
                    [
                        (str(doc_id), int(version), pipeline)
                        for doc_id, version, pipeline in document_versions
                    ],
                    key=itemgetter(0),
                ),
                # Session correlation is part of the key whenever supplied;
                # omitting it would allow a cached specialist result from one
                # run/checkpoint to bleed into another.
                "thread_id": thread_id,
                "run_id": run_id,
                "checkpoint_id": checkpoint_id,
            }
        payload_json = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(payload_json.encode()).hexdigest()

    async def get(self, key: str) -> ToolResult | None:
        """Return a cached tool result when a prior execution exists."""
        if self._redis is not None:
            try:
                redis_value = await self._redis.get(_redis_key(key))
                if redis_value:
                    self._log.debug("idempotency_hit_redis", key_prefix=key[:16])
                    return ToolResult.model_validate_json(redis_value)
            except RedisError as exc:
                exc.add_note(f"key={key[:16]}, operation=cache_read")
                self._log.bind(error=str(exc), key_prefix=key[:16]).warning(
                    "Idempotency Redis read failed; continuing with Postgres."
                )

        if self._db_lock is None:
            postgres_result = await self._get_from_postgres(key)
        else:
            async with self._db_lock:
                postgres_result = await self._get_from_postgres(key)
        if postgres_result is None:
            return None

        await self._warm_redis_cache(key=key, result=postgres_result)
        self._log.debug("idempotency_hit_postgres", key_prefix=key[:16])
        return postgres_result

    async def set(
        self,
        key: str,
        result: ToolResult,
        *,
        tool_name: str,
        user_id: str,
        thread_id: str,
        step_id: str,
    ) -> None:
        """Persist an execution result to Redis and Postgres."""
        result_json = result.model_dump_json()
        expires_at = datetime.now(tz=UTC) + timedelta(days=_POSTGRES_TTL_DAYS)

        # Durable state is authoritative. Never publish a cache hit that is not
        # backed by the PostgreSQL record required to survive Redis expiry.
        if self._db_lock is None:
            await self._set_in_postgres(
                key=key,
                result_json=result_json,
                tool_name=tool_name,
                user_id=user_id,
                thread_id=thread_id,
                step_id=step_id,
                expires_at=expires_at,
            )
        else:
            async with self._db_lock:
                await self._set_in_postgres(
                    key=key,
                    result_json=result_json,
                    tool_name=tool_name,
                    user_id=user_id,
                    thread_id=thread_id,
                    step_id=step_id,
                    expires_at=expires_at,
                )

        if self._redis is not None:
            try:
                await self._redis.set(
                    _redis_key(key),
                    result_json,
                    ex=_REDIS_TTL_SECONDS,
                )
                await self._redis.sadd(_redis_owner_index_key(user_id), key)
                await self._redis.expire(_redis_owner_index_key(user_id), _REDIS_TTL_SECONDS)
            except RedisError as exc:
                exc.add_note(f"key={key[:16]}, tool={tool_name}")
                self._log.bind(error=str(exc), tool_name=tool_name).warning(
                    "Idempotency Redis write failed; durable PostgreSQL state is available."
                )
        self._log.bind(tool_name=tool_name, key_prefix=key[:16]).debug("Idempotency state written.")

    async def _warm_redis_cache(self, key: str, result: ToolResult) -> None:
        if self._redis is None:
            return
        try:
            await self._redis.set(
                _redis_key(key),
                result.model_dump_json(),
                ex=_REDIS_TTL_SECONDS,
            )
        except RedisError as exc:
            exc.add_note(f"key={key[:16]}, operation=cache_warm")
            self._log.bind(error=str(exc), key_prefix=key[:16]).warning(
                "Idempotency Redis cache warm failed."
            )

    async def _get_from_postgres(self, key: str) -> ToolResult | None:
        # NOTE: tool_executions has no mapped model or migration in this repo,
        # so this stays as text(): declaring a Table here would invent schema
        # ownership and drift from whatever creates the table.
        query = text(
            """
            SELECT result
            FROM tool_executions
            WHERE idempotency_key = :key
              AND (expires_at IS NULL OR expires_at > NOW())
            LIMIT 1
            """
        )
        try:
            if self._db_session is not None:
                row = (await self._db_session.execute(query, {"key": key})).fetchone()
                await self._db_session.commit()
            else:
                async with self._db_engine.connect() as connection:
                    row = (await connection.execute(query, {"key": key})).fetchone()
        except Exception as exc:
            if self._db_session is not None:
                try:
                    await self._db_session.rollback()
                except Exception as rollback_error:  # noqa: BLE001 — preserve persistence error
                    exc.add_note(f"Idempotency read rollback also failed: {rollback_error!r}")
            exc.add_note(f"key={key[:16]}, operation=postgres_read")
            self._log.bind(error=str(exc), key_prefix=key[:16]).warning(
                "Idempotency Postgres read failed."
            )
            if self._require_durable:
                message = "Durable idempotency read failed"
                raise IdempotencyPersistenceError(message) from exc
            return None

        if row is None:
            return None
        return ToolResult.model_validate(row[0])

    async def _set_in_postgres(
        self,
        key: str,
        result_json: str,
        *,
        tool_name: str,
        user_id: str,
        thread_id: str,
        step_id: str,
        expires_at: datetime,
    ) -> None:
        # Same as _get_from_postgres: no model owns tool_executions, so the
        # ON CONFLICT upsert stays explicit rather than gaining a stray Table.
        query = text(
            """
            INSERT INTO tool_executions
                (idempotency_key, tool_name, user_id, thread_id, step_id, result, expires_at)
            VALUES
                (:key, :tool_name, :user_id, :thread_id, :step_id, CAST(:result AS JSONB), :expires_at)
            ON CONFLICT (idempotency_key) DO NOTHING
            """
        )
        try:
            parameters = {
                "key": key,
                "tool_name": tool_name,
                "user_id": user_id,
                "thread_id": thread_id,
                "step_id": step_id,
                "result": result_json,
                "expires_at": expires_at,
            }
            if self._db_session is not None:
                await self._db_session.execute(query, parameters)
                await self._db_session.commit()
            else:
                async with self._db_engine.begin() as connection:
                    await connection.execute(
                        query,
                        parameters,
                    )
        except Exception as exc:
            if self._db_session is not None:
                try:
                    await self._db_session.rollback()
                except Exception as rollback_error:  # noqa: BLE001 — preserve persistence error
                    exc.add_note(f"Idempotency write rollback also failed: {rollback_error!r}")
            exc.add_note(f"key={key[:16]}, tool={tool_name}, operation=postgres_write")
            self._log.bind(
                error=str(exc),
                key_prefix=key[:16],
                tool_name=tool_name,
            ).error("Idempotency Postgres write failed.")
            if self._require_durable:
                message = "Durable idempotency write failed"
                raise IdempotencyPersistenceError(message) from exc


def _redis_key(key: str) -> str:
    return f"{_REDIS_KEY_PREFIX}{key}"


def redis_key_for_idempotency(key: str) -> str:
    """Return the Redis key used for an idempotency digest."""
    return _redis_key(key)


def redis_owner_index_key(user_id: str) -> str:
    """Return the per-identity index of Redis idempotency digests."""
    return _redis_owner_index_key(user_id)


def _redis_owner_index_key(user_id: str) -> str:
    return f"{_REDIS_KEY_PREFIX}owner:{user_id}"
