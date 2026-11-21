"""Durable and Redis idempotency-record deletion adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from redis.exceptions import RedisError
from returns.result import Failure, Success
from sqlalchemy import text

from app.features.documents.domain.errors import DocumentStorageError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Final

    from redis.asyncio import Redis
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

    from app.features.documents.domain.errors import DocumentResult

_IDEMPOTENCY_REDIS_PATTERN: Final = "idempotency:v2:*"


class RedisIdempotencyRecordPurger:
    """Purges durable and Redis idempotency records reachable from a document."""

    _DELETE_SQL = """
    DELETE FROM tool_executions
    WHERE user_id = ANY(CAST(:user_ids AS text[]))
       OR user_id = :tenant_id
    """

    def __init__(
        self,
        *,
        db_engine: AsyncEngine | None = None,
        db_session: AsyncSession | None = None,
        redis: Redis | None = None,
    ) -> None:
        self._db_engine = db_engine
        self._db_session = db_session
        self._redis = redis

    async def purge_idempotency_records(
        self,
        *,
        tenant_id: str,
        document_id: str,
        document_user_ids: Sequence[str],
    ) -> DocumentResult[int]:
        removed = 0
        sql_parameters: dict[str, object] = {
            "user_ids": list(document_user_ids),
            "tenant_id": tenant_id,
        }
        if document_user_ids and self._db_engine is not None:
            async with self._db_engine.begin() as connection:
                result = await connection.execute(text(self._DELETE_SQL), sql_parameters)
                removed += int(getattr(result, "rowcount", 0) or 0)
        if document_user_ids and self._db_session is not None:
            result = await self._db_session.execute(text(self._DELETE_SQL), sql_parameters)
            removed += int(getattr(result, "rowcount", 0) or 0)
        if self._redis is not None:
            try:
                keys = [
                    key if isinstance(key, str) else key.decode("utf-8")
                    async for key in self._redis.scan_iter(match=_IDEMPOTENCY_REDIS_PATTERN)
                ]
            except RedisError as exc:
                return Failure(
                    DocumentStorageError(
                        message="Failed to purge the Redis idempotency namespace",
                        details={"document_id": document_id, "error": str(exc)},
                        source="redis_idempotency_record_purger",
                    )
                )
            if keys:
                await self._redis.delete(*keys)
                removed += len(keys)
        return Success(removed)
