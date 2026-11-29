"""Durable and Redis idempotency-record deletion adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from redis.exceptions import RedisError
from returns.result import Failure, Success
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.features.documents.domain.errors import DocumentStorageError
from app.platform.resilience.idempotency import (
    redis_key_for_idempotency,
    redis_owner_index_key,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from redis.asyncio import Redis
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

    from app.features.documents.domain.errors import DocumentResult


class RedisIdempotencyRecordPurger:
    """Purges durable and Redis idempotency records reachable from a document."""

    _DELETE_SQL = """
    DELETE FROM tool_executions
    WHERE user_id = ANY(CAST(:user_ids AS text[]))
       OR user_id = :tenant_id
    """
    _SELECT_KEYS_SQL = """
    SELECT idempotency_key
    FROM tool_executions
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
        identities = (*document_user_ids, tenant_id)
        durable_keys: set[str] = set()
        if document_user_ids and self._db_engine is not None:
            try:
                async with self._db_engine.begin() as connection:
                    key_result = await connection.execute(
                        text(self._SELECT_KEYS_SQL), sql_parameters
                    )
                    rows = getattr(key_result, "all", list)()
                    durable_keys = {
                        str(
                            row[0]
                            if not hasattr(row, "_mapping")
                            else row._mapping["idempotency_key"]
                        )
                        for row in rows
                    }
                    await self._delete_redis_keys(
                        identities=identities,
                        durable_keys=durable_keys,
                    )
                    result = await connection.execute(text(self._DELETE_SQL), sql_parameters)
                    removed += int(getattr(result, "rowcount", 0) or 0)
            except SQLAlchemyError as exc:
                exc.add_note(f"document_id={document_id}, backend=sqlalchemy_engine")
                return Failure(
                    DocumentStorageError(
                        message="Failed to purge durable idempotency records",
                        details={"document_id": document_id, "error": str(exc)},
                        source="redis_idempotency_record_purger",
                    )
                )
            except RedisError as exc:
                return self._redis_failure(exc, document_id)
        if document_user_ids and self._db_session is not None:
            try:
                key_result = await self._db_session.execute(
                    text(self._SELECT_KEYS_SQL), sql_parameters
                )
                rows = getattr(key_result, "all", list)()
                durable_keys = {
                    str(row[0] if not hasattr(row, "_mapping") else row._mapping["idempotency_key"])
                    for row in rows
                }
                await self._delete_redis_keys(
                    identities=identities,
                    durable_keys=durable_keys,
                )
                result = await self._db_session.execute(text(self._DELETE_SQL), sql_parameters)
                removed += int(getattr(result, "rowcount", 0) or 0)
            except SQLAlchemyError as exc:
                exc.add_note(f"document_id={document_id}, backend=sqlalchemy_session")
                return Failure(
                    DocumentStorageError(
                        message="Failed to purge durable idempotency records",
                        details={"document_id": document_id, "error": str(exc)},
                        source="redis_idempotency_record_purger",
                    )
                )
            except RedisError as exc:
                return self._redis_failure(exc, document_id)
        if self._redis is not None and (
            not document_user_ids or (self._db_engine is None and self._db_session is None)
        ):
            try:
                keys = await self._owned_redis_keys(identities)
                await self._delete_redis_keys(identities=identities, durable_keys=keys)
            except RedisError as exc:
                exc.add_note(f"document_id={document_id}, backend=redis")
                return Failure(
                    DocumentStorageError(
                        message="Failed to purge the Redis idempotency namespace",
                        details={"document_id": document_id, "error": str(exc)},
                        source="redis_idempotency_record_purger",
                    )
                )
            removed += len(keys)
        return Success(removed)

    async def _owned_redis_keys(self, identities: Sequence[str]) -> set[str]:
        if self._redis is None:
            return set()
        keys: set[str] = set()
        for identity in identities:
            members = await self._redis.smembers(redis_owner_index_key(identity))
            keys.update(
                member if isinstance(member, str) else member.decode("utf-8") for member in members
            )
        return keys

    @staticmethod
    def _redis_failure(exc: RedisError, document_id: str) -> Failure[DocumentStorageError]:
        exc.add_note(f"document_id={document_id}, backend=redis")
        return Failure(
            DocumentStorageError(
                message="Failed to purge the Redis idempotency namespace",
                details={"document_id": document_id, "error": str(exc)},
                source="redis_idempotency_record_purger",
            )
        )

    async def _delete_redis_keys(
        self,
        *,
        identities: Sequence[str],
        durable_keys: set[str],
    ) -> None:
        if self._redis is None:
            return
        owned_keys = await self._owned_redis_keys(identities)
        idempotency_keys = {
            key if key.startswith("idempotency:v2:") else redis_key_for_idempotency(key)
            for key in (*owned_keys, *durable_keys)
        }
        if idempotency_keys:
            await self._redis.delete(*idempotency_keys)
        for identity in identities:
            index_key = redis_owner_index_key(identity)
            if owned_keys:
                await self._redis.srem(index_key, *owned_keys)
