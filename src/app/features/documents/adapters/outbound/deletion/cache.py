"""Redis retrieval-cache deletion adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

from redis.exceptions import RedisError
from returns.result import Failure, Success

from app.features.documents.domain.errors import DocumentStorageError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Final

    from redis.asyncio import Redis

    from app.features.documents.domain.errors import DocumentResult

_DOCUMENTS_CACHE_PATTERN: Final = "documents:*"
_SCAN_BATCH_SIZE: Final = 500


class RedisRetrievalCachePurger:
    """Purges the regenerable documents search/answer cache namespace."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def purge_document_caches(
        self,
        *,
        tenant_id: str,  # noqa: ARG002 — the namespace purge is tenant-safe
        document_id: str,
    ) -> DocumentResult[int]:
        removed = 0
        batch: list[str] = []
        try:
            async for key in self._redis.scan_iter(match=_DOCUMENTS_CACHE_PATTERN):
                batch.append(key if isinstance(key, str) else key.decode("utf-8"))
                if len(batch) >= _SCAN_BATCH_SIZE:
                    removed += await self._delete_batch(batch)
                    batch = []
            removed += await self._delete_batch(batch)
        except RedisError as exc:
            return Failure(
                DocumentStorageError(
                    message="Failed to purge the retrieval cache namespace",
                    details={"document_id": document_id, "error": str(exc)},
                    source="redis_retrieval_cache_purger",
                )
            )
        return Success(removed)

    async def _delete_batch(self, keys: Sequence[str]) -> int:
        if not keys:
            return 0
        await self._redis.delete(*keys)
        return len(keys)


class UnavailableRetrievalCachePurger:
    """Typed refusal when no Redis client was provisioned."""

    async def purge_document_caches(  # noqa: PLR6301
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[int]:
        del tenant_id, document_id
        return Failure(
            DocumentStorageError(
                message="Cache store is unavailable; the retrieval cache namespace cannot be purged",
                details={"capability": "redis"},
                source="unavailable_retrieval_cache_purger",
            )
        )
