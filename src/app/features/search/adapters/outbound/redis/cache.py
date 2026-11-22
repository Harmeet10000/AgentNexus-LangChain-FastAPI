"""Redis implementation of the search cache boundary."""

from __future__ import annotations

import traceback
from typing import TYPE_CHECKING

import orjson
from pydantic import ValidationError

from app.platform.config import get_settings
from app.features.search.application.dto import SearchResponse
from app.features.search.application.ports.cache import SearchTaskOwner
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from redis.asyncio import Redis

_TASK_OWNER_KEY = "search:task_owner:{task_id}"
_TASK_CELERY_ID_KEY = "search:task_celery_id:{task_id}"
_CACHE_GENERATION_KEY = "search:cache_version:{tenant_id}"


class RedisSearchCache:
    """Keep Redis commands and wire formats out of search use cases."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def get_task_owner(self, task_id: str) -> SearchTaskOwner | None:
        try:
            raw = await self._redis.get(_TASK_OWNER_KEY.format(task_id=task_id))
        except Exception as exc:  # noqa: BLE001 — cache is an optional accelerator
            exc.add_note(f"operation=search_task_owner_get, task_id={task_id}")
            exc.add_note(traceback.format_exc())
            logger.bind(task_id=task_id).warning("search_task_owner_read_failed")
            return None
        if raw is None:
            return None
        raw_text = raw.decode("utf-8") if isinstance(raw, bytes | bytearray) else str(raw)
        try:
            parsed = orjson.loads(raw_text)
            return SearchTaskOwner.model_validate(parsed)
        except (orjson.JSONDecodeError, ValidationError) as exc:
            exc.add_note(f"operation=search_task_owner_decode, task_id={task_id}")
            logger.bind(task_id=task_id).warning("search_task_owner_decode_failed")
            return None

    async def set_task_owner(
        self, task_id: str, *, tenant_id: str, document_id: str
    ) -> bool:
        record = orjson.dumps({"tenant_id": tenant_id, "document_id": document_id})
        try:
            await self._redis.set(
                _TASK_OWNER_KEY.format(task_id=task_id),
                record,
                ex=get_settings().SEARCH_TASK_OWNER_TTL_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001 — surfaced as a typed failure by the use case
            exc.add_note(f"operation=search_task_owner_set, task_id={task_id}")
            exc.add_note(traceback.format_exc())
            logger.bind(task_id=task_id).exception("search_task_owner_write_failed")
            return False
        return True

    async def get_celery_task_id(self, task_id: str) -> str | None:
        try:
            raw = await self._redis.get(_TASK_CELERY_ID_KEY.format(task_id=task_id))
        except Exception as exc:  # noqa: BLE001 — cache is an optional accelerator
            exc.add_note(f"operation=search_task_celery_id_get, task_id={task_id}")
            exc.add_note(traceback.format_exc())
            logger.bind(task_id=task_id).warning("search_task_celery_id_read_failed")
            return None
        if raw is None:
            return None
        return raw.decode("utf-8") if isinstance(raw, bytes | bytearray) else str(raw)

    async def record_celery_task_id(
        self, *, event_id: str | None, task_id: str | None
    ) -> None:
        if not event_id or not task_id:
            return
        try:
            await self._redis.set(
                _TASK_CELERY_ID_KEY.format(task_id=event_id),
                str(task_id),
                ex=get_settings().SEARCH_TASK_OWNER_TTL_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001 — the mapping is an accelerator, not truth
            exc.add_note(f"operation=search_task_celery_id_record, event_id={event_id}")
            exc.add_note(traceback.format_exc())
            logger.bind(event_id=event_id, task_id=task_id).warning(
                "search_task_celery_id_record_failed"
            )

    async def get_tenant_cache_generation(self, tenant_id: str) -> str:
        try:
            raw = await self._redis.get(_CACHE_GENERATION_KEY.format(tenant_id=tenant_id))
        except Exception as exc:  # noqa: BLE001 — cache is an optional accelerator
            exc.add_note(f"operation=search_cache_version_get, tenant_id={tenant_id}")
            exc.add_note(traceback.format_exc())
            logger.bind(tenant_id=tenant_id).warning("search_cache_version_read_failed")
            return "0"
        if raw is None:
            return "0"
        return raw.decode("utf-8") if isinstance(raw, bytes | bytearray) else str(raw)

    async def bump_tenant_cache_generation(self, tenant_id: str) -> None:
        key = _CACHE_GENERATION_KEY.format(tenant_id=tenant_id)
        try:
            await self._redis.incr(key)
            await self._redis.expire(key, get_settings().SEARCH_TASK_OWNER_TTL_SECONDS)
        except Exception as exc:  # noqa: BLE001 — invalidation is an accelerator
            exc.add_note(f"operation=search_cache_version_bump, tenant_id={tenant_id}")
            exc.add_note(traceback.format_exc())
            logger.bind(tenant_id=tenant_id).warning("search_cache_version_bump_failed")

    async def get_search_response(self, cache_key: str) -> SearchResponse | None:
        try:
            cached = await self._redis.get(cache_key)
        except Exception as exc:  # noqa: BLE001 — cache is an optional accelerator
            exc.add_note(f"operation=search_cache_get, key={cache_key}")
            exc.add_note(traceback.format_exc())
            logger.bind(key=cache_key).warning("search_cache_read_failed")
            return None
        if cached is None:
            return None
        raw = cached.decode("utf-8") if isinstance(cached, bytes | bytearray) else str(cached)
        try:
            response = SearchResponse.model_validate_json(raw)
        except ValidationError as exc:
            exc.add_note(f"operation=search_cache_decode, key={cache_key}")
            logger.bind(key=cache_key).warning("search_cache_decode_failed")
            return None
        return response.model_copy(update={"cache_hit": True})

    async def set_search_response(self, cache_key: str, response: SearchResponse) -> None:
        try:
            await self._redis.setex(
                cache_key,
                get_settings().SEARCH_CACHE_TTL_SECONDS,
                response.model_dump_json(),
            )
        except Exception as exc:  # noqa: BLE001 — cache is an optional accelerator
            exc.add_note(f"operation=search_cache_set, key={cache_key}")
            exc.add_note(traceback.format_exc())
            logger.bind(key=cache_key).warning("search_cache_write_failed")
