"""Application-owned cache behaviors for search."""

from typing import Protocol

from pydantic import BaseModel, ConfigDict

from app.features.search.application.dto import SearchResponse


class SearchTaskOwner(BaseModel):
    """Server-written ownership projection for a staged search task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str
    document_id: str


class SearchCache(Protocol):
    """Cache operations used by search application and worker composition."""

    async def get_task_owner(self, task_id: str) -> SearchTaskOwner | None: ...

    async def set_task_owner(
        self, task_id: str, *, tenant_id: str, document_id: str
    ) -> bool: ...

    async def get_celery_task_id(self, task_id: str) -> str | None: ...

    async def record_celery_task_id(
        self, *, event_id: str | None, task_id: str | None
    ) -> None: ...

    async def get_tenant_cache_generation(self, tenant_id: str) -> str: ...

    async def bump_tenant_cache_generation(self, tenant_id: str) -> None: ...

    async def get_search_response(self, cache_key: str) -> SearchResponse | None: ...

    async def set_search_response(self, cache_key: str, response: SearchResponse) -> None: ...
