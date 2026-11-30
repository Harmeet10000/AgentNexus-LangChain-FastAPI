"""Import-safe composition descriptor for the search slice."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.platform.module import Module

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any


def build_routes() -> Sequence[Any]:
    """Bind search-owned HTTP routes only in an API process."""
    from .adapters.inbound.http.router import (  # noqa: PLC0415 — only the API process loads these FastAPI routes
        router,
    )

    return (router,)


def build_consumers() -> Sequence[Any]:
    """Bind search-owned Celery consumers only in a worker process."""
    from .adapters.inbound.worker.tasks import (  # noqa: PLC0415 — only the matching worker loads and registers these Celery tasks
        search_ingest,
    )

    return (search_ingest,)


MODULE = Module(name="search", routes=(build_routes,), consumers=(build_consumers,))
