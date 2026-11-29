"""Import-safe composition descriptor for the search slice."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.platform.module import Module

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any


def build_routes() -> Sequence[Any]:
    """Bind search-owned HTTP routes only in an API process."""
    from .adapters.inbound.http.router import router  # noqa: PLC0415

    return (router,)


def build_consumers() -> Sequence[Any]:
    """Bind search-owned Celery consumers only in a worker process."""
    from .adapters.inbound.worker.tasks import search_ingest  # noqa: PLC0415

    return (search_ingest,)


MODULE = Module(name="search", routes=(build_routes,), consumers=(build_consumers,))
