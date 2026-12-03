"""Lightweight public lifecycle entry points.

Keeping the implementation imports inside these wrappers lets provider modules
be imported by worker children and tooling without bootstrapping the full API
dependency graph.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from fastapi import FastAPI


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Delegate to the application lifespan without importing it eagerly."""
    from .lifespan import (  # noqa: PLC0415 — package discovery must not load application startup wiring
        lifespan as lifespan_impl,
    )

    async with lifespan_impl(app):
        yield


def setup_signal_handlers() -> None:
    """Delegate signal setup without loading logging during package import."""
    from .signals import (  # noqa: PLC0415 — load logging only when the process installs signal handlers
        setup_signal_handlers as setup_impl,
    )

    setup_impl()


__all__ = [
    "lifespan",
    "setup_signal_handlers",
]
