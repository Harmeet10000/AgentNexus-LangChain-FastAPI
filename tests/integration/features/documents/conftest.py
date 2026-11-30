from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.platform.db.postgres import get_database_url

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Any

_DISPOSABLE_SCHEMA = re.compile(r"rf_test_[a-z0-9_]{8,60}\Z")
_NON_PRODUCTION_DATABASE_PARTS = {
    "test",
    "testing",
    "stage",
    "staging",
    "dev",
    "sandbox",
    "acceptance",
}


@pytest.fixture
async def retrieval_feedback_sessions() -> AsyncIterator[async_sessionmaker[Any]]:
    """Connect only to an explicitly named disposable schema and test database."""
    schema = os.environ.get("RETRIEVAL_FEEDBACK_TEST_SCHEMA", "")
    if not schema:
        pytest.skip("set RETRIEVAL_FEEDBACK_TEST_SCHEMA to a disposable rf_test_* schema")
    if not _DISPOSABLE_SCHEMA.fullmatch(schema):
        pytest.fail("refusing a schema that is not uniquely named with the rf_test_ prefix")

    database_url = get_database_url(flavour="async")
    parsed = urlsplit(database_url)
    database_name = parsed.path.strip("/").lower().replace("-", "_")
    name_parts = set(database_name.split("_"))
    environment = os.environ.get("ENVIRONMENT", "").lower()
    if environment in {"prod", "production"} or not (name_parts & _NON_PRODUCTION_DATABASE_PARTS):
        pytest.fail("refusing a database not explicitly identified as non-production")

    engine = create_async_engine(
        database_url,
        pool_pre_ping=True,
        poolclass=NullPool,
        connect_args={"server_settings": {"search_path": f"{schema},public"}},
    )
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()
