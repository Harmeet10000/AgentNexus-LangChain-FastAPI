"""JSON server defaults are compared locally without suppressing real drift."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from sqlalchemy import JSON, Column, String, text
from sqlalchemy.dialects.postgresql import JSONB

from database.alembic_defaults import compare_json_server_default

if TYPE_CHECKING:
    from alembic.runtime.migration import MigrationContext
    from sqlalchemy.schema import FetchedValue

_ENV_SOURCE = (Path(__file__).resolve().parents[2] / "apps/api/src/alembic/env.py").read_text(
    encoding="utf-8"
)


def _compare(
    column_type: object,
    inspected_default: str | None,
    rendered_metadata_default: str | None,
    *,
    metadata_default: FetchedValue | None = None,
) -> bool | None:
    inspected_column = Column("payload", column_type)
    metadata_column = Column(
        "payload",
        column_type,
        server_default=(
            text(rendered_metadata_default) if rendered_metadata_default is not None else None
        ),
    )
    resolved_metadata_default = (
        metadata_column.server_default if metadata_default is None else metadata_default
    )
    return compare_json_server_default(
        cast("MigrationContext", object()),
        inspected_column,
        metadata_column,
        inspected_default,
        resolved_metadata_default,
        rendered_metadata_default,
    )


def test_equal_json_defaults_with_cast_and_parentheses_do_not_drift() -> None:
    assert _compare(JSON(), "((('[\"analyst\"]')::json))", "'[\"analyst\"]'") is False


def test_changed_json_default_is_reported_as_drift() -> None:
    assert _compare(JSON(), "'[\"analyst\"]'::json", "'[\"corpus_admin\"]'") is True


def test_jsonb_object_key_order_is_canonicalized() -> None:
    inspected = '\'{"b":2,"a":1}\'::pg_catalog.jsonb'
    rendered = '\'{"a":1,"b":2}\''

    assert _compare(JSONB(), inspected, rendered) is False


@pytest.mark.parametrize(
    ("inspected_default", "rendered_metadata_default"),
    [(None, "'{}'"), ("'{}'::json", None)],
)
def test_absent_defaults_delegate_to_alembic(
    inspected_default: str | None,
    rendered_metadata_default: str | None,
) -> None:
    assert _compare(JSON(), inspected_default, rendered_metadata_default) is None


def test_non_json_columns_delegate_to_alembic() -> None:
    assert _compare(String(), "'pending'::character varying", "'pending'") is None


def test_callback_is_wired_into_both_alembic_contexts() -> None:
    assert _ENV_SOURCE.count("compare_server_default=compare_json_server_default") == 2
