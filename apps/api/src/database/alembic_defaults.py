"""Pure server-default comparison helpers for Alembic autogenerate."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, cast

from sqlalchemy import JSON

if TYPE_CHECKING:
    from alembic.runtime.migration import MigrationContext
    from sqlalchemy import Column
    from sqlalchemy.schema import FetchedValue

_JSON_CAST = re.compile(
    r'::\s*(?:(?:"?pg_catalog"?\.)?)"?jsonb?"?\s*$',
    flags=re.IGNORECASE,
)
_UNPARSEABLE = object()


def _strip_outer_parentheses(expression: str) -> str:
    """Remove one balanced pair enclosing the complete SQL expression."""
    if not (expression.startswith("(") and expression.endswith(")")):
        return expression

    depth = 0
    in_literal = False
    index = 0
    while index < len(expression):
        character = expression[index]
        if character == "'":
            if in_literal and index + 1 < len(expression) and expression[index + 1] == "'":
                index += 2
                continue
            in_literal = not in_literal
        elif not in_literal:
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
                if depth == 0 and index != len(expression) - 1:
                    return expression
                if depth < 0:
                    return expression
        index += 1

    return expression[1:-1].strip() if depth == 0 and not in_literal else expression


def _decode_sql_string_literal(expression: str) -> str | None:
    """Decode a standard SQL quoted literal without evaluating SQL."""
    if len(expression) < 2 or expression[0] != "'" or expression[-1] != "'":
        return None

    value = expression[1:-1]
    decoded: list[str] = []
    index = 0
    while index < len(value):
        character = value[index]
        if character != "'":
            decoded.append(character)
            index += 1
            continue
        if index + 1 >= len(value) or value[index + 1] != "'":
            return None
        decoded.append("'")
        index += 2
    return "".join(decoded)


def _canonical_json_default(default_sql: str) -> object:
    expression = default_sql.strip()
    while True:
        previous = expression
        expression = _strip_outer_parentheses(expression)
        expression = _JSON_CAST.sub("", expression).strip()
        expression = _strip_outer_parentheses(expression)
        if expression == previous:
            break

    decoded = _decode_sql_string_literal(expression)
    if decoded is None:
        return _UNPARSEABLE
    try:
        return cast("object", json.loads(decoded))
    except json.JSONDecodeError:
        return _UNPARSEABLE


def compare_json_server_default(  # noqa: PLR0917 — Alembic callback contract
    context: MigrationContext,
    inspected_column: Column[object],
    metadata_column: Column[object],
    inspected_default: str | None,
    metadata_default: FetchedValue | None,
    rendered_metadata_default: str | None,
) -> bool | None:
    """Compare JSON defaults canonically and delegate every other case.

    PostgreSQL has no equality operator for ``json``, so Alembic's normal
    server-side comparison raises before it can report drift. Parsing the two
    quoted defaults locally preserves JSON/JSONB drift detection without a
    database expression comparison.
    """
    del context, inspected_column
    if not isinstance(metadata_column.type, JSON):
        return None
    if inspected_default is None or metadata_default is None or rendered_metadata_default is None:
        return None

    inspected_value = _canonical_json_default(inspected_default)
    metadata_value = _canonical_json_default(rendered_metadata_default)
    if inspected_value is _UNPARSEABLE or metadata_value is _UNPARSEABLE:
        return None
    return inspected_value != metadata_value
