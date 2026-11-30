"""Migration chain integrity: exactly one head must exist at all times.

Two heads happen when two people branch migrations independently; alembic
then refuses to `upgrade head` until a merge revision is hand-written. This
gate catches it in CI instead of at deploy time.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any


def _script_directory() -> Any:
    return import_module("alembic.script").__dict__["ScriptDirectory"]


def _alembic_config() -> Any:
    return import_module("alembic.config").__dict__["Config"]


def test_migration_chain_has_exactly_one_head() -> None:
    script = _script_directory().from_config(_alembic_config()("apps/api/alembic.ini"))
    heads = script.get_heads()
    assert heads == ["0039"], f"unexpected migration heads: {heads}"


def test_schema_convergence_revision_follows_search_tenant_scoping() -> None:
    script = _script_directory().from_config(_alembic_config()("apps/api/alembic.ini"))
    revision = script.get_revision("0035")

    assert revision is not None
    assert revision.down_revision == "0034"


def test_revision_ids_are_sequential() -> None:
    """Every revision ID must be 4-digit zero-padded (the project convention)."""
    script = _script_directory().from_config(_alembic_config()("apps/api/alembic.ini"))
    bad = [
        rev.revision
        for rev in script.walk_revisions()
        if not (len(rev.revision) == 4 and rev.revision.isdigit())
    ]
    assert not bad, f"non-sequential revision IDs: {sorted(bad)}"
