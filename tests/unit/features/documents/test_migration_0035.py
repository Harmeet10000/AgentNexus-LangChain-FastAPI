"""Revision 0035 changes only the statute index ordering expression."""

from __future__ import annotations

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
_MIGRATION = (
    _REPO_ROOT / "apps/api/src/alembic/versions/0035_descending_chunk_instrument_year_index.py"
).read_text(encoding="utf-8")


def _function_source(name: str) -> str:
    return _MIGRATION.split(f"def {name}() -> None:", 1)[1].split("\ndef ", 1)[0]


def test_revision_extends_the_current_head() -> None:
    assert 'revision: str = "0035"' in _MIGRATION
    assert 'down_revision: str | tuple[str, ...] | None = "0034"' in _MIGRATION


def test_upgrade_recreates_the_descending_partial_index() -> None:
    upgrade = _function_source("upgrade")

    assert upgrade.count('"ix_chunks_instrument_section"') == 2
    assert '"tenant_id"' in upgrade
    assert '"instrument_name"' in upgrade
    assert '"section_ref"' in upgrade
    assert 'sa.text(text="instrument_year DESC NULLS LAST")' in upgrade
    assert 'postgresql_where=sa.text(text="instrument_name IS NOT NULL")' in upgrade


def test_downgrade_restores_the_prior_ascending_index() -> None:
    downgrade = _function_source("downgrade")

    assert '["tenant_id", "instrument_name", "section_ref", "instrument_year"]' in downgrade
    assert "DESC NULLS LAST" not in downgrade
    assert 'postgresql_where=sa.text(text="instrument_name IS NOT NULL")' in downgrade
