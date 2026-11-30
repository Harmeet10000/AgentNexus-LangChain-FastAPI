"""Pin the registered metadata set (restructure-domain-boundaries task 6.3).

`database.registry` is the single source of model-module registration. If a
module is dropped from it, its tables vanish from `Base.metadata` and the
next autogenerate proposes DROP — this test fails first, naming the missing
table rather than generating a destructive migration.
"""

from __future__ import annotations

from sqlalchemy import UniqueConstraint

from database.base import Base
from database.registry import MODEL_MODULE_NAMES, register_models

_EXPECTED_TABLES = frozenset(
    {
        "audit_logs",
        "chat_messages",
        "chat_sessions",
        "chunks",
        "credit_consumptions",
        "credit_notes",
        "credit_note_applications",
        "currencies",
        "dead_letter_events",
        "document_vectors",
        "document_deletion_graph_identities",
        "documents",
        "email_templates",
        "fx_rates",
        "invoice_batches",
        "invoice_line_items",
        "invoice_voids",
        "invoices",
        "outbox_events",
        "payment_receipts",
        "provider_operation_records",
        "payments",
        "plans",
        "reports",
        "retrieval_feedback_queue",
        "retrieval_feedback_terminal_reviews",
        "search_chunks",
        "search_documents",
        "subscriptions",
        "app_tenants",
        "app_tenant_memberships",
        "trial_extensions",
        "user_credits",
        "webhook_events",
    }
)


def test_registry_registers_the_expected_table_set() -> None:
    modules = register_models()

    assert len(modules) == len(MODEL_MODULE_NAMES)
    assert frozenset(Base.metadata.tables.keys()) == _EXPECTED_TABLES


def test_registry_metadata_matches_authoritative_server_defaults() -> None:
    """Autogenerate must not propose defaults already owned by migrations."""
    register_models()
    expected = {
        ("app_tenants", "self_review_allowed"): "true",
        ("app_tenant_memberships", "legal_role"): "analyst",
        ("app_tenant_memberships", "legal_roles"): "'[\"analyst\"]'",
        ("app_tenant_memberships", "role_revision"): "0",
        ("app_tenant_memberships", "mirror_sync_pending"): "false",
        ("chunks", "pipeline_version"): "documents-v1",
        ("credit_notes", "status"): "available",
        ("credit_notes", "metadata_"): "'{}'::jsonb",
        ("credit_notes", "created_at"): "now()",
        ("credit_notes", "updated_at"): "now()",
        ("credit_note_applications", "created_at"): "now()",
        ("invoices", "credit_applied"): "0",
        ("provider_operation_records", "created_at"): "now()",
        ("provider_operation_records", "updated_at"): "now()",
        ("search_documents", "status"): "'pending'",
        ("search_documents", "doc_metadata"): "'{}'::jsonb",
        ("search_documents", "ingested_at"): "now()",
        ("search_documents", "updated_at"): "now()",
        ("search_chunks", "chunk_metadata"): "'{}'::jsonb",
        ("search_chunks", "created_at"): "now()",
        ("search_chunks", "updated_at"): "now()",
    }

    for (table_name, column_name), default_sql in expected.items():
        column = Base.metadata.tables[table_name].c[column_name]
        assert column.default is not None, f"{table_name}.{column_name} lost its Python default"
        assert column.server_default is not None
        assert str(column.server_default.arg) == default_sql


def test_chat_source_key_idempotency_is_a_unique_constraint() -> None:
    register_models()
    table = Base.metadata.tables["chat_messages"]
    constraints = {constraint.name: constraint for constraint in table.constraints}
    index_names = {index.name for index in table.indexes}

    assert isinstance(constraints["uq_chat_messages_session_source_key"], UniqueConstraint)
    assert "uq_chat_messages_session_source_key" not in index_names
