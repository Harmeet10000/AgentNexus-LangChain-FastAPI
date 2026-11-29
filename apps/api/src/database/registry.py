"""Explicit model-module registration for Alembic and metadata verification.

Every module below declares SQLAlchemy models that register tables on
`Base.metadata`. A missing import = a future autogenerate proposing DROP for
that table (the drop-safety contract). Order is load-bearing: payments before
subscriptions (cycle via subscriptions.dependencies). Adding a new model =
one string here.

The registered modules keep `chat_messages`/`document_vectors` on `Base.metadata`
until 0014-repaired tables are confirmed on all envs; remove after drop.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

MODEL_MODULE_NAMES: tuple[str, ...] = (
    "app.features.audit.adapters.outbound.postgres.models",
    "app.features.agent_saul.adapters.outbound.postgres.models",
    "app.features.billing.credits.models",
    "app.features.documents.adapters.outbound.postgres.models",
    "app.features.documents.adapters.outbound.postgres.retrieval_feedback_models",
    "app.features.search.adapters.outbound.postgres.models",
    "app.features.auth.adapters.outbound.postgres.models",
    "app.features.billing.invoices.invoice_batch",
    "app.features.billing.invoices.invoice_void",
    "app.features.billing.invoices.models",
    "app.features.billing.invoices.receipt",
    "app.features.billing.invoices.report",
    "app.features.billing.payments.currency",
    "app.features.billing.payments.models",
    "app.features.billing.plans.models",
    "app.features.billing.subscriptions.models",
    "app.features.billing.subscriptions.trial_extension",
    "app.features.billing.webhooks.email_template",
    "app.features.billing.webhooks.models",
    "app.platform.outbox.model",
    "database.schemas.document_vectors",
)


def register_models() -> tuple[ModuleType, ...]:
    """Import every model module for its registration side effect."""
    return tuple(importlib.import_module(name) for name in MODEL_MODULE_NAMES)
