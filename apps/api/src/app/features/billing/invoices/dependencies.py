"""Dependency wiring for the invoices feature."""

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.audit.module import build_audit_recorder
from app.features.billing.payments.repository import PaymentRepository
from app.features.billing.plans.repository import PlanRepository
from app.features.billing.subscriptions.repository import SubscriptionRepository
from app.platform.db.postgres import get_postgres_db
from app.utils.storage import StorageService

from .repository import InvoiceRepository
from .service import InvoiceService


def get_storage(request: Request) -> StorageService | None:
    return getattr(request.app.state, "object_store", None)


async def get_invoice_service(
    session: Annotated[AsyncSession, Depends(get_postgres_db)],
    storage: Annotated[StorageService | None, Depends(get_storage)],
) -> InvoiceService:
    return InvoiceService(
        session,
        invoices=InvoiceRepository(session),
        subscriptions=SubscriptionRepository(session),
        plans=PlanRepository(session),
        payments=PaymentRepository(session),
        audit=build_audit_recorder(session),
        storage=storage,
    )


InvoiceServiceDep = Annotated[InvoiceService, Depends(get_invoice_service)]
