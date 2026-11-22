"""Invoice persistence operations with sequential numbering."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from returns.result import Failure, Success
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.platform.db.postgres.diagnostics import add_database_error_note
from app.platform.observability.logging import trace_layer

from .exceptions import InvoiceConflictError, InvoiceInfrastructureError, InvoiceNotFoundError
from .models import Invoice

# Created by revision 0007; single definitions here because they are consumed
# twice each (generation + error-note table name) and a drift would mint
# numbers from a non-existent sequence.
BILLING_INVOICE_NUMBER_SEQ = "billing_invoice_number_seq"
BILLING_RECEIPT_NUMBER_SEQ = "billing_receipt_number_seq"

if TYPE_CHECKING:
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.selectable import Select

    from .exceptions import InvoiceResult


class InvoiceRepository:
    """Repository for invoice lifecycle."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    @trace_layer("repository")
    async def create(self, invoice: Invoice) -> InvoiceResult[Invoice]:
        try:
            self.session.add(invoice)
            await self.session.flush()
            return Success(invoice)
        except IntegrityError as exc:
            add_database_error_note(exc, table="invoices")
            await self.session.rollback()
            return Failure(
                InvoiceConflictError(
                    message="Invoice creation failed due to a constraint violation",
                    details={"invoice_number": invoice.invoice_number, "error": str(exc)},
                    source="invoice_repository",
                )
            )
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="invoices")
            await self.session.rollback()
            return Failure(
                InvoiceInfrastructureError(
                    message="Database error while creating invoice",
                    details={"error": str(exc)},
                    source="invoice_repository",
                )
            )

    @trace_layer("repository")
    async def find_by_id(self, invoice_id: str | UUID) -> InvoiceResult[Invoice | None]:
        try:
            statement: Select[tuple[Invoice]] = select(Invoice).where(Invoice.id == invoice_id)
            result = await self.session.execute(statement)
            invoice = result.scalar_one_or_none()
            if invoice is None:
                return Failure(
                    InvoiceNotFoundError(
                        message="Invoice not found",
                        details={"invoice_id": str(invoice_id)},
                        source="invoice_repository",
                    )
                )
            return Success(invoice)
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="invoices")
            await self.session.rollback()
            return Failure(
                InvoiceInfrastructureError(
                    message="Database error while fetching invoice",
                    details={"invoice_id": str(invoice_id), "error": str(exc)},
                    source="invoice_repository",
                )
            )

    @trace_layer("repository")
    async def find_by_id_for_update(self, invoice_id: str | UUID) -> InvoiceResult[Invoice | None]:
        """Fetch invoice with row-level lock (SELECT ... FOR UPDATE)."""
        try:
            statement: Select[tuple[Invoice]] = (
                select(Invoice).where(Invoice.id == invoice_id).with_for_update()
            )
            result = await self.session.execute(statement)
            return Success(result.scalar_one_or_none())
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="invoices")
            await self.session.rollback()
            return Failure(
                InvoiceInfrastructureError(
                    message="Database error while fetching invoice for update",
                    details={"invoice_id": str(invoice_id), "error": str(exc)},
                    source="invoice_repository",
                )
            )

    @trace_layer("repository")
    async def find_by_payment_id(self, payment_id: str | UUID) -> InvoiceResult[Invoice | None]:
        try:
            statement: Select[tuple[Invoice]] = select(Invoice).where(
                Invoice.payment_id == payment_id
            )
            result = await self.session.execute(statement)
            return Success(result.scalar_one_or_none())
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="invoices")
            await self.session.rollback()
            return Failure(
                InvoiceInfrastructureError(
                    message="Database error while fetching invoice by payment",
                    details={"payment_id": str(payment_id), "error": str(exc)},
                    source="invoice_repository",
                )
            )

    @trace_layer("repository")
    async def list_by_user(
        self,
        user_id: str,
        *,
        subscription_id: str | UUID | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> InvoiceResult[tuple[list[Invoice], int]]:
        """List issued/paid invoices for a user (Requirement 13) with the page total.

        Returns ``(items, total_count)`` for the requested slice — the same
        pagination contract the subscriptions list uses, so the invoice
        endpoint renders the shared ``{items, total, limit, offset}`` envelope
        (F11) instead of a bare array.
        """
        try:
            conditions = [
                Invoice.user_id == user_id,
            ]
            if status is not None:
                conditions.append(Invoice.status == status)
            else:
                conditions.append(Invoice.status.in_(["issued", "paid"]))
            if subscription_id is not None:
                conditions.append(Invoice.subscription_id == subscription_id)
            if status is not None:
                conditions.append(Invoice.status == status)
            total_statement = select(func.count()).select_from(Invoice).where(*conditions)
            total = (await self.session.execute(total_statement)).scalar_one()
            statement: Select[tuple[Invoice]] = (
                select(Invoice)
                .where(*conditions)
                .order_by(Invoice.issued_at.desc())
                .limit(limit)
                .offset(offset)
            )
            result = await self.session.execute(statement)
            return Success((list(result.scalars().all()), int(total)))
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="invoices")
            await self.session.rollback()
            return Failure(
                InvoiceInfrastructureError(
                    message="Database error while listing invoices",
                    details={"user_id": user_id, "error": str(exc)},
                    source="invoice_repository",
                )
            )

    @trace_layer("repository")
    async def list_by_subscription(
        self, subscription_id: str | UUID
    ) -> InvoiceResult[list[Invoice]]:
        try:
            statement: Select[tuple[Invoice]] = (
                select(Invoice)
                .where(Invoice.subscription_id == subscription_id)
                .order_by(Invoice.created_at.desc())
            )
            result = await self.session.execute(statement)
            return Success(list(result.scalars().all()))
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="invoices")
            await self.session.rollback()
            return Failure(
                InvoiceInfrastructureError(
                    message="Database error while listing invoices for subscription",
                    details={"subscription_id": str(subscription_id), "error": str(exc)},
                    source="invoice_repository",
                )
            )

    @trace_layer("repository")
    async def generate_invoice_number(self, *, prefix: str, year: int) -> InvoiceResult[str]:
        """Sequential invoice number via a PostgreSQL sequence (Requirement 12.1)."""
        try:
            # Expression form of SELECT nextval('billing_invoice_number_seq').
            result = await self.session.execute(select(func.nextval(BILLING_INVOICE_NUMBER_SEQ)))
            sequence = int(result.scalar_one())
            return Success(f"{prefix}-{year}-{sequence:04d}")
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="billing_invoice_number_seq")
            await self.session.rollback()
            return Failure(
                InvoiceInfrastructureError(
                    message="Database error while generating invoice number",
                    details={"error": str(exc)},
                    source="invoice_repository",
                )
            )

    @trace_layer("repository")
    async def generate_receipt_number(self, *, prefix: str, year: int) -> InvoiceResult[str]:
        """Sequential receipt number via a PostgreSQL sequence (Requirement 36.3)."""
        try:
            # Expression form of SELECT nextval('billing_receipt_number_seq').
            result = await self.session.execute(select(func.nextval(BILLING_RECEIPT_NUMBER_SEQ)))
            sequence = int(result.scalar_one())
            return Success(f"{prefix}-{year}-{sequence:04d}")
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="billing_receipt_number_seq")
            await self.session.rollback()
            return Failure(
                InvoiceInfrastructureError(
                    message="Database error while generating receipt number",
                    details={"error": str(exc)},
                    source="invoice_repository",
                )
            )

    @trace_layer("repository")
    async def update_status(
        self,
        invoice: Invoice,
        *,
        status: str,
        extra_values: dict[str, object] | None = None,
    ) -> InvoiceResult[Invoice]:
        try:
            values: dict[str, object] = {"status": status}
            if extra_values:
                values.update(extra_values)
            statement = (
                update(Invoice)
                .where(Invoice.id == invoice.id)
                .values(**values, updated_at=datetime.now(tz=UTC))
                .returning(Invoice)
            )
            result = await self.session.execute(statement)
            updated = result.scalar_one_or_none()
            if updated is None:
                return Failure(
                    InvoiceNotFoundError(
                        message="Invoice not found",
                        details={"invoice_id": str(invoice.id)},
                        source="invoice_repository",
                    )
                )
            return Success(updated)
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="invoices")
            await self.session.rollback()
            return Failure(
                InvoiceInfrastructureError(
                    message="Database error while updating invoice status",
                    details={"invoice_id": str(invoice.id), "error": str(exc)},
                    source="invoice_repository",
                )
            )
