"""Scheduled credit jobs: daily expiration, weekly reconciliation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from returns.result import Failure
from sqlalchemy import select

from app.features.audit.module import build_audit_recorder
from app.features.audit.public import RecordAuditEntryInput
from app.features.billing.credits.models import UserCredit
from app.features.billing.credits.repository import ConsumptionRepository, CreditRepository
from app.features.billing.credits.service import CreditService
from app.platform.db.postgres import init_db
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from typing import NoReturn

    from app.features.billing.credits.exceptions import CreditError


class CreditJobFailedError(RuntimeError):
    """A non-retryable credit job failure surfaced to Celery."""


def _raise_credit_failure(error: CreditError) -> NoReturn:
    if error.retryable:
        raise TimeoutError(error.message)
    raise CreditJobFailedError(error.message)


async def expire_credits_job() -> dict[str, int]:
    engine, session_local = await init_db()
    try:
        async with session_local() as session:
            service = CreditService(
                session,
                credit_repo=CreditRepository(session),
                consumptions=ConsumptionRepository(session),
                audit=build_audit_recorder(session),
            )
            stage = "expire"
            try:
                count = await service.expire_credits()
                if isinstance(count, Failure):
                    error = count.failure()
                    logger.bind(operation="credits.expire", error=error.message).error(
                        "Credit expiration failed"
                    )
                    _raise_credit_failure(error)
                stage = "commit"
                await session.commit()
            except Exception as exc:
                exc.add_note(f"operation=credits.expire, stage={stage}")
                await session.rollback()
                raise
            return {"expired": count.unwrap()}
    finally:
        await engine.dispose()


async def reconcile_credits_job() -> dict[str, int]:
    """Verify ledger integrity: credit_amount == remaining_balance + SUM(consumed_amount)."""
    engine, session_local = await init_db()
    try:
        async with session_local() as session:
            consumption_repo = ConsumptionRepository(session)
            audit = build_audit_recorder(session)

            statement = select(UserCredit).where(UserCredit.deleted_at.is_(None))
            result = await session.execute(statement)
            all_credits = list(result.scalars().all())

            discrepancies: list[dict[str, object]] = []
            for credit in all_credits:
                total_consumed_result = await consumption_repo.get_total_consumed(credit.id)
                if isinstance(total_consumed_result, Failure):
                    consumed_error = total_consumed_result.failure()
                    logger.bind(
                        operation="credits.reconcile",
                        credit_id=str(credit.id),
                        error=consumed_error.message,
                    ).warning("Failed to get consumed total")
                    continue
                total_consumed = total_consumed_result.unwrap()
                expected_remaining = credit.credit_amount - total_consumed
                if credit.remaining_balance != expected_remaining:
                    discrepancies.append(
                        {
                            "credit_id": str(credit.id),
                            "user_id": credit.user_id,
                            "credit_amount": credit.credit_amount,
                            "remaining_balance": credit.remaining_balance,
                            "total_consumed": total_consumed,
                            "expected_remaining": expected_remaining,
                        }
                    )

            if discrepancies:
                logger.bind(
                    operation="credits.reconcile",
                    discrepancy_count=len(discrepancies),
                ).error("Ledger discrepancies detected")
                await audit.record(
                    RecordAuditEntryInput(
                        entity_type="system",
                        entity_id="credits",
                        action="credit.reconciliation_discrepancy",
                        changes={"discrepancies": discrepancies, "total_checked": len(all_credits)},
                    )
                )
            else:
                logger.bind(
                    operation="credits.reconcile",
                    total_checked=len(all_credits),
                ).info("Credit ledger reconciliation passed")

            try:
                await session.commit()
            except Exception as exc:
                exc.add_note("operation=credits.reconcile, stage=commit")
                await session.rollback()
                raise

            return {"checked": len(all_credits), "discrepancies": len(discrepancies)}
    finally:
        await engine.dispose()


# Scheduler-dispatched with no keyword arguments; see the equivalent note in the
# billing jobs for why the empty contract is registered rather than left absent.
