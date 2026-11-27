"""Adversarial contracts for the cancel/refund money path.

Covers manual-review surfacing, refundable-payment selection, economic
idempotency keys across distinct request keys, crash-after-receipt replay,
receipt mismatch guardrails, source-invoice query contracts, unknown-outcome
refund replay and post-capture credit settlement cash math.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from returns.result import Failure, Success
from sqlalchemy.dialects import postgresql

from app.features.billing.payments.models import PaymentStatus
from app.features.billing.payments.repository import PaymentRepository
from app.features.billing.payments.service import PaymentService
from app.features.billing.providers import (
    CreateRefundOperation,
    InMemoryBillingProvider,
    ProviderOperationKind,
    ProviderReceipt,
    ProviderSuccess,
)
from app.features.billing.subscriptions.coordinator import (
    InMemoryLifecyclePersistence,
    LifecycleRecord,
    SubscriptionLifecycleCoordinator,
)
from app.features.billing.subscriptions.dto import SubscriptionCancelDTO
from app.features.billing.subscriptions.exceptions import (
    SubscriptionInfrastructureError,
    SubscriptionRefundError,
)
from app.features.billing.subscriptions.lifecycle import (
    ActiveState,
    SubscriptionSnapshot,
)
from app.features.billing.subscriptions.models import SubscriptionStatus
from app.features.billing.subscriptions.service import SubscriptionService

if TYPE_CHECKING:
    from typing import Any


NOW = datetime(2026, 10, 20, 12, tzinfo=UTC)
PLAN_LOCAL = "plan-local-uuid"
PLAN_PROVIDER = "rp_plan_bound"


def _cancel_subscription() -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        user_id="user-1",
        plan_id="plan-1",
        status=SubscriptionStatus.CANCELLED.value,
        version=4,
        current_period_start=datetime(2026, 10, 1, tzinfo=UTC),
        current_period_end=datetime(2026, 11, 1, tzinfo=UTC),
        trial_end=None,
        cancel_at_period_end=False,
        pause_start=None,
        pause_end=None,
        retry_count=0,
        currency_display="INR",
        remote_sync="pending",
        observed_plan_id=None,
        entitlement_until=None,
        cancellation_requested_at=None,
        razorpay_subscription_id="sub-remote",
        created_at=NOW,
        updated_at=NOW,
        metadata_={},
    )


def _cancel_service(
    subscription: SimpleNamespace, payments: object, coordinator: object
) -> SubscriptionService:
    plan = SimpleNamespace(
        id="plan-1",
        name="Pro",
        amount=1_000,
        interval="monthly",
        currency="INR",
        refund_policy="FULL",
    )
    subscriptions = SimpleNamespace(
        find_by_id=AsyncMock(side_effect=[Success(subscription), Success(subscription)]),
        update_with_lock=AsyncMock(return_value=Success(subscription)),
    )
    plans = SimpleNamespace(find_by_id=AsyncMock(return_value=Success(plan)))
    audit = SimpleNamespace(record=AsyncMock(return_value=Success(None)))
    return SubscriptionService(
        object(),
        subscriptions,  # type: ignore[arg-type]
        plans,  # type: ignore[arg-type]
        payments,  # type: ignore[arg-type]
        audit,  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        coordinator,  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
async def test_cancel_payment_lookup_failure_surfaces_manual_review() -> None:
    subscription = _cancel_subscription()
    payments = SimpleNamespace(
        find_by_subscription=AsyncMock(
            return_value=Failure(
                SubscriptionInfrastructureError(
                    message="payments unavailable", source="payment_repository", operation="find"
                )
            )
        )
    )
    service = _cancel_service(subscription, payments, SimpleNamespace())

    result = await service.cancel_subscription(
        "user-1", str(subscription.id), SubscriptionCancelDTO(cancel_at_period_end=False)
    )

    assert isinstance(result, Failure)
    assert isinstance(result.failure(), SubscriptionRefundError)
    assert result.failure().details["manual_review"] is True


@pytest.mark.asyncio
async def test_cancel_chooses_latest_captured_payment_before_newer_failed_row() -> None:
    subscription = _cancel_subscription()
    captured_old = SimpleNamespace(
        id=uuid4(),
        subscription_id=subscription.id,
        razorpay_payment_id="pay-captured-old",
        amount=1_000,
        status=PaymentStatus.CAPTURED.value,
        refund_amount=Decimal(0),
        metadata_={},
        currency="INR",
        captured_at=datetime(2026, 10, 1, tzinfo=UTC),
        created_at=datetime(2026, 10, 1, 1, tzinfo=UTC),
    )
    captured_current = SimpleNamespace(
        id=uuid4(),
        subscription_id=subscription.id,
        razorpay_payment_id="pay-captured-current",
        amount=1_500,
        status=PaymentStatus.PARTIALLY_REFUNDED.value,
        refund_amount=Decimal("5.00"),
        metadata_={},
        currency="INR",
        captured_at=datetime(2026, 10, 15, tzinfo=UTC),
        created_at=datetime(2026, 10, 15, 1, tzinfo=UTC),
    )
    failed = SimpleNamespace(
        id=uuid4(),
        subscription_id=subscription.id,
        razorpay_payment_id="pay-failed-new",
        amount=0,
        status=PaymentStatus.FAILED.value,
        refund_amount=Decimal(0),
        metadata_={},
        currency="INR",
        captured_at=datetime(2026, 10, 20, tzinfo=UTC),
        created_at=datetime(2026, 10, 20, 1, tzinfo=UTC),
    )

    def refundable_rows(_id: object, *, limit: int | None = None):
        rows = [failed, captured_old, captured_current]
        return Success(rows if limit is None else rows[:limit])

    payments = SimpleNamespace(
        find_by_subscription=AsyncMock(side_effect=refundable_rows),
        find_refundable_captured_by_subscription=AsyncMock(
            return_value=Success([failed, captured_old, captured_current])
        ),
        update_status=AsyncMock(return_value=Success(captured_current)),
    )
    coordinator = SimpleNamespace(
        execute_provider_operation=AsyncMock(
            return_value=Success(
                ProviderSuccess(
                    operation=ProviderOperationKind.CREATE_REFUND,
                    correlation_id="cancel-refund",
                    value=ProviderReceipt(
                        provider_refund_id="rfnd-current-capture",
                        payment_id="pay-captured-current",
                        amount=1_000,
                    ),
                )
            )
        )
    )
    service = _cancel_service(subscription, payments, coordinator)

    result = await service.cancel_subscription(
        "user-1", str(subscription.id), SubscriptionCancelDTO(cancel_at_period_end=False)
    )

    assert isinstance(result, Success)
    payments.find_refundable_captured_by_subscription.assert_awaited_once_with(subscription.id)
    coordinator.execute_provider_operation.assert_awaited_once()
    assert (
        coordinator.execute_provider_operation.await_args.args[0].payment_id
        == "pay-captured-current"
    )


@pytest.mark.asyncio
async def test_cancel_refund_uses_economic_key_across_distinct_request_keys() -> None:
    """Concurrent retries with new HTTP keys cannot issue a second refund."""
    subscription = _cancel_subscription()
    payment = SimpleNamespace(
        id=uuid4(),
        subscription_id=subscription.id,
        razorpay_payment_id="pay-cancel-once",
        amount=1_000,
        status=PaymentStatus.CAPTURED.value,
        refund_amount=Decimal(0),
        metadata_={},
        currency="INR",
        captured_at=datetime(2026, 10, 15, tzinfo=UTC),
        created_at=datetime(2026, 10, 15, 1, tzinfo=UTC),
    )

    class _GatedRefundProvider(InMemoryBillingProvider):
        def __init__(self) -> None:
            super().__init__()
            self.create_started = asyncio.Event()
            self.release_create = asyncio.Event()
            self.create_done = asyncio.Event()
            self.refund_posts = 0

        async def execute(self, operation: Any):  # type: ignore[no-untyped-def]
            if operation.kind is ProviderOperationKind.CREATE_REFUND:
                self.refund_posts += 1
                self.create_started.set()
                await self.release_create.wait()
                result = await super().execute(operation)
                self.create_done.set()
                return result
            if operation.kind is ProviderOperationKind.FIND_REFUND_BY_CORRELATION:
                # The losing caller must reconcile the winner's receipt; it
                # must not turn the claim race into another POST.
                await self.create_done.wait()
            return await super().execute(operation)

    provider = _GatedRefundProvider()
    persistence = InMemoryLifecyclePersistence(
        {
            str(subscription.id): LifecycleRecord(
                snapshot=SubscriptionSnapshot(
                    id=str(subscription.id),
                    user_id=subscription.user_id,
                    plan_id=str(subscription.plan_id),
                    state=ActiveState(),
                )
            )
        }
    )
    coordinator = SubscriptionLifecycleCoordinator(persistence, provider)

    def update_payment(
        candidate: object, *, status: str, extra_values: dict[str, object] | None = None
    ) -> Success[object]:
        del status
        values = extra_values or {}
        payment.refund_amount = values["refund_amount"]
        payment.metadata_ = values["metadata_"]
        return Success(candidate)

    payments = SimpleNamespace(
        find_refundable_captured_by_subscription=AsyncMock(return_value=Success([payment])),
        update_status=AsyncMock(side_effect=update_payment),
    )
    service = _cancel_service(subscription, payments, coordinator)

    first = asyncio.create_task(
        service._refund_on_cancel(
            subscription,
            SimpleNamespace(refund_policy="FULL"),
            "user-1",
            idempotency_key="request-A",
        )
    )
    await provider.create_started.wait()
    second = asyncio.create_task(
        service._refund_on_cancel(
            subscription,
            SimpleNamespace(refund_policy="FULL"),
            "user-1",
            idempotency_key="request-B",
        )
    )
    await asyncio.sleep(0)
    provider.release_create.set()
    results = await asyncio.gather(first, second)

    assert all(isinstance(result, Success) for result in results)
    assert sorted(result.unwrap() for result in results) == [0, 1_000]
    assert provider.refund_posts == 1
    assert payment.refund_amount == 10
    assert payment.metadata_["processed_refund_ids"] == ["rfnd_memory_1"]
    assert list(persistence.intents) == [f"billing:cancel-refund:{subscription.id}:{payment.id}"]


@pytest.mark.asyncio
async def test_cancel_refund_retry_reconciles_crash_after_remote_receipt() -> None:
    """A crash after POST is recovered by correlation read, not a second POST."""
    subscription = _cancel_subscription()
    payment = SimpleNamespace(
        id=uuid4(),
        subscription_id=subscription.id,
        razorpay_payment_id="pay-cancel-crash",
        amount=1_000,
        status=PaymentStatus.CAPTURED.value,
        refund_amount=Decimal(0),
        metadata_={},
        currency="INR",
        captured_at=datetime(2026, 10, 15, tzinfo=UTC),
        created_at=datetime(2026, 10, 15, 1, tzinfo=UTC),
    )

    class _CrashAfterRefundProvider(InMemoryBillingProvider):
        def __init__(self) -> None:
            super().__init__()
            self.refund_posts = 0
            self.crashed = False

        async def execute(self, operation: Any):  # type: ignore[no-untyped-def]
            if operation.kind is ProviderOperationKind.CREATE_REFUND:
                self.refund_posts += 1
                result = await super().execute(operation)
                if not self.crashed:
                    self.crashed = True
                    message = "worker crashed after refund POST"
                    raise RuntimeError(message)
                return result
            return await super().execute(operation)

    provider = _CrashAfterRefundProvider()
    persistence = InMemoryLifecyclePersistence(
        {
            str(subscription.id): LifecycleRecord(
                snapshot=SubscriptionSnapshot(
                    id=str(subscription.id),
                    user_id=subscription.user_id,
                    plan_id=str(subscription.plan_id),
                    state=ActiveState(),
                )
            )
        }
    )
    coordinator = SubscriptionLifecycleCoordinator(persistence, provider)

    def update_payment(
        candidate: object, *, status: str, extra_values: dict[str, object] | None = None
    ) -> Success[object]:
        del status
        values = extra_values or {}
        payment.refund_amount = values["refund_amount"]
        payment.metadata_ = values["metadata_"]
        return Success(candidate)

    payments = SimpleNamespace(
        find_refundable_captured_by_subscription=AsyncMock(return_value=Success([payment])),
        update_status=AsyncMock(side_effect=update_payment),
    )
    service = _cancel_service(subscription, payments, coordinator)

    first = await service._refund_on_cancel(
        subscription,
        SimpleNamespace(refund_policy="FULL"),
        "user-1",
        idempotency_key="request-A",
    )
    second = await service._refund_on_cancel(
        subscription,
        SimpleNamespace(refund_policy="FULL"),
        "user-1",
        idempotency_key="request-B",
    )

    assert isinstance(first, Failure)
    assert isinstance(second, Success)
    assert second.unwrap() == 1_000
    assert first.failure().details["refund_status"] == "unknown"
    assert provider.refund_posts == 1
    assert payment.refund_amount == 10
    assert payment.metadata_["processed_refund_ids"] == ["rfnd_memory_1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("receipt_payment_id", "receipt_amount"),
    [("pay-not-selected", 1_000), ("pay-captured-current", 999)],
)
async def test_cancel_receipt_mismatch_requires_manual_review_without_projection(
    receipt_payment_id: str, receipt_amount: int
) -> None:
    subscription = _cancel_subscription()
    payment = SimpleNamespace(
        id=uuid4(),
        subscription_id=subscription.id,
        razorpay_payment_id="pay-captured-current",
        amount=1_000,
        status=PaymentStatus.CAPTURED.value,
        refund_amount=Decimal(0),
        metadata_={},
        currency="INR",
        captured_at=datetime(2026, 10, 15, tzinfo=UTC),
        created_at=datetime(2026, 10, 15, 1, tzinfo=UTC),
    )
    payments = SimpleNamespace(
        find_refundable_captured_by_subscription=AsyncMock(return_value=Success([payment])),
        update_status=AsyncMock(return_value=Success(payment)),
    )
    coordinator = SimpleNamespace(
        execute_provider_operation=AsyncMock(
            return_value=Success(
                ProviderSuccess(
                    operation=ProviderOperationKind.CREATE_REFUND,
                    correlation_id="cancel-refund-mismatch",
                    value=ProviderReceipt(
                        provider_refund_id="rfnd-mismatch",
                        payment_id=receipt_payment_id,
                        amount=receipt_amount,
                    ),
                )
            )
        )
    )
    service = _cancel_service(subscription, payments, coordinator)

    result = await service.cancel_subscription(
        "user-1", str(subscription.id), SubscriptionCancelDTO(cancel_at_period_end=False)
    )

    assert isinstance(result, Failure)
    assert isinstance(result.failure(), SubscriptionRefundError)
    assert result.failure().details["manual_review"] is True
    assert result.failure().details["requires_reconciliation"] is True
    assert payments.update_status.await_count == 0
    assert service.audit.record.await_count == 0  # type: ignore[attr-defined]
    assert subscription.remote_sync == "pending"
    assert payment.refund_amount == Decimal(0)
    assert payment.metadata_ == {}


@pytest.mark.asyncio
async def test_source_invoice_search_is_not_limited_to_the_newest_hundred_payments() -> None:
    subscription = _cancel_subscription()
    source_invoice = uuid4()
    rows = [SimpleNamespace(status=PaymentStatus.FAILED.value, invoice_id=None) for _ in range(100)]
    rows.append(SimpleNamespace(status=PaymentStatus.CAPTURED.value, invoice_id=source_invoice))
    payments = SimpleNamespace(
        find_by_subscription=AsyncMock(
            side_effect=lambda _id, *, limit=None: Success(rows if limit is None else rows[:limit])
        )
    )
    service = _cancel_service(subscription, payments, SimpleNamespace())

    resolved = await service._authoritative_source_invoice_id(subscription)

    assert resolved == Success(source_invoice)
    assert payments.find_by_subscription.await_args.kwargs["limit"] is None


@pytest.mark.asyncio
async def test_source_invoice_query_sorts_undated_captures_last() -> None:
    source_invoice = uuid4()
    session = SimpleNamespace(
        execute=AsyncMock(return_value=SimpleNamespace(scalar_one_or_none=lambda: source_invoice)),
        rollback=AsyncMock(),
    )
    repository = PaymentRepository(session)

    resolved = await repository.find_oldest_captured_invoice_by_subscription(uuid4())

    assert resolved == Success(source_invoice)
    statement = session.execute.await_args.args[0]
    sql = str(statement.compile(dialect=postgresql.dialect()))
    assert "payments.captured_at ASC NULLS LAST" in sql


@pytest.mark.asyncio
async def test_unknown_refund_replay_keeps_one_remote_mutation_and_one_receipt() -> None:
    class _RefundProvider(InMemoryBillingProvider):
        def __init__(self) -> None:
            super().__init__()
            self.refund_posts = 0
            self.refund_reads = 0

        async def execute(self, operation: Any):  # type: ignore[no-untyped-def]
            if operation.kind is ProviderOperationKind.CREATE_REFUND:
                self.refund_posts += 1
                if self.refund_posts == 1:
                    from app.features.billing.providers import ProviderOutcomeUnknownError

                    return Failure(
                        ProviderOutcomeUnknownError(
                            operation=operation.kind, correlation_id=operation.correlation_id
                        )
                    )
            if operation.kind is ProviderOperationKind.FIND_REFUND_BY_CORRELATION:
                self.refund_reads += 1
                return Success(
                    ProviderSuccess(
                        operation=operation.kind,
                        correlation_id=operation.correlation_id,
                        value=ProviderReceipt(
                            provider_refund_id="rfnd-replay", payment_id="pay-1", amount=500
                        ),
                    )
                )
            return await super().execute(operation)

    provider = _RefundProvider()
    coordinator = SubscriptionLifecycleCoordinator(InMemoryLifecyclePersistence(), provider)
    operation = CreateRefundOperation(
        payment_id="pay-1", amount=500, correlation_id="refund-replay"
    )

    first = await coordinator.execute_provider_operation(
        operation, subscription_id=None, idempotency_key="refund-replay"
    )
    second = await coordinator.execute_provider_operation(
        operation, subscription_id=None, idempotency_key="refund-replay"
    )

    assert isinstance(first, Success)
    assert isinstance(second, Success)
    assert first.unwrap().value == second.unwrap().value
    assert provider.refund_posts == 1
    assert provider.refund_reads == 1


@pytest.mark.asyncio
async def test_post_capture_credit_settlement_refunds_once_and_preserves_invoice_cash_math() -> (
    None
):
    payment = SimpleNamespace(
        id=uuid4(),
        subscription_id="sub-settlement",
        razorpay_payment_id="pay-settlement",
        amount=1_000,
        currency="INR",
        status=PaymentStatus.CAPTURED.value,
        refund_amount=Decimal(0),
        metadata_={},
    )

    class _Payments:
        async def find_by_id_for_update(self, _payment_id: str):
            return Success(payment)

        async def update_status(self, _payment: object, *, status: str, extra_values=None):
            payment.status = status
            for key, value in (extra_values or {}).items():
                setattr(payment, key, value)
            return Success(payment)

    persistence = InMemoryLifecyclePersistence(
        {
            "sub-settlement": LifecycleRecord(
                snapshot=SubscriptionSnapshot(
                    id="sub-settlement",
                    user_id="user-1",
                    plan_id=PLAN_LOCAL,
                    state=ActiveState(
                        period_start=datetime(2026, 10, 1, tzinfo=UTC),
                        period_end=datetime(2026, 11, 1, tzinfo=UTC),
                    ),
                    version=1,
                ),
                provider_subscription_id="sub-remote",
                provider_plan_id=PLAN_PROVIDER,
            )
        }
    )
    provider = InMemoryBillingProvider()
    coordinator = SubscriptionLifecycleCoordinator(persistence, provider)
    service = PaymentService(
        payments=_Payments(),  # type: ignore[arg-type]
        audit=SimpleNamespace(record=AsyncMock(return_value=Success(None))),  # type: ignore[arg-type]
        lifecycle_coordinator=coordinator,  # type: ignore[arg-type]
    )

    first = await service.settle_credit_application(
        payment,
        invoice_id="invoice-settlement",
        credit_application_key="invoice:invoice-settlement",
        amount_paisa=300,
        user_id="user-1",
    )
    second = await service.settle_credit_application(
        payment,
        invoice_id="invoice-settlement",
        credit_application_key="invoice:invoice-settlement",
        amount_paisa=300,
        user_id="user-1",
    )

    assert isinstance(first, Success)
    assert isinstance(second, Success)
    assert (
        len(
            [
                call
                for call in provider.calls
                if call.operation.kind is ProviderOperationKind.CREATE_REFUND
            ]
        )
        == 1
    )
    assert payment.refund_amount == Decimal(3)
    assert payment.amount - int(payment.refund_amount * 100) == 700
    assert payment.amount - 300 == 700
