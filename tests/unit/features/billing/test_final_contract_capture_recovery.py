"""Adversarial contracts for coordinator-level capture recovery.

Covers key-scoped recovery of pending payment-link intents after a capture,
retryable target-failure preservation, and the reconciliation job retrying
an existing payment while an upgrade is still pending.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from returns.result import Failure, Success

from app.features.billing.providers import (
    CreatePaymentLinkOperation,
    InMemoryBillingProvider,
    ProviderOperationKind,
    ProviderPaymentState,
    ProviderUnavailableError,
)
from app.features.billing.subscriptions.coordinator import (
    InMemoryLifecyclePersistence,
    IntentStatus,
    LifecycleCoordinatorTransientProviderError,
    LifecycleRecord,
    ProviderOperationIntent,
    SubscriptionLifecycleCoordinator,
)
from app.features.billing.subscriptions.lifecycle import (
    ActiveState,
    SubscriptionSnapshot,
)

if TYPE_CHECKING:
    from typing import Any


NOW = datetime(2026, 10, 20, 12, tzinfo=UTC)


class _CaptureRecoveryProvider(InMemoryBillingProvider):
    def __init__(self, *, fail_target: bool = False) -> None:
        super().__init__()
        self.fail_target = fail_target
        self.attempted: list[str] = []

    async def execute(self, operation: Any):  # type: ignore[no-untyped-def]
        if isinstance(operation, CreatePaymentLinkOperation):
            self.attempted.append(operation.correlation_id)
        if (
            isinstance(operation, CreatePaymentLinkOperation)
            and operation.correlation_id == "target-link"
            and self.fail_target
        ):
            return Failure(ProviderUnavailableError())
        if (
            isinstance(operation, CreatePaymentLinkOperation)
            and operation.correlation_id == "unrelated-link"
        ):
            return Failure(ProviderUnavailableError())
        return await super().execute(operation)


def _capture_recovery_intent(
    key: str, *, subscription_id: str = "sub-capture"
) -> ProviderOperationIntent:
    return ProviderOperationIntent(
        key=key,
        subscription_id=subscription_id,
        operation=CreatePaymentLinkOperation(
            amount=1_000,
            currency="INR",
            description="upgrade",
            correlation_id=key,
            notes={
                "upgrade_dependency": "true",
                "amount_paisa": "1000",
                "currency": "INR",
            },
        ),
    )


@pytest.mark.asyncio
async def test_capture_recovery_is_key_scoped_and_ignores_unrelated_failure() -> None:
    persistence = InMemoryLifecyclePersistence(
        {
            "sub-capture": LifecycleRecord(
                snapshot=SubscriptionSnapshot(
                    id="sub-capture",
                    user_id="user-1",
                    plan_id="plan-1",
                    state=ActiveState(period_start=NOW, period_end=NOW),
                    version=1,
                ),
                provider_subscription_id="provider-sub-1",
            )
        }
    )
    persistence.intents["target-link"] = _capture_recovery_intent("target-link")
    persistence.intents["unrelated-link"] = _capture_recovery_intent("unrelated-link")
    provider = _CaptureRecoveryProvider()
    coordinator = SubscriptionLifecycleCoordinator(persistence, provider)

    result = await coordinator.recover_pending_for_capture(
        subscription_id="sub-capture",
        payment_link_key="target-link",
        payment_id="payment-capture",
        amount_paisa=1_000,
        currency="INR",
    )

    assert isinstance(result, Success)
    assert provider.attempted == ["target-link"]
    assert persistence.intents["target-link"].status is IntentStatus.SUCCEEDED
    assert persistence.intents["unrelated-link"].status is IntentStatus.PENDING


@pytest.mark.asyncio
async def test_reconciliation_retries_existing_payment_while_upgrade_is_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.features.billing import jobs

    subscription_id = uuid4()
    subscription = SimpleNamespace(
        id=subscription_id,
        metadata_={"pending_upgrade": {"payment_link_key": "pending-link"}},
        version=3,
    )
    local_payment = SimpleNamespace(id=uuid4(), subscription_id=subscription_id)
    provider = InMemoryBillingProvider(
        payments=(
            ProviderPaymentState(
                provider_payment_id="pay-existing",
                status="captured",
                amount=1_000,
                currency="INR",
                subscription_id="sub-provider",
                captured_at=NOW,
            ),
        )
    )

    class _Payments:
        def __init__(self) -> None:
            self.lookups = 0

        async def find_by_razorpay_id(self, _payment_id: str):
            self.lookups += 1
            return Success(local_payment)

    payments = _Payments()

    class _PaymentService:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.payments = payments

    class _Subscriptions:
        async def find_by_id(self, _subscription_id: object):
            return Success(subscription)

        async def find_by_razorpay_id(self, _subscription_id: str):
            return Success(subscription)

    class _Lifecycle:
        attempts = 0

        async def observe(self, *args: object, **kwargs: object):
            del args, kwargs
            self.attempts += 1
            if self.attempts == 1:
                return Failure(
                    LifecycleCoordinatorTransientProviderError(
                        message="pending payment-link recovery is retryable",
                        source="test",
                        operation=ProviderOperationKind.CREATE_PAYMENT_LINK,
                    )
                )
            return Success(SimpleNamespace())

    lifecycle = _Lifecycle()

    @asynccontextmanager
    async def _independent_session(_factory: object):
        yield SimpleNamespace()

    monkeypatch.setattr(jobs, "PaymentService", _PaymentService)
    monkeypatch.setattr(
        jobs, "SubscriptionLifecycleCoordinator", lambda _persistence, _provider: lifecycle
    )
    monkeypatch.setattr(jobs, "_subscription_repo", lambda _session: _Subscriptions())
    monkeypatch.setattr(
        jobs,
        "_audit_repo",
        lambda _session: SimpleNamespace(record=AsyncMock(return_value=Success(None))),
    )
    monkeypatch.setattr(jobs, "independent_session", _independent_session)
    monkeypatch.setattr(
        jobs,
        "get_settings",
        lambda: SimpleNamespace(BILLING_RECONCILIATION_LOOKBACK_DAYS=1),
    )

    first = await jobs.reconciliation_job(object(), object(), provider=provider)
    second = await jobs.reconciliation_job(object(), object(), provider=provider)

    assert first["missing"] == 1
    assert second["reconciled"] == 1
    assert lifecycle.attempts == 2
    assert payments.lookups == 2


@pytest.mark.asyncio
async def test_capture_recovery_preserves_retryable_target_failure() -> None:
    persistence = InMemoryLifecyclePersistence(
        {
            "sub-capture": LifecycleRecord(
                snapshot=SubscriptionSnapshot(
                    id="sub-capture",
                    user_id="user-1",
                    plan_id="plan-1",
                    state=ActiveState(period_start=NOW, period_end=NOW),
                    version=1,
                )
            )
        }
    )
    persistence.intents["target-link"] = _capture_recovery_intent("target-link")
    persistence.intents["unrelated-link"] = _capture_recovery_intent("unrelated-link")
    provider = _CaptureRecoveryProvider(fail_target=True)
    coordinator = SubscriptionLifecycleCoordinator(persistence, provider)

    result = await coordinator.recover_pending_for_capture(
        subscription_id="sub-capture",
        payment_link_key="target-link",
        payment_id="payment-capture",
        amount_paisa=1_000,
        currency="INR",
    )

    assert isinstance(result, Failure)
    assert isinstance(result.failure(), LifecycleCoordinatorTransientProviderError)
    assert result.failure().retryable is True
    assert provider.attempted == ["target-link"]
    assert persistence.intents["unrelated-link"].status is IntentStatus.PENDING
