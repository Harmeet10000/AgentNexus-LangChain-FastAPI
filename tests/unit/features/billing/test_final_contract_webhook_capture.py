"""Adversarial contracts for webhook-driven capture handling.

Covers pending-upgrade recovery driven by a capture webhook, coordinator
generated payment-link keys surviving a crash between POST and durable
success, and malformed capture payloads failing before lifecycle staging.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from returns.result import Failure, Success

from app.features.billing.providers import (
    CreatePaymentLinkOperation,
    CreateSubscriptionOperation,
    InMemoryBillingProvider,
    ProviderUnavailableError,
)
from app.features.billing.subscriptions.coordinator import (
    InMemoryLifecyclePersistence,
    IntentStatus,
    LifecycleRecord,
    LifecycleRequest,
    ProviderOperationIntent,
    SubscriptionLifecycleCoordinator,
)
from app.features.billing.subscriptions.lifecycle import (
    ActiveState,
    ChangeSubscriptionPlan,
    CommandMetadata,
    PolicyContext,
    SubscriptionSnapshot,
)
from app.features.billing.webhooks.service import WebhookService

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
async def test_capture_before_link_reconciliation_is_recovered_before_dispatch() -> None:
    subscription = SimpleNamespace(
        id=uuid4(),
        metadata_={
            "pending_upgrade": {
                "payment_link_key": "link-intent-1",
                "amount_paisa": 1_000,
                "currency": "INR",
            }
        },
    )

    class _RecoveryCoordinator:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def recover_pending_for_capture(
            self,
            *,
            subscription_id: str,
            payment_link_key: str,
            payment_id: str,
            amount_paisa: int,
            currency: str,
        ):
            self.calls.append(
                {
                    "subscription_id": subscription_id,
                    "payment_link_key": payment_link_key,
                    "payment_id": payment_id,
                    "amount_paisa": amount_paisa,
                    "currency": currency,
                }
            )
            return Success(None)

    coordinator = _RecoveryCoordinator()
    service = WebhookService(
        webhooks=SimpleNamespace(),  # type: ignore[arg-type]
        subscriptions=SimpleNamespace(),  # type: ignore[arg-type]
        plans=SimpleNamespace(),  # type: ignore[arg-type]
        audit=SimpleNamespace(),  # type: ignore[arg-type]
        payment_service=SimpleNamespace(),  # type: ignore[arg-type]
        invoice_service=SimpleNamespace(),  # type: ignore[arg-type]
        lifecycle_coordinator=coordinator,  # type: ignore[arg-type]
    )

    recovered = await service._recover_pending_upgrade_for_capture(  # type: ignore[attr-defined]
        subscription,
        payment_id="pay-before-link",
        amount_paisa=1_000,
        currency="INR",
    )

    assert recovered == Success("link-intent-1")
    assert coordinator.calls == [
        {
            "subscription_id": str(subscription.id),
            "payment_link_key": "link-intent-1",
            "payment_id": "pay-before-link",
            "amount_paisa": 1_000,
            "currency": "INR",
        }
    ]


@pytest.mark.asyncio
async def test_webhook_capture_recovery_uses_coordinator_generated_payment_link_key() -> None:
    persistence = InMemoryLifecyclePersistence(
        {
            "sub-capture": LifecycleRecord(
                snapshot=SubscriptionSnapshot(
                    id="sub-capture",
                    user_id="user-1",
                    plan_id="plan-1",
                    state=ActiveState(
                        period_start=datetime(2026, 10, 1, tzinfo=UTC),
                        period_end=datetime(2026, 11, 1, tzinfo=UTC),
                    ),
                    version=1,
                    observed_plan_id="plan-1",
                ),
                provider_subscription_id="sub_memory_1",
                provider_plan_id="plan-1",
            )
        }
    )
    provider = _CaptureRecoveryProvider()
    await provider.execute(
        CreateSubscriptionOperation(
            plan_id="plan-1",
            customer_id="cust-1",
            total_count=0,
            quantity=1,
            customer_notify=True,
            correlation_id="seed",
        )
    )
    coordinator = SubscriptionLifecycleCoordinator(persistence, provider)
    staged = await coordinator.apply(
        LifecycleRequest(
            subscription_id="sub-capture",
            input=ChangeSubscriptionPlan(
                metadata=CommandMetadata(request_id="capture-command"),
                new_plan_id="plan-2",
                effective_at=NOW,
            ),
            context=PolicyContext(
                now=NOW,
                current_plan_amount=1_000,
                target_plan_amount=2_000,
                target_currency="INR",
                target_provider_plan_id="provider-plan-2",
            ),
        ),
        "capture-command",
    )
    assert isinstance(staged, Success)
    pending = persistence.records["sub-capture"].snapshot.pending_upgrade
    assert pending is not None
    payment_link_intents = [
        intent
        for intent in persistence.intents.values()
        if isinstance(intent.operation, CreatePaymentLinkOperation)
    ]
    assert len(payment_link_intents) == 1
    target = payment_link_intents[0]
    assert pending.payment_link_key == target.key

    # Model a capture arriving after the provider POST but before the durable
    # success state was finalized.  The existing lease forces reconciliation
    # to use a provider read, while the unrelated failing intent must remain
    # untouched.
    persistence.intents[target.key] = target.model_copy(update={"status": IntentStatus.PENDING})
    unrelated = _capture_recovery_intent("unrelated-link", subscription_id="sub-capture")
    persistence.intents[unrelated.key] = unrelated
    subscription = SimpleNamespace(
        id="sub-capture",
        metadata_={
            "pending_upgrade": {
                "payment_link_key": pending.payment_link_key,
                "amount_paisa": pending.amount_paisa,
                "currency": pending.currency,
            }
        },
    )
    service = WebhookService(
        webhooks=SimpleNamespace(),  # type: ignore[arg-type]
        subscriptions=SimpleNamespace(),  # type: ignore[arg-type]
        plans=SimpleNamespace(),  # type: ignore[arg-type]
        audit=SimpleNamespace(),  # type: ignore[arg-type]
        payment_service=SimpleNamespace(),  # type: ignore[arg-type]
        invoice_service=SimpleNamespace(),  # type: ignore[arg-type]
        lifecycle_coordinator=coordinator,
    )

    recovered = await service._recover_pending_upgrade_for_capture(  # type: ignore[attr-defined]
        subscription,
        payment_id="payment-capture",
        amount_paisa=pending.amount_paisa,
        currency=pending.currency,
    )

    assert recovered == Success(pending.payment_link_key)
    assert persistence.intents[target.key].status is IntentStatus.SUCCEEDED
    assert persistence.intents[unrelated.key].status is IntentStatus.PENDING
    assert all(
        getattr(call.operation, "correlation_id", None) != "unrelated-link"
        for call in provider.calls
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payment_id", "amount", "currency"),
    [("", 1_000, "INR"), ("pay-malformed", 0, "INR"), ("pay-malformed", 1_000, None)],
)
async def test_webhook_malformed_capture_fails_before_lifecycle_staging(
    payment_id: str, amount: object, currency: object
) -> None:
    subscription = SimpleNamespace(id=uuid4(), metadata_={})

    class _Coordinator:
        def __init__(self) -> None:
            self.calls = 0

        async def observe(self, *args: object, **kwargs: object):
            del args, kwargs
            self.calls += 1
            return Success(None)

    coordinator = _Coordinator()
    service = WebhookService(
        webhooks=SimpleNamespace(),  # type: ignore[arg-type]
        subscriptions=SimpleNamespace(
            find_by_razorpay_id=AsyncMock(return_value=Success(subscription))
        ),
        plans=SimpleNamespace(),  # type: ignore[arg-type]
        audit=SimpleNamespace(),  # type: ignore[arg-type]
        payment_service=SimpleNamespace(),  # type: ignore[arg-type]
        invoice_service=SimpleNamespace(),  # type: ignore[arg-type]
        lifecycle_coordinator=coordinator,  # type: ignore[arg-type]
    )

    result = await service._handle_payment_captured(  # type: ignore[attr-defined]
        {
            "payment": {
                "entity": {
                    "id": payment_id,
                    "amount": amount,
                    "currency": currency,
                    "subscription_id": "sub-provider",
                }
            }
        }
    )

    assert isinstance(result, Failure)
    assert coordinator.calls == 0
