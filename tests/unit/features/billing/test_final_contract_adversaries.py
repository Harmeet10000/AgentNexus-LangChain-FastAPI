"""Independent adversarial contracts for the final billing invariants.

The tests in this module deliberately sit on the public coordinator/service
ports and use failpoint doubles at the provider or repository boundary.  They
model the crashes that happen between two durable writes, where a happy-path
test cannot prove that a retry is safe.

Sibling modules split the remaining adversaries by domain:
``test_final_contract_cancel_refunds.py``, ``test_final_contract_webhook_capture.py``,
``test_final_contract_capture_recovery.py`` and
``test_final_contract_capture_pairing_cas.py``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from returns.result import Success

from app.features.billing.providers import (
    CreateSubscriptionOperation,
    InMemoryBillingProvider,
    ProviderOperationKind,
    ProviderSubscriptionState,
    ProviderSuccess,
)
from app.features.billing.subscriptions.coordinator import (
    InMemoryLifecyclePersistence,
    IntentStatus,
    LifecycleRecord,
    ProviderOperationIntent,
    SubscriptionLifecycleCoordinator,
)
from app.features.billing.subscriptions.lifecycle import (
    CommandMetadata,
    CreatedState,
    CreateSubscription,
    PolicyContext,
    SubscriptionSnapshot,
)

if TYPE_CHECKING:
    from typing import Any


NOW = datetime(2026, 10, 20, 12, tzinfo=UTC)
PLAN_LOCAL = "plan-local-uuid"
PLAN_PROVIDER = "rp_plan_bound"


def _created_record() -> LifecycleRecord:
    return LifecycleRecord(
        snapshot=SubscriptionSnapshot(
            id="sub-child-crash",
            user_id="user-1",
            plan_id=PLAN_LOCAL,
            state=CreatedState(),
            version=0,
        ),
        customer_email="customer@example.test",
        desired_provider_plan_id=PLAN_PROVIDER,
    )


class _CrashAfterChildPostProvider(InMemoryBillingProvider):
    """The first child POST succeeds remotely, then the worker crashes."""

    def __init__(self) -> None:
        super().__init__()
        self.subscription_posts = 0

    async def execute(self, operation: Any):  # type: ignore[no-untyped-def]
        if operation.kind is ProviderOperationKind.CREATE_SUBSCRIPTION:
            self.subscription_posts += 1
            if self.subscription_posts == 1:
                message = "worker crashed after child POST"
                raise RuntimeError(message)
            return Success(
                ProviderSuccess(
                    operation=operation.kind,
                    correlation_id=operation.correlation_id,
                    value=ProviderSubscriptionState(
                        provider_subscription_id="sub-remote-1",
                        status="active",
                        plan_id=operation.plan_id,
                    ),
                )
            )
        if operation.kind is ProviderOperationKind.FIND_SUBSCRIPTION_BY_CORRELATION:
            return Success(
                ProviderSuccess(
                    operation=operation.kind,
                    correlation_id=operation.correlation_id,
                    value=ProviderSubscriptionState(
                        provider_subscription_id="sub-remote-1",
                        status="active",
                        plan_id=PLAN_PROVIDER,
                    ),
                )
            )
        return await super().execute(operation)


@pytest.mark.asyncio
async def test_customer_child_intent_crash_is_replayable_without_a_second_subscription_post() -> (
    None
):
    """A crash between child-intent persistence and its POST must be safe."""
    persistence = InMemoryLifecyclePersistence({"sub-child-crash": _created_record()})
    provider = _CrashAfterChildPostProvider()
    coordinator = SubscriptionLifecycleCoordinator(persistence, provider)
    command = CreateSubscription(
        metadata=CommandMetadata(request_id="create-child-crash"), plan_id=PLAN_LOCAL
    )

    with pytest.raises(RuntimeError, match="child POST"):
        await coordinator.apply(
            command,
            "create-child-crash",
            subscription_id="sub-child-crash",
            context=PolicyContext(now=NOW),
        )

    retried = await coordinator.apply(
        command,
        "create-child-crash",
        subscription_id="sub-child-crash",
        context=PolicyContext(now=NOW),
    )

    assert isinstance(retried, Success)
    assert provider.subscription_posts == 1
    child_keys = [key for key in persistence.intents if key.endswith(":subscription")]
    assert len(child_keys) == 1
    assert persistence.intents[child_keys[0]].status is IntentStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_scheduled_pending_recovery_uses_explicit_provider_plan_binding() -> None:
    """The recovery sweep must execute durable PENDING work with provider IDs."""
    persistence = InMemoryLifecyclePersistence({"sub-child-crash": _created_record()})
    operation = CreateSubscriptionOperation(
        plan_id=PLAN_PROVIDER,
        customer_id="cust-1",
        total_count=0,
        quantity=1,
        customer_notify=True,
        correlation_id="scheduled-create",
    )
    persistence.intents["scheduled-create"] = ProviderOperationIntent(
        key="scheduled-create",
        subscription_id="sub-child-crash",
        operation=operation,
    )
    provider = InMemoryBillingProvider()
    recovered = await SubscriptionLifecycleCoordinator(persistence, provider).recover_pending()

    assert recovered == Success(1)
    assert persistence.intents["scheduled-create"].status is IntentStatus.SUCCEEDED
    calls = [call.operation for call in provider.calls]
    create_call = next(
        call for call in calls if call.kind is ProviderOperationKind.CREATE_SUBSCRIPTION
    )
    assert create_call.plan_id == PLAN_PROVIDER
