"""Adversarial contracts for capture pairing and CAS claim races.

Covers exact production operation-key pairing for captured upgrades,
concurrent distinct-payment-id rejection, coordinator capture-pair claims
under concurrency and crash, and the in-memory/SQL claim capture-payment
CAS contracts.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import pytest
from returns.result import Failure, Success
from sqlalchemy.dialects import postgresql

from app.features.billing.providers import (
    CreatePaymentLinkOperation,
    CreateSubscriptionOperation,
    InMemoryBillingProvider,
    ProviderOperationKind,
    ProviderPaymentLink,
    ProviderSuccess,
)
from app.features.billing.subscriptions.coordinator import (
    CapturedUpgrade,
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
from app.features.billing.subscriptions.models import (
    ProviderOperationRecord,
    ProviderOperationState,
)
from app.features.billing.subscriptions.repository import SqlAlchemyLifecyclePersistence
from app.features.billing.webhooks.service import WebhookService

if TYPE_CHECKING:
    from typing import Any


PLAN_LOCAL = "plan-local-uuid"


@pytest.mark.asyncio
async def test_capture_completion_pairs_exact_production_operation_key() -> None:
    """A same-priced sibling link must never become the captured upgrade."""
    subscription_id = uuid4()
    target_key = "target-payment-link"
    target = ProviderOperationRecord(
        id=uuid4(),
        subscription_id=subscription_id,
        correlation_id=target_key,
        idempotency_key=target_key,
        operation_kind="create_payment_link",
        state=ProviderOperationState.SUCCEEDED.value,
        observation_data={},
        request_data={
            "operation": {
                "kind": "create_payment_link",
                "fields": {
                    "amount": 1_000,
                    "currency": "INR",
                    "notes": {
                        "subscription_id": str(subscription_id),
                        "upgrade_dependency": "true",
                        "target_plan_id": "target-plan",
                        "target_provider_plan_id": "rp_target-plan",
                        "amount_paisa": "1000",
                        "currency": "INR",
                    },
                },
            }
        },
    )
    unrelated = ProviderOperationRecord(
        id=uuid4(),
        subscription_id=subscription_id,
        correlation_id="unrelated-payment-link",
        idempotency_key="unrelated-payment-link",
        operation_kind="create_payment_link",
        state=ProviderOperationState.SUCCEEDED.value,
        observation_data={},
        request_data={
            "operation": {
                "kind": "create_payment_link",
                "fields": {
                    "amount": 1_000,
                    "currency": "INR",
                    "notes": {
                        "subscription_id": str(subscription_id),
                        "upgrade_dependency": "true",
                        "target_plan_id": "unrelated-plan",
                        "target_provider_plan_id": "rp_unrelated-plan",
                        "amount_paisa": "1000",
                        "currency": "INR",
                    },
                },
            }
        },
    )

    class _Session:
        def __init__(self) -> None:
            self.statements: list[object] = []
            self.rows = {target.idempotency_key: target, unrelated.idempotency_key: unrelated}

        async def execute(self, statement: object):
            self.statements.append(statement)
            if len(self.statements) == 1:
                params = cast("Any", statement).compile().params
                requested_key = next(value for value in params.values() if value in self.rows)
                return SimpleNamespace(scalar_one_or_none=lambda: self.rows[requested_key])
            return SimpleNamespace(scalar_one_or_none=lambda: target)

        async def commit(self) -> None:
            return None

    class _Coordinator:
        def __init__(self) -> None:
            self.dependencies: list[CapturedUpgrade] = []
            self.captured_payment: str | None = None

        async def complete_captured_upgrade(self, dependency: CapturedUpgrade):
            if self.captured_payment is None:
                self.captured_payment = dependency.payment_id
            elif self.captured_payment != dependency.payment_id:
                return Failure(
                    LifecycleCoordinatorTransientProviderError(
                        message="capture pairing conflict",
                        source="test",
                        operation=ProviderOperationKind.CHANGE_SUBSCRIPTION_PLAN,
                    )
                )
            self.dependencies.append(dependency)
            return Success(None)

    session = _Session()
    coordinator = _Coordinator()
    service = WebhookService(
        webhooks=SimpleNamespace(session=session),  # type: ignore[arg-type]
        subscriptions=SimpleNamespace(),  # type: ignore[arg-type]
        plans=SimpleNamespace(),  # type: ignore[arg-type]
        audit=SimpleNamespace(),  # type: ignore[arg-type]
        payment_service=SimpleNamespace(),  # type: ignore[arg-type]
        invoice_service=SimpleNamespace(),  # type: ignore[arg-type]
        lifecycle_coordinator=coordinator,  # type: ignore[arg-type]
    )
    subscription = SimpleNamespace(
        id=subscription_id,
        metadata_={
            "pending_upgrade": {
                "payment_link_key": target_key,
                "target_plan_id": "target-plan",
                "target_provider_plan_id": "rp_target-plan",
            }
        },
    )

    result = await service._complete_captured_upgrade(  # type: ignore[attr-defined]
        subscription,
        payment_id="captured-payment",
        amount_paisa=1_000,
        currency="INR",
        payment_link_key=target_key,
    )

    assert result == Success(None)
    assert coordinator.dependencies[0].payment_link_key == target_key
    assert coordinator.dependencies[0].target_plan_id == "target-plan"
    assert unrelated.observation_data == {}
    assert "ORDER BY" not in str(session.statements[0]).upper()


@pytest.mark.asyncio
async def test_capture_pairing_cas_rejects_concurrent_distinct_payment_ids() -> None:
    """Only one capture may claim a payment-link operation under concurrency."""
    subscription_id = uuid4()
    payment_link_key = "capture-pair-cas"
    row = SimpleNamespace(
        id=uuid4(),
        subscription_id=subscription_id,
        operation_kind="create_payment_link",
        state=ProviderOperationState.SUCCEEDED.value,
        observation_data={},
        request_data={
            "operation": {
                "kind": "create_payment_link",
                "fields": {
                    "amount": 1_000,
                    "currency": "INR",
                    "notes": {
                        "subscription_id": str(subscription_id),
                        "upgrade_dependency": "true",
                        "target_plan_id": "target-plan",
                        "target_provider_plan_id": "rp_target-plan",
                        "amount_paisa": "1000",
                        "currency": "INR",
                    },
                },
            }
        },
    )

    class _PairStore:
        def __init__(self) -> None:
            self.lock = asyncio.Lock()
            self.reads = 0
            self.reads_ready = asyncio.Event()
            self.captured_payment: str | None = None

    class _Session:
        def __init__(self, store: _PairStore, payment_id: str) -> None:
            self.store = store
            self.payment_id = payment_id
            self.calls = 0

        async def execute(self, statement: object):
            del statement
            self.calls += 1
            if self.calls == 1:
                self.store.reads += 1
                if self.store.reads == 2:
                    self.store.reads_ready.set()
                await self.store.reads_ready.wait()
                return SimpleNamespace(
                    scalar_one_or_none=lambda: SimpleNamespace(
                        **{**vars(row), "observation_data": {}}
                    )
                )
            if self.calls == 2:
                async with self.store.lock:
                    if self.store.captured_payment is not None:
                        return SimpleNamespace(scalar_one_or_none=lambda: None)
                    self.store.captured_payment = self.payment_id
                    row.observation_data = {"captured_payment_id": self.payment_id}
                    return SimpleNamespace(scalar_one_or_none=lambda: row)
            return SimpleNamespace(scalar_one_or_none=lambda: row)

        async def commit(self) -> None:
            return None

        async def rollback(self) -> None:
            return None

    class _Coordinator:
        def __init__(self) -> None:
            self.dependencies: list[CapturedUpgrade] = []
            self.captured_payment: str | None = None

        async def complete_captured_upgrade(self, dependency: CapturedUpgrade):
            if self.captured_payment is None:
                self.captured_payment = dependency.payment_id
            elif self.captured_payment != dependency.payment_id:
                return Failure(
                    LifecycleCoordinatorTransientProviderError(
                        message="capture pairing conflict",
                        source="test",
                        operation=ProviderOperationKind.CHANGE_SUBSCRIPTION_PLAN,
                    )
                )
            self.dependencies.append(dependency)
            return Success(None)

    store = _PairStore()
    coordinator = _Coordinator()
    subscription = SimpleNamespace(
        id=subscription_id,
        metadata_={
            "pending_upgrade": {
                "payment_link_key": payment_link_key,
                "target_plan_id": "target-plan",
                "target_provider_plan_id": "rp_target-plan",
            }
        },
    )

    async def complete(payment_id: str):
        service = WebhookService(
            webhooks=SimpleNamespace(session=_Session(store, payment_id)),
            subscriptions=SimpleNamespace(),  # type: ignore[arg-type]
            plans=SimpleNamespace(),  # type: ignore[arg-type]
            audit=SimpleNamespace(),  # type: ignore[arg-type]
            payment_service=SimpleNamespace(),  # type: ignore[arg-type]
            invoice_service=SimpleNamespace(),  # type: ignore[arg-type]
            lifecycle_coordinator=coordinator,  # type: ignore[arg-type]
        )
        return await service._complete_captured_upgrade(  # type: ignore[attr-defined]
            subscription,
            payment_id=payment_id,
            amount_paisa=1_000,
            currency="INR",
            payment_link_key=payment_link_key,
        )

    results = await asyncio.gather(complete("capture-A"), complete("capture-B"))

    assert sum(isinstance(result, Success) for result in results) == 1
    assert sum(isinstance(result, Failure) for result in results) == 1
    assert coordinator.captured_payment in {"capture-A", "capture-B"}
    assert len(coordinator.dependencies) == 1


async def _capture_completion_fixture(
    provider: InMemoryBillingProvider,
) -> tuple[SubscriptionLifecycleCoordinator, InMemoryLifecyclePersistence]:
    persistence = InMemoryLifecyclePersistence(
        {
            "sub-capture-pair": LifecycleRecord(
                snapshot=SubscriptionSnapshot(
                    id="sub-capture-pair",
                    user_id="user-1",
                    plan_id=PLAN_LOCAL,
                    state=ActiveState(),
                    version=1,
                ),
                provider_subscription_id="sub_memory_1",
                provider_plan_id="rp_current",
                desired_provider_plan_id="rp_current",
            )
        }
    )
    link = CreatePaymentLinkOperation(
        amount=1_000,
        currency="INR",
        description="upgrade",
        correlation_id="capture-pair-link",
        notes={"subscription_id": "sub-capture-pair"},
    )
    persistence.intents["capture-pair-link"] = ProviderOperationIntent(
        key="capture-pair-link",
        subscription_id="sub-capture-pair",
        operation=link,
        status=IntentStatus.SUCCEEDED,
        result=ProviderSuccess(
            operation=ProviderOperationKind.CREATE_PAYMENT_LINK,
            correlation_id=link.correlation_id,
            value=ProviderPaymentLink(
                provider_payment_link_id="plink-capture-pair",
                short_url="https://example.test/pay/capture-pair",
            ),
        ),
    )
    await provider.execute(
        CreateSubscriptionOperation(
            plan_id="rp_current",
            customer_id="cust-capture-pair",
            total_count=0,
            quantity=1,
            customer_notify=True,
            correlation_id="seed-pair",
        )
    )
    return SubscriptionLifecycleCoordinator(persistence, provider), persistence


@pytest.mark.asyncio
async def test_coordinator_capture_pair_claim_allows_one_distinct_payment_id() -> None:
    class _GatedProvider(InMemoryBillingProvider):
        def __init__(self) -> None:
            super().__init__()
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.plan_changes = 0

        async def execute(self, operation: Any):  # type: ignore[no-untyped-def]
            if operation.kind is ProviderOperationKind.CHANGE_SUBSCRIPTION_PLAN:
                self.plan_changes += 1
                self.started.set()
                await self.release.wait()
            return await super().execute(operation)

    provider = _GatedProvider()
    coordinator, persistence = await _capture_completion_fixture(provider)

    async def complete(payment_id: str):
        return await coordinator.complete_captured_upgrade(
            CapturedUpgrade(
                subscription_id="sub-capture-pair",
                payment_link_key="capture-pair-link",
                payment_id=payment_id,
                target_plan_id="plan-target",
                target_provider_plan_id="rp_target",
                amount_paisa=1_000,
                currency="INR",
            )
        )

    first = asyncio.create_task(complete("capture-A"))
    await provider.started.wait()
    second = asyncio.create_task(complete("capture-B"))
    await asyncio.sleep(0)
    provider.release.set()
    results = await asyncio.gather(first, second)

    assert sum(isinstance(result, Success) for result in results) == 1
    assert sum(isinstance(result, Failure) for result in results) == 1
    assert provider.plan_changes == 1
    assert persistence.capture_pairs == {"capture-pair-link": "capture-A"}


@pytest.mark.asyncio
async def test_coordinator_capture_pair_survives_crash_before_remote_outcome() -> None:
    class _CrashAfterPlanProvider(InMemoryBillingProvider):
        def __init__(self) -> None:
            super().__init__()
            self.plan_changes = 0
            self.crashed = False

        async def execute(self, operation: Any):  # type: ignore[no-untyped-def]
            if operation.kind is ProviderOperationKind.CHANGE_SUBSCRIPTION_PLAN:
                self.plan_changes += 1
                result = await super().execute(operation)
                if not self.crashed:
                    self.crashed = True
                    message = "worker crashed after capture pair before ledger outcome"
                    raise RuntimeError(message)
                return result
            return await super().execute(operation)

    provider = _CrashAfterPlanProvider()
    coordinator, persistence = await _capture_completion_fixture(provider)
    dependency = CapturedUpgrade(
        subscription_id="sub-capture-pair",
        payment_link_key="capture-pair-link",
        payment_id="capture-A",
        target_plan_id="plan-target",
        target_provider_plan_id="rp_target",
        amount_paisa=1_000,
        currency="INR",
    )

    with pytest.raises(RuntimeError, match="capture pair"):
        await coordinator.complete_captured_upgrade(dependency)
    recovered = await coordinator.complete_captured_upgrade(dependency)

    assert isinstance(recovered, Success)
    assert provider.plan_changes == 1
    assert persistence.capture_pairs == {"capture-pair-link": "capture-A"}


@pytest.mark.asyncio
async def test_in_memory_capture_claim_replay_returns_false_without_reclaiming() -> None:
    coordinator, persistence = await _capture_completion_fixture(InMemoryBillingProvider())
    del coordinator

    first = await persistence.claim_capture_payment(
        payment_link_key="capture-pair-link",
        subscription_id="sub-capture-pair",
        payment_id="capture-A",
    )
    replay = await persistence.claim_capture_payment(
        payment_link_key="capture-pair-link",
        subscription_id="sub-capture-pair",
        payment_id="capture-A",
    )
    conflict = await persistence.claim_capture_payment(
        payment_link_key="capture-pair-link",
        subscription_id="sub-capture-pair",
        payment_id="capture-B",
    )
    invalid = await InMemoryLifecyclePersistence().claim_capture_payment(
        payment_link_key="missing-link",
        subscription_id="sub-capture-pair",
        payment_id="capture-A",
    )

    assert first == Success(True)
    assert replay == Success(False)
    assert isinstance(conflict, Failure)
    assert conflict.failure().details["manual_review"] is True
    assert isinstance(invalid, Failure)
    assert invalid.failure().details["manual_review"] is True


@pytest.mark.asyncio
async def test_sql_capture_claim_uses_null_only_cas_and_same_id_replay() -> None:
    subscription_id = str(uuid4())

    class _Result:
        def __init__(self, *, rowcount: int, row: object | None = None) -> None:
            self.rowcount = rowcount
            self.row = row

        def scalar_one_or_none(self) -> object | None:
            return self.row

    class _Session:
        def __init__(self, *, rowcount: int, row: object | None = None) -> None:
            self.rowcount = rowcount
            self.row = row
            self.statements: list[object] = []

        async def execute(self, statement: object) -> _Result:
            self.statements.append(statement)
            if len(self.statements) == 1:
                return _Result(rowcount=self.rowcount)
            return _Result(rowcount=0, row=self.row)

        async def commit(self) -> None:
            return None

        async def rollback(self) -> None:
            return None

    first_session = _Session(rowcount=1)
    first = await SqlAlchemyLifecyclePersistence(first_session).claim_capture_payment(
        payment_link_key="capture-sql-link",
        subscription_id=subscription_id,
        payment_id="capture-A",
    )
    sql = str(first_session.statements[0].compile(dialect=postgresql.dialect())).upper()
    replay_row = SimpleNamespace(
        subscription_id=subscription_id,
        operation_kind="create_payment_link",
        state=ProviderOperationState.SUCCEEDED.value,
        observation_data={"captured_payment_id": "capture-A"},
    )
    replay_session = _Session(rowcount=0, row=replay_row)
    replay = await SqlAlchemyLifecyclePersistence(replay_session).claim_capture_payment(
        payment_link_key="capture-sql-link",
        subscription_id=subscription_id,
        payment_id="capture-A",
    )

    assert first == Success(True)
    assert replay == Success(False)
    assert "IS NULL" in sql
    assert " OR " not in sql
    assert len(replay_session.statements) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row", "payment_id"),
    [
        (
            SimpleNamespace(
                subscription_id="sub-sql",
                operation_kind="create_payment_link",
                state=ProviderOperationState.SUCCEEDED.value,
                observation_data={"captured_payment_id": "capture-A"},
            ),
            "capture-B",
        ),
        (
            SimpleNamespace(
                subscription_id="sub-sql",
                operation_kind="change_subscription_plan",
                state=ProviderOperationState.SUCCEEDED.value,
                observation_data={},
            ),
            "capture-A",
        ),
    ],
)
async def test_sql_capture_claim_rejects_conflict_or_invalid_link_as_manual_review(
    row: object, payment_id: str
) -> None:
    class _Result:
        rowcount = 0

        def scalar_one_or_none(self) -> object:
            return row

    class _Session:
        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, statement: object) -> _Result:
            del statement
            self.calls += 1
            return _Result()

        async def commit(self) -> None:
            return None

        async def rollback(self) -> None:
            return None

    session = _Session()
    result = await SqlAlchemyLifecyclePersistence(session).claim_capture_payment(
        payment_link_key="capture-sql-link",
        subscription_id="sub-sql",
        payment_id=payment_id,
    )

    assert isinstance(result, Failure)
    assert result.failure().details["manual_review"] is True
    assert session.calls == 2
