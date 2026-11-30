"""Unit tests for CreditService."""

from __future__ import annotations

import asyncio
import sys
import types
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

# ---------------------------------------------------------------------------
# Shim: prevent circular imports by stubbing problematic modules first
# ---------------------------------------------------------------------------
_PKG = "app.features"
if _PKG not in sys.modules:
    _project_root = Path(__file__).resolve().parents[5]
    _pkg_mod = types.ModuleType(_PKG)
    _pkg_mod.__path__ = [str(_project_root / "apps/api/src/app" / "features")]
    _pkg_mod.__package__ = _PKG
    sys.modules[_PKG] = _pkg_mod

_SRC_ROOT = Path(__file__).resolve().parents[5] / "apps/api/src"


def _install_stub(module_name: str) -> None:
    """Stub a module without breaking later submodule imports.

    A MagicMock parent has no ``__path__``, so any later
    ``from parent.child import ...`` dies with "'parent' is not a package" —
    which poisoned the whole suite the moment collection order changed (the
    2026-11-27 mirroring made billing collect first instead of ai). Package
    parents get a path shim: submodules import real code, the package
    ``__init__`` never executes, and the circular chain stays broken. Leaf
    modules get a plain MagicMock.
    """
    if module_name in sys.modules:
        return
    pkg_dir = _SRC_ROOT / module_name.replace(".", "/")
    if pkg_dir.is_dir():
        pkg = types.ModuleType(module_name)
        pkg.__path__ = [str(pkg_dir)]
        pkg.__package__ = module_name
        sys.modules[module_name] = pkg
    else:
        sys.modules[module_name] = MagicMock()


_STUBBED_MODULES = (
    "app.platform.broker.celery_producer",
    "app.features.crawler.adapters.outbound.crawl4ai.connection",
    "app.platform.http.client",
    "app.platform.db.mongodb",
    "app.platform.db.neo4j",
    "app.platform.db.postgres",
    "app.platform.db.redis",
    "app.platform.search.tavily",
    "app.utils.cache",
)
# Pre-stub state, restored right after this module's own imports complete so
# nothing leaks into test modules collected after this one.
_SAVED_STUB_STATE: dict[str, object] = {}
for _mod in _STUBBED_MODULES:
    _SAVED_STUB_STATE[_mod] = sys.modules.get(_mod)
    _install_stub(_mod)

import pytest
from returns.result import Failure, Success

from app.features.billing.credits.dto import (
    CreditBalanceResponse,
    CreditConsumptionResult,
    CreditGrantDTO,
    CreditGrantResponse,
    CreditHistoryResponse,
)
from app.features.billing.credits.models import CreditStatus, CreditType, UserCredit
from app.features.billing.credits.service import CreditService

for _mod, _original in _SAVED_STUB_STATE.items():
    if _original is None:
        sys.modules.pop(_mod, None)
    else:
        sys.modules[_mod] = _original
del _SAVED_STUB_STATE

if TYPE_CHECKING:
    from app.features.audit.public import RecordAuditEntryInput


def _make_credit(
    *,
    remaining_balance: int = 500,
    credit_amount: int = 500,
    status: str = CreditStatus.ACTIVE.value,
    valid_until: datetime | None = None,
    credit_type: str = CreditType.PLAN_CREDIT.value,
) -> UserCredit:
    credit = MagicMock(spec=UserCredit)
    credit.id = uuid4()
    credit.user_id = "user-123"
    credit.credit_type = credit_type
    credit.credit_amount = credit_amount
    credit.remaining_balance = remaining_balance
    credit.valid_from = datetime.now(tz=UTC)
    credit.valid_until = valid_until
    credit.status = status
    credit.metadata_ = {}
    credit.created_at = datetime.now(tz=UTC)
    credit.consumed_at = None
    return credit


def _run(coro):
    """Run an async coroutine synchronously for test convenience."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class RecordingAudit:
    """Audit recorder test double that keeps every recorded entry."""

    def __init__(self) -> None:
        self.entries: list[RecordAuditEntryInput] = []

    async def record(self, entry: RecordAuditEntryInput):
        self.entries.append(entry)
        return Success(entry)


class RecordingCreditRepo:
    """Credit repo test double: scripted availability, records balance updates."""

    def __init__(self, available: list[UserCredit]) -> None:
        self._available = available
        self.balance_updates: list[UserCredit] = []

    async def find_available_for_consumption(self, user_id: str):
        return Success(list(self._available))

    async def update_balance(
        self,
        credit: UserCredit,
        *,
        new_remaining_balance: int,
        new_status: CreditStatus | None = None,
        consumed_at: datetime | None = None,
    ):
        self.balance_updates.append(credit)
        updated = _make_credit(
            remaining_balance=new_remaining_balance,
            credit_amount=credit.credit_amount,
        )
        if new_status is not None:
            updated.status = new_status.value
        return Success(updated)


class TestGrantCredit:
    """12.1 - Grant operations."""

    def test_grant_credit_valid_data(self):
        """grant_credit with valid data returns CreditGrantResponse."""
        svc = CreditService(
            session=AsyncMock(),
            credit_repo=AsyncMock(),
            consumptions=AsyncMock(),
            audit=AsyncMock(),
        )
        credit = _make_credit()
        svc.credit_repo.create = AsyncMock(return_value=Success(credit))

        dto = CreditGrantDTO(
            credit_type=CreditType.PLAN_CREDIT.value,
            credit_amount=500,
        )

        result = _run(svc.grant_credit("user-123", dto))
        response = result.unwrap()

        assert isinstance(response, CreditGrantResponse)
        assert response.credit_amount == 500
        assert response.remaining_balance == 500
        assert response.user_id == "user-123"

    def test_grant_credit_admin_grant_missing_metadata(self):
        """ADMIN_GRANT without admin_user_id in metadata raises ValidationException."""
        from app.utils.exceptions import ValidationException

        with pytest.raises(ValidationException):
            CreditGrantDTO(
                credit_type=CreditType.ADMIN_GRANT.value,
                credit_amount=500,
                metadata_={},
            )

    def test_grant_credit_amount_zero(self):
        """credit_amount=0 raises ValidationError (DTO field constraint ge=1)."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            CreditGrantDTO(
                credit_type=CreditType.PROMOTIONAL.value,
                credit_amount=0,
            )

    def test_grant_credit_creates_audit_log(self):
        """grant_credit creates an audit log entry."""
        audit = RecordingAudit()
        svc = CreditService(
            session=AsyncMock(),
            credit_repo=AsyncMock(),
            consumptions=AsyncMock(),
            audit=audit,
        )
        credit = _make_credit()
        svc.credit_repo.create = AsyncMock(return_value=Success(credit))

        dto = CreditGrantDTO(
            credit_type=CreditType.PLAN_CREDIT.value,
            credit_amount=500,
        )

        _run(svc.grant_credit("user-123", dto))

        assert len(audit.entries) == 1
        audit_entry = audit.entries[0]
        assert audit_entry.entity_type == "user_credit"
        assert audit_entry.action == "credit.granted"
        assert audit_entry.user_id == "user-123"
        assert audit_entry.changes["credit_amount"] == 500


class TestConsumeCredits:
    """12.2 - Consumption operations."""

    def test_consume_full_coverage(self):
        """Credit covers entire invoice, cash_due=0."""
        svc = CreditService(
            session=AsyncMock(),
            credit_repo=AsyncMock(),
            consumptions=AsyncMock(),
            audit=AsyncMock(),
        )

        credit = _make_credit(remaining_balance=1000, credit_amount=1000)
        svc.credit_repo.find_available_for_consumption = AsyncMock(return_value=Success([credit]))
        updated_credit = _make_credit(remaining_balance=0)
        updated_credit.status = CreditStatus.CONSUMED.value
        svc.credit_repo.update_balance = AsyncMock(return_value=Success(updated_credit))
        svc.consumptions.create = AsyncMock(return_value=Success(MagicMock()))

        result = _run(
            svc.consume_credits(
                "user-123",
                invoice_id=uuid4(),
                invoice_gross_total=Decimal("10.00"),
                session=AsyncMock(),
            )
        )
        consumption = result.unwrap()

        assert isinstance(consumption, CreditConsumptionResult)
        assert consumption.credit_applied == 1000
        assert consumption.cash_due == 0
        assert consumption.invoice_paid_in_full is True

    def test_consume_partial_coverage(self):
        """Credit covers part of invoice."""
        svc = CreditService(
            session=AsyncMock(),
            credit_repo=AsyncMock(),
            consumptions=AsyncMock(),
            audit=AsyncMock(),
        )

        credit = _make_credit(remaining_balance=300, credit_amount=500)
        svc.credit_repo.find_available_for_consumption = AsyncMock(return_value=Success([credit]))
        updated_credit = _make_credit(remaining_balance=0, credit_amount=500)
        updated_credit.status = CreditStatus.CONSUMED.value
        svc.credit_repo.update_balance = AsyncMock(return_value=Success(updated_credit))
        svc.consumptions.create = AsyncMock(return_value=Success(MagicMock()))

        result = _run(
            svc.consume_credits(
                "user-123",
                invoice_id=uuid4(),
                invoice_gross_total=Decimal("10.00"),
                session=AsyncMock(),
            )
        )
        consumption = result.unwrap()

        assert consumption.credit_applied == 300
        assert consumption.cash_due == 700
        assert consumption.invoice_paid_in_full is False

    def test_consume_no_credits_available(self):
        """No credits available, all cash due."""
        svc = CreditService(
            session=AsyncMock(),
            credit_repo=AsyncMock(),
            consumptions=AsyncMock(),
            audit=AsyncMock(),
        )

        svc.credit_repo.find_available_for_consumption = AsyncMock(return_value=Success([]))

        result = _run(
            svc.consume_credits(
                "user-123",
                invoice_id=uuid4(),
                invoice_gross_total=Decimal("10.00"),
                session=AsyncMock(),
            )
        )
        consumption = result.unwrap()

        assert consumption.credit_applied == 0
        assert consumption.cash_due == 1000
        assert consumption.invoice_paid_in_full is False
        assert consumption.credits_consumed == []

    def test_consume_respects_order_soonest_expiring(self):
        """Credits consumed in soonest-expiring-first order."""
        now = datetime.now(tz=UTC)
        credit_soon = _make_credit(
            remaining_balance=200,
            valid_until=now + timedelta(days=5),
        )
        credit_later = _make_credit(
            remaining_balance=200,
            valid_until=now + timedelta(days=30),
        )
        credit_no_expiry = _make_credit(
            remaining_balance=200,
            valid_until=None,
        )
        # Order as the repo would return them (soonest first, no-expiry last)
        repo = RecordingCreditRepo([credit_soon, credit_later, credit_no_expiry])
        svc = CreditService(
            session=AsyncMock(),
            credit_repo=repo,
            consumptions=AsyncMock(),
            audit=RecordingAudit(),
        )

        result = _run(
            svc.consume_credits(
                "user-123",
                invoice_id=uuid4(),
                invoice_gross_total=Decimal("3.00"),
                session=AsyncMock(),
            )
        )
        consumption = result.unwrap()

        # 3 credits at 200 each, invoice is 300 paisa → first 2 consumed, third untouched
        assert consumption.credit_applied == 300
        assert consumption.cash_due == 0

        # The recorded balance updates start with the soonest-expiring credit;
        # the no-expiry credit was never touched.
        assert repo.balance_updates == [credit_soon, credit_later]

    def test_consume_creates_audit_log(self):
        """consume_credits creates an audit log entry."""
        audit = RecordingAudit()
        svc = CreditService(
            session=AsyncMock(),
            credit_repo=AsyncMock(),
            consumptions=AsyncMock(),
            audit=audit,
        )

        credit = _make_credit(remaining_balance=500, credit_amount=500)
        svc.credit_repo.find_available_for_consumption = AsyncMock(return_value=Success([credit]))
        updated_credit = _make_credit(remaining_balance=0)
        updated_credit.status = CreditStatus.CONSUMED.value
        svc.credit_repo.update_balance = AsyncMock(return_value=Success(updated_credit))
        svc.consumptions.create = AsyncMock(return_value=Success(MagicMock()))

        invoice_id = uuid4()
        _run(
            svc.consume_credits(
                "user-123",
                invoice_id=invoice_id,
                invoice_gross_total=Decimal("5.00"),
                session=AsyncMock(),
            )
        )

        assert len(audit.entries) == 1
        audit_entry = audit.entries[0]
        assert audit_entry.action == "credit.consumed"
        assert audit_entry.changes["invoice_id"] == str(invoice_id)


class TestCreditBalance:
    """12.3 - Balance."""

    def test_get_credit_balance_returns_paisa_and_rupees(self):
        """get_credit_balance returns total_balance in paisa and rupees."""
        svc = CreditService(
            session=AsyncMock(),
            credit_repo=AsyncMock(),
            consumptions=AsyncMock(),
            audit=AsyncMock(),
        )
        svc.credit_repo.get_active_balance = AsyncMock(return_value=Success(5000))

        result = _run(svc.get_credit_balance("user-123"))
        response = result.unwrap()

        assert isinstance(response, CreditBalanceResponse)
        assert response.total_balance == 5000
        assert response.total_balance_rupees == pytest.approx(50.0)


class TestCreditHistory:
    """12.4 - History."""

    def test_get_credit_history_with_pagination(self):
        """get_credit_history returns credits and consumptions with pagination."""
        svc = CreditService(
            session=AsyncMock(),
            credit_repo=AsyncMock(),
            consumptions=AsyncMock(),
            audit=AsyncMock(),
        )

        credit = _make_credit()
        svc.credit_repo.find_by_user = AsyncMock(return_value=Success(([credit], 1)))

        consumption = MagicMock()
        consumption.id = uuid4()
        consumption.credit_id = uuid4()
        consumption.consumed_amount = 200
        consumption.invoice_id = None
        consumption.razorpay_payment_id = None
        consumption.created_at = datetime.now(tz=UTC)
        svc.consumptions.find_by_user = AsyncMock(return_value=Success(([consumption], 1)))

        result = _run(svc.get_credit_history("user-123", limit=10, offset=0))
        response = result.unwrap()

        assert isinstance(response, CreditHistoryResponse)
        assert len(response.credits) == 1
        assert len(response.consumptions) == 1
        assert response.total == 2
        assert response.limit == 10
        assert response.offset == 0


class TestFailurePaths:
    """Failure-branch coverage for the money path (audit Result-economics item).

    Each reachable Failure branch of the Result-returning service methods gets
    at least one test: validation rejections, repository passthroughs, and the
    audit-collaborator mapping. Fakes fail by construction, never by patching
    internals.
    """

    def _service(self, credit_repo=None, consumptions=None, audit=None):
        return CreditService(
            session=AsyncMock(),
            credit_repo=credit_repo or AsyncMock(),
            consumptions=consumptions or AsyncMock(),
            audit=audit or AsyncMock(),
        )

    @pytest.mark.parametrize("amount", [0, -5])
    def test_grant_rejects_non_positive_amount(self, amount):
        """Defense-in-depth: the DTO forbids non-positive amounts (ge=1), so this
        branch is reachable only via an unvalidated construction."""
        from app.features.billing.credits.exceptions import CreditAmountError

        svc = self._service()
        dto = CreditGrantDTO.model_construct(
            credit_type=CreditType.PLAN_CREDIT.value, credit_amount=amount
        )
        result = _run(svc.grant_credit("user-123", dto))
        assert isinstance(result, Failure)
        assert isinstance(result.failure(), CreditAmountError)

    def test_grant_rejects_admin_grant_without_admin_metadata(self):
        from app.features.billing.credits.exceptions import CreditMetadataError

        svc = self._service()
        result = _run(
            svc.grant_credit(
                "user-123",
                CreditGrantDTO(credit_type=CreditType.ADMIN_GRANT.value, credit_amount=500),
            )
        )
        assert isinstance(result, Failure)
        assert isinstance(result.failure(), CreditMetadataError)

    def test_grant_passthrough_repo_create_failure(self):
        repo_failure = Failure(Exception("db down"))
        svc = self._service()
        svc.credit_repo.create = AsyncMock(return_value=repo_failure)

        result = _run(
            svc.grant_credit(
                "user-123",
                CreditGrantDTO(credit_type=CreditType.PLAN_CREDIT.value, credit_amount=500),
            )
        )
        assert result is repo_failure

    def test_grant_maps_audit_failure_to_collaborator_error(self):
        from app.features.billing.credits.exceptions import (
            CreditCollaboratorError,
            CreditInfrastructureError,
        )

        class FailingAudit:
            async def record(self, entry):
                return Failure(
                    CreditInfrastructureError(
                        message="audit down", details={}, source="credit_service_test"
                    )
                )

        credit = _make_credit()
        repo = AsyncMock()
        repo.create = AsyncMock(return_value=Success(credit))
        svc = self._service(credit_repo=repo, audit=FailingAudit())

        result = _run(
            svc.grant_credit(
                "user-123",
                CreditGrantDTO(credit_type=CreditType.PLAN_CREDIT.value, credit_amount=500),
            )
        )
        assert isinstance(result, Failure)
        assert isinstance(result.failure(), CreditCollaboratorError)

    def test_balance_passthrough_repo_failure(self):
        repo_failure = Failure(Exception("db down"))
        svc = self._service()
        svc.credit_repo.get_active_balance = AsyncMock(return_value=repo_failure)

        assert _run(svc.get_credit_balance("user-123")) is repo_failure

    def test_consume_rejects_fractional_paisa_invoice_total(self):
        from decimal import Decimal

        from app.features.billing.credits.exceptions import CreditValidationError

        svc = self._service()
        result = _run(
            svc.consume_credits(
                "user-123",
                invoice_id=uuid4(),
                invoice_gross_total=Decimal("10.005"),
                session=AsyncMock(),
            )
        )
        assert isinstance(result, Failure)
        assert isinstance(result.failure(), CreditValidationError)

    def test_consume_passthrough_availability_failure(self):
        repo_failure = Failure(Exception("db down"))
        svc = self._service()
        svc.credit_repo.find_available_for_consumption = AsyncMock(return_value=repo_failure)

        from decimal import Decimal

        result = _run(
            svc.consume_credits(
                "user-123",
                invoice_id=uuid4(),
                invoice_gross_total=Decimal("10.00"),
                session=AsyncMock(),
            )
        )
        assert result is repo_failure

    def test_expire_passthrough_repo_failure(self):
        repo_failure = Failure(Exception("db down"))
        svc = self._service()
        svc.credit_repo.expire_credits_past_date = AsyncMock(return_value=repo_failure)

        assert _run(svc.expire_credits()) is repo_failure

    def test_expire_maps_audit_failure_to_collaborator_error(self):
        from app.features.billing.credits.exceptions import (
            CreditCollaboratorError,
            CreditInfrastructureError,
        )

        class FailingAudit:
            async def record(self, entry):
                return Failure(
                    CreditInfrastructureError(
                        message="audit down", details={}, source="credit_service_test"
                    )
                )

        repo = AsyncMock()
        repo.expire_credits_past_date = AsyncMock(return_value=Success([_make_credit()]))
        svc = self._service(credit_repo=repo, audit=FailingAudit())

        result = _run(svc.expire_credits())
        assert isinstance(result, Failure)
        assert isinstance(result.failure(), CreditCollaboratorError)

    @pytest.mark.parametrize(
        ("kwargs", "missing"),
        [
            ({}, "operation key"),
            ({"operation_key": "op-1"}, "plan currency"),
        ],
    )
    def test_downgrade_requires_metadata_anchors(self, kwargs, missing):
        from app.features.billing.credits.exceptions import CreditMetadataError

        svc = self._service()
        result = _run(
            svc.grant_credit_on_downgrade(
                "user-123",
                subscription_id=uuid4(),
                proration_amount_paisa=100,
                billing_cycle_end=datetime.now(tz=UTC),
                **kwargs,
            )
        )
        assert isinstance(result, Failure)
        assert isinstance(result.failure(), CreditMetadataError)
        assert missing in result.failure().message
