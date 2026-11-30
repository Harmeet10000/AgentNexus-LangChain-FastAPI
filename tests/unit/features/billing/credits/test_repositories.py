"""Unit tests for CreditRepository and ConsumptionRepository."""

from __future__ import annotations

import sys
import types
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock
from uuid import uuid4

# Shim to avoid circular imports
_PKG = "app.features"
if _PKG not in sys.modules:
    _project_root = Path(__file__).resolve().parents[5]
    _pkg_mod = types.ModuleType(_PKG)
    _pkg_mod.__path__ = [str(_project_root / "apps/api/src/app" / "features")]
    _pkg_mod.__package__ = _PKG
    sys.modules[_PKG] = _pkg_mod

_SRC_ROOT = Path(__file__).resolve().parents[5] / "apps/api/src"


def _install_stub(module_name: str) -> None:
    """Stub without breaking later submodule imports — see test_credit_service.py."""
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
_SAVED_STUB_STATE: dict[str, object] = {}
for _mod in _STUBBED_MODULES:
    _SAVED_STUB_STATE[_mod] = sys.modules.get(_mod)
    _install_stub(_mod)

from returns.result import Failure, Success

from app.features.billing.credits.models import CreditStatus
from app.features.billing.credits.repository import (
    ConsumptionRepository,
    CreditRepository,
)

for _mod, _original in _SAVED_STUB_STATE.items():
    if _original is None:
        sys.modules.pop(_mod, None)
    else:
        sys.modules[_mod] = _original
del _SAVED_STUB_STATE

if TYPE_CHECKING:
    from sqlalchemy import ClauseElement


class _ScriptedResult:
    """Minimal execute() result stub exposing only the accessors repos use."""

    def __init__(self, *, scalar=None, one_or_none=None, rows=()) -> None:
        self._scalar = scalar
        self._one_or_none = one_or_none
        self._rows = list(rows)

    def scalar_one(self):
        return self._scalar

    def scalar_one_or_none(self):
        return self._one_or_none

    def scalars(self):
        return self

    def all(self):
        return self._rows


class RecordingSession:
    """Async-session test double: records writes and every executed statement."""

    def __init__(self, results: list[_ScriptedResult] | None = None) -> None:
        self.added: list[object] = []
        self.flushes = 0
        self.executed: list[ClauseElement] = []
        self._results = list(results) if results else []

    def add(self, obj: object) -> None:
        self.added.append(obj)

    async def flush(self) -> None:
        self.flushes += 1

    async def execute(self, statement: ClauseElement, *_args: object, **_kwargs: object):
        self.executed.append(statement)
        if self._results:
            return self._results.pop(0)
        return _ScriptedResult()


def _compile_statement(statement: ClauseElement):
    """Compile a captured statement so tests can assert real SQL construction."""
    return statement.compile()


def _make_row(**overrides):
    """Create a mock ORM row with credit-like attributes."""
    row = MagicMock()
    row.id = overrides.get("id", uuid4())
    row.user_id = overrides.get("user_id", "user-1")
    row.credit_type = overrides.get("credit_type", "plan_credit")
    row.credit_amount = overrides.get("credit_amount", 1000)
    row.remaining_balance = overrides.get("remaining_balance", 1000)
    row.status = overrides.get("status", CreditStatus.ACTIVE.value)
    row.valid_from = overrides.get("valid_from", datetime.now(tz=UTC))
    row.valid_until = overrides.get("valid_until")
    row.consumed_at = overrides.get("consumed_at")
    row.metadata_ = overrides.get("metadata_", {})
    row.created_at = overrides.get("created_at", datetime.now(tz=UTC))
    return row


def _run(coro):
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class TestCreditRepository:
    """12.5 - CreditRepository CRUD."""

    def test_create_adds_and_flushes(self):
        session = RecordingSession()
        repo = CreditRepository(session)
        credit = _make_row()

        result = _run(repo.create(credit))

        assert isinstance(result, Success)
        assert result.unwrap() is credit
        assert session.added == [credit]
        assert session.flushes == 1

    def test_find_by_id_statement_locks_row_and_filters_by_id(self):
        session = RecordingSession(results=[_ScriptedResult(one_or_none=None)])
        repo = CreditRepository(session)
        credit_id = uuid4()

        result = _run(repo.find_by_id(credit_id))

        assert isinstance(result, Success)
        assert result.unwrap() is None
        compiled = _compile_statement(session.executed[0])
        sql = str(compiled)
        assert "FROM user_credits" in sql
        assert "FOR UPDATE" in sql
        assert compiled.params == {"id_1": credit_id}

    def test_get_active_balance_statement_sums_active_unexpired(self):
        session = RecordingSession(results=[_ScriptedResult(scalar=5000)])
        repo = CreditRepository(session)

        result = _run(repo.get_active_balance("user-1"))

        assert isinstance(result, Success)
        assert result.unwrap() == 5000
        compiled = _compile_statement(session.executed[0])
        sql = str(compiled)
        assert "coalesce(sum(user_credits.remaining_balance)" in sql
        assert "user_credits.deleted_at IS NULL" in sql
        assert compiled.params["user_id_1"] == "user-1"
        assert compiled.params["status_1"] == CreditStatus.ACTIVE.value

    def test_find_available_for_consumption_filters_active(self):
        session = RecordingSession(results=[_ScriptedResult(rows=[])])
        repo = CreditRepository(session)

        result = _run(repo.find_available_for_consumption("user-1"))

        assert isinstance(result, Success)
        assert result.unwrap() == []
        compiled = _compile_statement(session.executed[0])
        sql = str(compiled)
        assert "FROM user_credits" in sql
        assert "user_credits.status = :status_1" in sql
        assert "user_credits.deleted_at IS NULL" in sql
        assert "user_credits.valid_until ASC NULLS LAST" in sql
        assert "FOR UPDATE" in sql
        assert compiled.params["user_id_1"] == "user-1"
        assert compiled.params["status_1"] == CreditStatus.ACTIVE.value

    def test_expire_credits_past_date_returns_empty_when_none(self):
        session = RecordingSession(results=[_ScriptedResult(rows=[])])
        repo = CreditRepository(session)
        cutoff = datetime.now(tz=UTC)

        result = _run(repo.expire_credits_past_date(cutoff))

        assert isinstance(result, Success)
        assert result.unwrap() == []
        # Nothing to expire: only the SELECT ran, no bulk UPDATE followed.
        assert len(session.executed) == 1
        compiled = _compile_statement(session.executed[0])
        sql = str(compiled)
        assert "user_credits.valid_until IS NOT NULL" in sql
        assert "user_credits.valid_until < :valid_until_1" in sql
        assert compiled.params["status_1"] == CreditStatus.ACTIVE.value
        assert compiled.params["valid_until_1"] == cutoff


class TestConsumptionRepository:
    """12.5 - ConsumptionRepository CRUD."""

    def test_create_adds_and_flushes(self):
        session = RecordingSession()
        repo = ConsumptionRepository(session)
        consumption = MagicMock()
        consumption.credit_id = uuid4()
        consumption.user_id = "user-1"

        result = _run(repo.create(consumption))

        assert isinstance(result, Success)
        assert session.added == [consumption]
        assert session.flushes == 1

    def test_get_total_consumed_sums_amount(self):
        session = RecordingSession(results=[_ScriptedResult(scalar=750)])
        repo = ConsumptionRepository(session)
        credit_id = uuid4()

        result = _run(repo.get_total_consumed(credit_id))

        assert isinstance(result, Success)
        assert result.unwrap() == 750
        compiled = _compile_statement(session.executed[0])
        assert "coalesce(sum(credit_consumptions.consumed_amount)" in str(compiled)
        assert compiled.params["credit_id_1"] == credit_id
        assert compiled.params["coalesce_2"] == 0  # empty-set floor

    def test_find_by_credit_id_returns_list(self):
        session = RecordingSession(results=[_ScriptedResult(rows=[])])
        repo = ConsumptionRepository(session)
        credit_id = uuid4()

        result = _run(repo.find_by_credit_id(credit_id))

        assert isinstance(result, Success)
        assert result.unwrap() == []
        compiled = _compile_statement(session.executed[0])
        sql = str(compiled)
        assert "FROM credit_consumptions" in sql
        assert "credit_consumptions.credit_id = :credit_id_1" in sql
        assert "credit_consumptions.created_at DESC" in sql
        assert compiled.params == {"credit_id_1": credit_id}

    def test_find_by_invoice_id_returns_record(self):
        session = RecordingSession(results=[_ScriptedResult(one_or_none=None)])
        repo = ConsumptionRepository(session)
        invoice_id = uuid4()

        result = _run(repo.find_by_invoice_id(invoice_id))

        assert isinstance(result, Success)
        assert result.unwrap() is None
        compiled = _compile_statement(session.executed[0])
        sql = str(compiled)
        assert "FROM credit_consumptions" in sql
        assert "credit_consumptions.invoice_id = :invoice_id_1" in sql
        assert compiled.params == {"invoice_id_1": invoice_id}


class TestCreditRepositoryCAS:
    """The compare-and-set guard must live in the executed SQL, not the prose.

    Replaces two `inspect.getsource` tests: compiled statements prove the CAS
    predicate reaches the database, and a scripted empty update proves a lost
    race maps to the typed conflict instead of overwriting a concurrent spend.
    """

    def test_update_balance_compiles_compare_and_set_guard(self):
        session = RecordingSession(results=[_ScriptedResult(one_or_none=None)])
        repo = CreditRepository(session)
        credit = _make_row(remaining_balance=500)

        _run(repo.update_balance(credit, new_remaining_balance=137))

        compiled = _compile_statement(session.executed[0])
        sql = str(compiled)
        # the CAS equality binds the PRE-update balance; the lower bound binds
        # the intended new one (SET and bound share the value -> shared bind)
        assert "user_credits.id = :id_1" in sql
        assert "user_credits.remaining_balance = :remaining_balance_1" in sql
        assert compiled.params["remaining_balance_1"] == 500
        assert compiled.params["remaining_balance_2"] == 137

    def test_update_balance_reports_conflict_when_cas_misses(self):
        session = RecordingSession(results=[_ScriptedResult(one_or_none=None)])
        repo = CreditRepository(session)
        credit = _make_row(remaining_balance=500)

        result = _run(repo.update_balance(credit, new_remaining_balance=137))

        assert isinstance(result, Failure)
        assert "Credit balance changed concurrently" in result.failure().message

    def test_update_credit_note_balance_compiles_compare_and_set_guard(self):
        session = RecordingSession(results=[_ScriptedResult(one_or_none=None)])
        repo = CreditRepository(session)
        note = MagicMock()
        note.id = uuid4()
        note.remaining_paisa = 300

        _run(repo.update_credit_note_balance(note, new_remaining_paisa=100))

        compiled = _compile_statement(session.executed[0])
        sql = str(compiled)
        assert "credit_notes.id = :id_1" in sql
        assert compiled.params["status"] == "available"
        assert "credit_notes.remaining_paisa = :remaining_paisa" in sql
        assert "credit_notes.remaining_paisa = :remaining_paisa_" in sql
