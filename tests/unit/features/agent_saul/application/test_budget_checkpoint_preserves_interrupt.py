"""Budget bookkeeping must not consume a checkpoint's pending interrupt.

``aupdate_state`` applies a channel value as if a node ran, which drops the
``__interrupt__`` pending write. A reconnect then cannot resume the pause
shown to the reviewer. These tests pin the non-destructive write and the
stable interrupt identity across both pause and resume bookkeeping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.features.agent_saul.application.service import AgentSaulService
from app.features.agent_saul.domain.budget import BudgetLedger
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from typing import Any

    from langgraph.types import StateSnapshot


class _State(TypedDict, total=False):
    budget_ledger: BudgetLedger
    approved: bool


def _gateway(state: _State) -> _State:
    _ = interrupt({"type": "plan_approval", "message": "Approve the synthetic plan?"})
    return {"approved": True}


def _graph() -> Any:
    builder = StateGraph(_State)
    builder.add_node("gateway", _gateway)
    builder.add_edge(START, "gateway")
    builder.add_edge("gateway", END)
    return builder.compile(checkpointer=InMemorySaver())


def _service(graph: Any) -> AgentSaulService:
    service = AgentSaulService.__new__(AgentSaulService)
    service._graph = graph
    service._log = logger.bind(correlation_id="budget-checkpoint-test")
    return service


def _pending(snapshot: StateSnapshot) -> tuple[Any, ...]:
    pending: list[Any] = []
    for task in snapshot.tasks or ():
        raw = task.get("interrupts") if isinstance(task, dict) else getattr(task, "interrupts", ())
        if isinstance(raw, (list, tuple)):
            pending.extend(raw)
    return tuple(pending)


def _config() -> dict[str, Any]:
    return {"configurable": {"thread_id": "budget-checkpoint-thread"}}


async def test_budget_pause_keeps_the_pending_interrupt_and_stable_native_id() -> None:
    graph = _graph()
    config = _config()
    await graph.ainvoke({"budget_ledger": BudgetLedger()}, config)
    before = await graph.aget_state(config)
    (native_before,) = _pending(before)
    saved_before = await graph.checkpointer.aget_tuple(config)
    assert saved_before is not None
    writes_before = saved_before.pending_writes

    service = _service(graph)
    persisted = await service._persist_budget_pause(
        config=config, state_snapshot=before, thread_id=str(config["configurable"]["thread_id"])
    )
    assert persisted is True

    after = await graph.aget_state(config)
    (native_after,) = _pending(after)
    writes_after = (await graph.checkpointer.aget_tuple(config)).pending_writes
    assert writes_after == writes_before
    assert native_after.id == native_before.id
    assert after.metadata["step"] == before.metadata["step"]
    paused = after.values["budget_ledger"]
    assert isinstance(paused, BudgetLedger)
    assert paused.suspended is True
    assert paused.active_started_at is None

    resumed = await graph.ainvoke(Command(resume={native_after.id: {"action": "approve"}}), config)
    assert resumed["approved"] is True


async def test_budget_resume_keeps_the_pending_interrupt() -> None:
    graph = _graph()
    config = _config()
    await graph.ainvoke({"budget_ledger": BudgetLedger().pause()}, config)
    before = await graph.aget_state(config)
    (native_before,) = _pending(before)

    service = _service(graph)
    persisted = await service._persist_budget_resume(
        config=config, state_snapshot=before, thread_id=str(config["configurable"]["thread_id"])
    )
    assert persisted is True

    after = await graph.aget_state(config)
    (native_after,) = _pending(after)
    assert native_after.id == native_before.id
    active = after.values["budget_ledger"]
    assert isinstance(active, BudgetLedger)
    assert active.suspended is False
    assert active.active_started_at is not None

    resumed = await graph.ainvoke(Command(resume={native_after.id: {"action": "approve"}}), config)
    assert resumed["approved"] is True


async def test_budget_write_fails_closed_when_the_lease_is_lost() -> None:
    graph = _graph()
    config = _config()
    await graph.ainvoke({"budget_ledger": BudgetLedger().pause()}, config)
    snapshot = await graph.aget_state(config)

    service = _service(graph)
    persisted = await service._persist_budget_resume(
        config=config,
        state_snapshot=snapshot,
        thread_id=str(config["configurable"]["thread_id"]),
        lease_checker=lambda: False,
    )
    assert persisted is False
    after = await graph.aget_state(config)
    assert _pending(after)[0].id == _pending(snapshot)[0].id
