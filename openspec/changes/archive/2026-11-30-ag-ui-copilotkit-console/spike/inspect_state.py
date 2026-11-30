"""Inspect the stored interrupt with a second graph over the same saver."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING
from uuid import uuid4

from backend import build_graph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from langgraph.types import StateSnapshot


def describe(snapshot: StateSnapshot) -> dict[str, object]:
    configurable = snapshot.config.get("configurable", {})
    metadata = snapshot.metadata or {}
    return {
        "checkpoint_id": configurable.get("checkpoint_id"),
        "checkpoint_ns": configurable.get("checkpoint_ns"),
        "step": metadata.get("step"),
        "next": snapshot.next,
        "interrupt_ids": [item.id for item in snapshot.interrupts],
        "tasks": [
            {"name": task.name, "path": task.path, "interrupts": [i.id for i in task.interrupts]}
            for task in snapshot.tasks
        ],
    }


async def main() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": uuid4().hex}}
    graph = build_graph(saver)
    await graph.ainvoke({"phase": "start"}, config)
    before = describe(await graph.aget_state(config))

    fresh_graph = build_graph(saver)
    after = describe(await fresh_graph.aget_state(config))
    if before != after or not before["interrupt_ids"] or before["step"] is None:
        message = "Reopening the checkpoint did not recover the paused identity"
        raise RuntimeError(message)

    await fresh_graph.ainvoke(Command(resume={"approved": True}), config)
    final = await fresh_graph.aget_state(config)
    if final.interrupts or final.values.get("approved") is not True:
        message = "The recovered checkpoint did not resume successfully"
        raise RuntimeError(message)
    sys.stdout.write(json.dumps({"paused": before, "resumed": describe(final)}, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
