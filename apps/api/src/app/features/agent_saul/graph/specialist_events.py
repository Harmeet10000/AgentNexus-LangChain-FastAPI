"""Trace a nested specialist invocation and carry its identity into its model events."""

from collections.abc import Awaitable, Callable
from uuid import uuid4

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.runnables.config import (
    RunnableConfig,
    ensure_config,
    get_async_callback_manager_for_config,
)

SPECIALIST_START = "saul_specialist_start"
SPECIALIST_FINISH = "saul_specialist_finish"
SPECIALIST_ERROR = "saul_specialist_error"
SPECIALIST_RUN_ID = "saul_subagent_run_id"


async def invoke_specialist[T](name: str, invoke: Callable[[RunnableConfig], Awaitable[T]]) -> T:
    config = ensure_config()
    parent_id = get_async_callback_manager_for_config(config).parent_run_id
    if parent_id is None:
        return await invoke(RunnableConfig())

    invocation_id = str(uuid4())
    attribution = {"id": invocation_id, "parent": str(parent_id), "name": name}
    await adispatch_custom_event(SPECIALIST_START, attribution, config=config)
    try:
        result = await invoke(RunnableConfig(metadata={SPECIALIST_RUN_ID: invocation_id}))
    except Exception as exc:
        exc.add_note(f"specialist={name}, invocation={invocation_id}")
        await adispatch_custom_event(SPECIALIST_ERROR, attribution, config=config)
        raise
    await adispatch_custom_event(SPECIALIST_FINISH, attribution, config=config)
    return result
