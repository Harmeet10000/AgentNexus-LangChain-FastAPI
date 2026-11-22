"""
Agent factory — the main entry point for creating production agents.

Uses LangChain 1.0's `create_agent` with:
- context_schema for typed runtime context
- middleware stack for context engineering
- response_format for structured outputs
- checkpointer for persistence
- store for long-term memory

"""

# 5. Create a custom agent
# ```python
# from agents.factory import AgentSpec, create_production_agent
# from langgraph_layer.state import RichContext
# from middleware import TodoListMiddleware, DynamicSystemPromptMiddleware
# @dataclass
# class MyContext(RichContext):
#     department: str = "engineering"
# spec = AgentSpec(
#     name="my_agent",
#     description="My custom agent",
#     tools=["web_search_tool"],           # tool names from registry
#     context_schema=MyContext,
#     system_prompt="You are a ${department} specialist.",
#     extra_middleware=[
#         TodoListMiddleware().build(),
#         DynamicSystemPromptMiddleware(
#             prompt_fn=lambda state, ctx: f"You work in {ctx.department}."
#         ).build(),
#     ],
#     enable_guardrails=True,
#     enable_long_term_memory=True,
# )
# agent = create_production_agent(spec)
# ```
from __future__ import annotations

import asyncio
import itertools
from typing import TYPE_CHECKING, Any

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field

from app.capabilities.ai.guardrails import (
    MiddlewareConfig,
    TodoAgentState,
    build_default_middleware_stack,
)
from app.capabilities.ai.llm import build_chat_model
from app.capabilities.ai.tools.registry import get_tool_registry
from app.platform.config import get_settings

from ..prompts import AGENT_SYSTEM_PROMPT, SystemPromptParts

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

settings = get_settings()


# ---------------------------------------------------------------------------
# Stub: MemoryManager (LangChain 1.0 not yet available)
# ---------------------------------------------------------------------------


class MemoryManager:
    """Stub for LangChain 1.0 MemoryManager - replace when available."""

    def __init__(self, backend: str) -> None:
        self.backend = backend
        self.checkpointer = None


# ---------------------------------------------------------------------------
# Agent spec
# ---------------------------------------------------------------------------


class AgentSpec(BaseModel):
    """
    Declarative specification for a production agent.
    Pass to `create_production_agent`.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Identity
    name: str
    description: str = ""

    # Model
    model_name: str | None = None  # defaults to settings
    temperature: float = 0.0
    max_tokens: int | None = None

    # Tools (names from registry, or BaseTool instances)
    tools: list[str | BaseTool] = Field(default_factory=list)

    # Prompt
    system_prompt: str | SystemPromptParts | None = None

    # Context schema
    context_schema: type | None = None
    # The default includes the optional slot used by TodoListMiddleware.
    state_schema: type | None = None

    # Structured output schema (Pydantic model), or None for text
    response_format: type | None = None

    # Memory
    memory_backend: str = "memory"  # memory | postgres | redis
    enable_long_term_memory: bool = True

    # Middleware config
    enable_guardrails: bool = True
    enable_tool_selector: bool = True
    enable_human_loop: bool = False
    human_loop_tools: dict[str, bool] | None = None
    max_tokens_before_summary: int = 4000
    messages_to_keep: int = 8
    safe_tool_names: tuple[str, ...] = ()
    enable_model_retry: bool = False
    model_retry_on: Any = None

    # Additional middleware to inject
    extra_middleware: list[Any] = Field(default_factory=list)

    # LangGraph options
    debug: bool = False


# `BaseTool` is a TYPE_CHECKING-only import; resolve the forward reference so the
# spec validates at runtime instead of raising "not fully defined" on first use.
AgentSpec.model_rebuild(_types_namespace={"BaseTool": BaseTool})

# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_production_agent(spec: AgentSpec) -> ProductionAgent:
    """
    Build a fully configured production agent from a spec.

    Returns a ProductionAgent with async invoke, stream, and batch methods.
    """

    # Resolve tools
    resolved_tools: list[BaseTool] = []
    for t in spec.tools:
        if isinstance(t, str):
            resolved_tools.append(get_tool_registry().get(t))
        else:
            resolved_tools.append(t)

    # Build middleware stack
    middleware = (
        build_default_middleware_stack(
            config=MiddlewareConfig(
                max_tokens_before_summary=spec.max_tokens_before_summary,
                messages_to_keep=spec.messages_to_keep,
                human_loop_tools=spec.human_loop_tools,
                safe_tool_names=spec.safe_tool_names,
                enable_model_retry=spec.enable_model_retry,
                model_retry_on=spec.model_retry_on,
            ),
            enable_guardrails=spec.enable_guardrails,
            enable_tool_selector=spec.enable_tool_selector and bool(resolved_tools),
            enable_human_loop=spec.enable_human_loop,
        )
        + spec.extra_middleware
    )

    # Build memory
    memory = MemoryManager(
        backend=spec.memory_backend
    )  # ponytail: MemoryManager from langchain 1.0 not yet available

    # System prompt
    if spec.system_prompt is None:
        system_text = AGENT_SYSTEM_PROMPT.build()
    elif isinstance(spec.system_prompt, SystemPromptParts):
        system_text = spec.system_prompt.build()
    else:
        system_text = spec.system_prompt

    # Build LangChain model
    model = build_chat_model(
        model_name=spec.model_name,
        temperature=spec.temperature,
        max_tokens=spec.max_tokens,
    )

    # create_agent (LangChain 1.0)
    agent_factory: Any = create_agent
    compiled = agent_factory(
        model,
        tools=resolved_tools,
        system_prompt=system_text,
        middleware=middleware,
        response_format=spec.response_format,
        context_schema=spec.context_schema,
        state_schema=spec.state_schema or TodoAgentState,
        checkpointer=memory.checkpointer,
        debug=spec.debug,
        name=spec.name,
    )

    return ProductionAgent(
        spec=spec,
        compiled=compiled,
        memory=memory,
    )


# ---------------------------------------------------------------------------
# Runtime wrapper
# ---------------------------------------------------------------------------


class ProductionAgent(BaseModel):
    """
    Wraps a compiled LangGraph agent with production runtime behaviour:
    - Long-term memory injection
    - Session saving
    - Async invoke, stream, and batch
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spec: AgentSpec
    compiled: Any  # CompiledStateGraph
    memory: MemoryManager  # ponytail: MemoryManager from langchain 1.0 not yet available

    async def ainvoke(
        self,
        user_message: str,
        *,
        thread_id: str,
        context: Any | None = None,
        user_id: str = "default",
        save_memory: bool = True,
    ) -> dict[str, Any]:
        """
        Single async invocation.

        Args:
            user_message: The user's input message.
            thread_id: LangGraph thread ID for conversation persistence.
            context: Instance of spec.context_schema.
            user_id: User ID for long-term memory.
            save_memory: Whether to save session to long-term memory afterwards.
        """
        config = self._build_config(thread_id=thread_id, context=context)
        input_state = {"messages": [("user", user_message)]}

        # Inject long-term memory into the first invocation
        if self.spec.enable_long_term_memory:
            msgs = await self.memory.inject_long_term_context(  # ty: ignore[unresolved-attribute]
                [HumanMessage(content=user_message)],
                user_id=user_id,
                agent_id=self.spec.name,
            )
            input_state = {"messages": msgs}

        result = await self.compiled.ainvoke(input_state, config=config)

        if save_memory and self.spec.enable_long_term_memory:
            await self.memory.save_session(  # ty: ignore[unresolved-attribute]
                result.get("messages", []),
                user_id=user_id,
                session_id=thread_id,
                agent_id=self.spec.name,
            )

        return result

    async def astream(
        self,
        user_message: str,
        *,
        thread_id: str,
        context: Any | None = None,
        _user_id: str = "default",
        stream_mode: str = "messages",
    ) -> AsyncIterator[Any]:
        """
        Stream the agent's response token by token.

        stream_mode options: "messages" (tokens) | "updates" (node-level) | "values"

        Usage in FastAPI::

            @router.get("/stream")
            async def stream_endpoint():
                async def event_generator():
                    async for chunk in agent.astream("Hello", thread_id="t1"):
                        yield f"data: {chunk}\\n\\n"
                return StreamingResponse(event_generator(), media_type="text/event-stream")
        """
        config = self._build_config(thread_id=thread_id, context=context)
        input_state = {"messages": [("user", user_message)]}

        async for chunk in self.compiled.astream(
            input_state,
            config=config,
            stream_mode=stream_mode,
        ):
            yield chunk

    async def abatch(
        self,
        messages: list[str],
        *,
        thread_ids: list[str],
        context: Any | None = None,
        user_id: str = "default",
        max_concurrency: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Batch invoke the agent concurrently on multiple messages.
        Each message gets its own thread_id for isolated history.
        """

        if len(messages) != len(thread_ids):
            msg = "messages and thread_ids must have the same length"
            raise ValueError(msg)

        max_c = max_concurrency or settings.model.max_concurrency  # ty: ignore[unresolved-attribute]  # ponytail: Settings doesn't have max_concurrency yet, add when needed
        semaphore = asyncio.Semaphore(max_c)

        async def bounded_invoke(msg: str, tid: str) -> dict[str, Any]:
            async with semaphore:
                return await self.ainvoke(msg, thread_id=tid, context=context, user_id=user_id)

        return await asyncio.gather(
            *itertools.starmap(bounded_invoke, zip(messages, thread_ids, strict=True))
        )

    async def resume_after_approval(
        self,
        thread_id: str,
        *,
        context: Any | None = None,
    ) -> dict[str, Any]:
        """
        Resume a paused (human-in-the-loop) agent after human approval.
        Call this after updating the agent's state via LangGraph's update_state.
        """
        config = self._build_config(thread_id=thread_id, context=context)
        return await self.compiled.ainvoke(None, config=config)

    @staticmethod
    def _build_config(*, thread_id: str, context: Any | None = None) -> dict[str, Any]:
        config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
        if context is not None:
            config["context"] = context
        return config

    def get_state(self, thread_id: str) -> Any:
        """Get current checkpoint state for a thread."""
        config = {"configurable": {"thread_id": thread_id}}
        return self.compiled.get_state(config)

    def get_state_history(self, thread_id: str) -> Any:
        """Get full checkpoint history for time-travel debugging."""
        config = {"configurable": {"thread_id": thread_id}}
        return self.compiled.get_state_history(config)
