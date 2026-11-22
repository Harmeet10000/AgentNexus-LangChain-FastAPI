"""
Production middleware for LangChain 1.0 agents.

All middleware is composable and works with create_agent's `middleware` parameter.

Built on LangChain 1.0 hooks:
- @before_model  → runs before LLM, can mutate state
- @after_model   → runs after LLM, can redirect or mutate
- @wrap_model_call → wraps the entire LLM call (request + response)
- @wrap_tool_call  → wraps individual tool execution

Usage::

    agent = create_agent(
        model,
        tools=tools,
        middleware=[
            SummarizationMiddleware(
                model=fast_llm,
                trigger=("tokens", 4000),
                keep=("messages", 20),
            ),
            HumanInTheLoopMiddleware(interrupt_on={"delete_file": True}),
            PolicyToolScopeMiddleware(),  # authority: shrink-only, before ranking
            LLMToolSelectorMiddleware(model=fast_llm),
            ToolRetryMiddleware(
                tools=["safe_lookup"],  # idempotent tools only
                max_retries=2,
                retry_on=lambda error: isinstance(error, (ConnectionError, TimeoutError)),
                on_failure="error",
            ),
            # The default stack uses LangChain's prebuilt model retry middleware.
            LangChainModelRetryMiddleware(
                max_retries=2,
                on_failure="error",
            ),
            GuardrailMiddleware(),
        ],
    )
"""

from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    LLMToolSelectorMiddleware,
    SummarizationMiddleware,
    ToolRetryMiddleware,
)
from langchain.agents.middleware import ModelRetryMiddleware as LangChainModelRetryMiddleware

from app.capabilities.ai.callbacks import (
    LatencyCallbackHandler,
    TokenUsageCallbackHandler,
    configure_langsmith,
)
from app.capabilities.ai.guardrails import (
    ContextEditingMiddleware,
    DynamicSystemPromptMiddleware,
    GuardrailMiddleware,
    MiddlewareConfig,
    ModelRetryMiddleware,
    PolicyToolScopeMiddleware,
    TodoListMiddleware,
    build_default_middleware_stack,
    build_minimal_middleware_stack,
)
from app.capabilities.ai.llm import build_chat_model, serialize_to_toon

from .prompts import render_prompt_sections

__all__ = [
    "ContextEditingMiddleware",
    "DynamicSystemPromptMiddleware",
    "GuardrailMiddleware",
    "HumanInTheLoopMiddleware",
    "LLMToolSelectorMiddleware",
    "LangChainModelRetryMiddleware",
    "MiddlewareConfig",
    "ModelRetryMiddleware",
    "PolicyToolScopeMiddleware",
    "SummarizationMiddleware",
    "TodoListMiddleware",
    "ToolRetryMiddleware",
    "build_chat_model",
    "build_default_middleware_stack",
    "build_minimal_middleware_stack",
    "configure_langsmith",
    "render_prompt_sections",
    "serialize_to_toon",
]
