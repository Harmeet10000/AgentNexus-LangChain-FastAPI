"""
Message utilities for context window management and multimodal message construction.

Strategies:
- trim:      Keep the N most recent messages (fast, no LLM call)
- delete:    Drop specific message types or by predicate
- summarize: Use an LLM to compress history (default strategy for agents)
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)

from app.capabilities.ai.llm import ainvoke_text
from app.platform.config import get_settings

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import Any

    from langchain_core.messages import BaseMessage

settings = get_settings()

# ---------------------------------------------------------------------------
# Delegation pairs (agent-message-standard)
# ---------------------------------------------------------------------------


def make_delegation_pair(role: str, reason: str) -> tuple[AIMessage, ToolMessage]:
    """Construct one inter-agent delegation as a linked message pair.

    The assistant message carries the reason as content plus exactly one
    ``transfer_to_<role>`` tool call; the tool message carries the same reason
    with the matching call id. Fresh ids per invocation so retries replace
    rather than duplicate under the ``add_messages`` reducer.
    """
    call_id = f"delegation_{uuid4().hex}"
    tool_name = f"transfer_to_{role}"
    request = AIMessage(
        content=reason,
        tool_calls=[
            {"name": tool_name, "args": {"reason": reason}, "id": call_id, "type": "tool_call"}
        ],
    )
    answer = ToolMessage(
        content=json.dumps({"transfer_to": role, "reason": reason}),
        tool_call_id=call_id,
        name=tool_name,
    )
    return request, answer


# ---------------------------------------------------------------------------
# Trim
# ---------------------------------------------------------------------------


def trim_by_token_count(
    messages: list[BaseMessage],
    *,
    max_tokens: int,
    keep_system: bool = True,
    strategy: str = "last",
) -> list[BaseMessage]:
    """
    Trim messages to fit within max_tokens.
    Preserves the SystemMessage when keep_system=True.
    Uses LangChain's built-in trim_messages.
    """
    return trim_messages(  # ty: ignore[no-matching-overload]
        messages,
        max_tokens=max_tokens,
        strategy=strategy,
        token_counter=len,
        include_system=keep_system,
        allow_partial=False,
        start_on="human",
    )


def trim_by_count(
    messages: list[BaseMessage],
    *,
    keep_last: int,
    keep_system: bool = True,
) -> list[BaseMessage]:
    """Keep only the last N messages, always preserving the SystemMessage."""
    system = [m for m in messages if isinstance(m, SystemMessage)] if keep_system else []
    non_system = [m for m in messages if not isinstance(m, SystemMessage)]
    return system + non_system[-keep_last:]


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


def delete_by_predicate(
    messages: list[BaseMessage],
    predicate: Callable[[BaseMessage], bool],
) -> list[BaseMessage]:
    """Remove messages that match the predicate."""
    return [m for m in messages if not predicate(m)]


def is_delegation_request(message: BaseMessage) -> bool:
    """True for the assistant half of a delegation pair (agent-message-standard)."""
    return (
        isinstance(message, AIMessage)
        and len(message.tool_calls) == 1
        and str(message.tool_calls[0].get("name", "")).startswith("transfer_to_")
    )


def is_delegation_answer(message: BaseMessage) -> bool:
    """True for the tool half of a delegation pair (agent-message-standard)."""
    return isinstance(message, ToolMessage) and (message.name or "").startswith("transfer_to_")


def delete_tool_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Strip all ToolMessages and their paired AI tool-call messages.

    Delegation pairs are removed atomically: dropping the tool half always
    drops the linked assistant half in the same pass, so no orphaned
    delegation request survives without its answer.
    """
    # Remove ToolMessages (both ordinary results and delegation answers)
    without_tools = [m for m in messages if not isinstance(m, ToolMessage)]
    # Remove AIMessages that only contain tool_calls (no text content) AND
    # delegation requests (which carry reason text but must not survive
    # without their linked answer)
    return [
        m
        for m in without_tools
        if not (
            (isinstance(m, AIMessage) and m.tool_calls and not m.content)
            or is_delegation_request(m)
        )
    ]


# ---------------------------------------------------------------------------
# Summarize
# ---------------------------------------------------------------------------


async def summarize_history(
    messages: list[BaseMessage],
    *,
    keep_last: int = 4,
    summary_prefix: str = "Previous conversation summary: ",
) -> list[BaseMessage]:
    """
    Default memory strategy for production agents.

    1. Keeps the SystemMessage (if any).
    2. Summarizes all but the last `keep_last` messages into a single SystemMessage append.
    3. Appends the last `keep_last` messages verbatim.

    Returns a new, shorter list of messages.
    """

    system_msgs: list[SystemMessage] = [m for m in messages if isinstance(m, SystemMessage)]
    non_system: list[BaseMessage] = [m for m in messages if not isinstance(m, SystemMessage)]

    if len(non_system) <= keep_last:
        return messages  # nothing to summarize

    to_summarize = non_system[:-keep_last]
    recent = non_system[-keep_last:]

    # Build a plain-text transcript for the summarizer
    transcript = "\n".join(
        f"{type(m).__name__}: {m.content}"
        for m in to_summarize
        if hasattr(m, "content") and isinstance(m.content, str)
    )

    summary = await ainvoke_text(
        transcript,
        system=(
            "You are a conversation summarizer. "
            "Produce a concise but complete summary of the conversation below, "
            "preserving all key facts, decisions, and tool results. "
            "Write in the third person as if briefing someone new."
        ),
    )

    summary_system = SystemMessage(content=f"{summary_prefix}{summary}")

    return [*system_msgs, summary_system, *recent]


# ---------------------------------------------------------------------------
# Context-window guard — picks strategy automatically
# ---------------------------------------------------------------------------


async def manage_context(
    messages: list[BaseMessage],
    *,
    max_tokens: int,
    strategy: str = "summarize",  # "summarize" | "trim" | "delete"
    keep_last: int = 4,
) -> list[BaseMessage]:
    """
    Unified context management. Call before passing messages to a model.

    strategy="summarize" (default): LLM-based; best quality.
    strategy="trim":                Fast; drops oldest.
    strategy="delete":              Removes tool messages to save tokens.
    """
    # Rough check first — avoid expensive summarization if not needed
    if _estimate_tokens(messages) <= max_tokens:
        return messages

    if strategy == "summarize":
        return await summarize_history(messages, keep_last=keep_last)
    if strategy == "trim":
        return trim_by_token_count(messages, max_tokens=max_tokens)
    if strategy == "delete":
        cleaned = delete_tool_messages(messages)
        return trim_by_token_count(cleaned, max_tokens=max_tokens)
    msg = f"Unknown strategy: {strategy}"
    raise ValueError(msg)


def _estimate_tokens(messages: Sequence[BaseMessage]) -> int:
    """Rough token estimate: 4 chars ≈ 1 token."""
    total_chars = sum(
        len(m.content) if isinstance(m.content, str) else len(str(m.content)) for m in messages
    )
    return total_chars // 4


# ---------------------------------------------------------------------------
# RemoveMessage helpers (for LangGraph state reducers)
# ---------------------------------------------------------------------------


def mark_for_removal(message_ids: list[str]) -> list[RemoveMessage]:
    """
    Return RemoveMessage objects for LangGraph's add_messages reducer.
    Use inside a graph node to delete specific messages from state.
    """
    return [RemoveMessage(id=mid) for mid in message_ids]


# ---------------------------------------------------------------------------
# Agent-context assembly (harvested from the retired memory pipeline, band F)
# ---------------------------------------------------------------------------


def filter_tool_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Remove ToolMessage and AI tool_call turns; replace with one summary.

    LangChain's filter_messages removes by type. We additionally strip AI
    messages that are pure tool_call turns (no text content), then inject a
    single compact HumanMessage summary so the model knows tools were called
    without re-reasoning over the raw plumbing noise.
    """
    tool_summaries = [
        f"[Tool {msg.name or 'unknown'}: {str(msg.content)[:200]}]"
        for msg in messages
        if isinstance(msg, ToolMessage) and not is_delegation_answer(msg)
    ]
    delegations = [
        f"[Delegation to {(msg.name or '').removeprefix('transfer_to_')}: {str(msg.content)[:200]}]"
        for msg in messages
        if is_delegation_answer(msg)
    ]
    filtered = [
        m
        for m in messages
        if not isinstance(m, ToolMessage)
        and not (isinstance(m, AIMessage) and not m.content and m.tool_calls)
        and not is_delegation_request(m)
    ]
    if tool_summaries or delegations:
        summary_text = "Tool results summary:\n" + "\n".join([*delegations, *tool_summaries][:10])
        filtered = [*filtered, HumanMessage(content=summary_text)]
    return filtered


def build_structured_context_prefix(
    *,
    base_system_prompt: str,
    task: str,
    user_query: str,
    working_memory: Mapping[str, Any] | None = None,
    memory_context: str = "",
    risk_warnings: str = "",
) -> SystemMessage:
    """Structured context assembly: goal, format, warnings, memory — no raw concat.

    The prefix is a SystemMessage so it does not compete with the human turn for
    token budget.
    """
    working_memory = working_memory or {}
    goal = working_memory.get("clarified_intent", user_query)
    doc_type = working_memory.get("document_type", "legal document")
    jurisdiction = working_memory.get("jurisdiction", "India")

    if not risk_warnings:
        findings = working_memory.get("risk_findings") or []
        critical_risks = [
            f.title for f in findings if getattr(f, "label", None) in {"critical", "high"}
        ]
        if critical_risks:
            risk_warnings = "HIGH PRIORITY RISKS DETECTED: " + ", ".join(critical_risks[:5])

    context_block = (
        f"GOAL: {goal}\n"
        f"TASK: {task}\n"
        f"DOCUMENT TYPE: {doc_type}\n"
        f"JURISDICTION: {jurisdiction}\n"
        f"RETURN FORMAT: Structured Pydantic schema — no prose outside schema fields.\n"
        f"WARNINGS: {risk_warnings or 'None.'}\n"
        f"CONTEXT FROM MEMORY:\n{memory_context or 'No prior context available.'}\n"
    )
    return SystemMessage(content=f"{base_system_prompt}\n\n---\n{context_block}")
