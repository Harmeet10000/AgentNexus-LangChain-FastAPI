"""
Provider-neutral chat-model helpers.

Public helpers in this module are async-only.
"""
# Architecture

# ```
# ┌─────────────────────────────────────────────────────────────┐
# │                        FastAPI Layer                        │
# │   /agents/invoke  /agents/stream  /agents/batch  /embed     │
# └───────────────────────────┬─────────────────────────────────┘
#                             │
# ┌───────────────────────────▼────────────────────────────────┐
# │                      Agent Runtime                         │
# │   create_production_agent(AgentSpec)  →  ProductionAgent   │
# │                                                            │
# │   ┌─────────────────────────────────────────────────────┐  │
# │   │              LangChain 1.0: create_agent            │  │
# │   │                                                     │  │
# │   │  model ──► [middleware stack] ──► tools ──► output  │  │
# │   │             │                                       │  │
# │   │  Middleware (before_model order):                   │  │
# │   │  1. SummarizationMiddleware  (context window)       │  │
# │   │  2. LLMToolSelectorMiddleware (reduce tool noise)   │  │
# │   │  3. ToolRetryMiddleware      (resilience)           │  │
# │   │  4. ModelRetryMiddleware     (resilience)           │  │
# │   │  5. HumanInTheLoopMiddleware (HITL - optional)      │  │
# │   │  6. GuardrailMiddleware      (safety - after_model) │  │
# │   └─────────────────────────────────────────────────────┘  │
# │                                                            │
# │   context_schema → RichContext (user_id, role, flags...)   │
# │   checkpointer   → InMemory / Postgres / Redis             │
# └───────────────────────────┬────────────────────────────────┘
#                             │
#           ┌─────────────────┴─────────────────┐
#           │                                   │
# ┌─────────▼──────────┐             ┌──────────▼──────────┐
# │  Short-term Memory │             │  Long-term Memory   │
# │  LangGraph         │             │  cognee             │
# │  Checkpointer      │             │  (semantic search)  │
# │  (per-thread)      │             │  (cross-session)    │
# └────────────────────┘             └─────────────────────┘
# ```

from __future__ import annotations

import asyncio
import base64
import mimetypes
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, override

import toons
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    create_context_cache,
)
from pydantic import BaseModel, PrivateAttr

from app.platform.config import get_settings

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator

    from langchain_core.tools import BaseTool

    from app.platform.config import Settings

settings: Settings = get_settings()


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
# TODO: Add langchain specific middlewares here LLMToolSelectMiddleware, GuardrailMiddleware, etc.  # noqa: FIX002

ModelTier = Literal["fast", "reasoning", "vision"]

_PROVIDER_ALIASES: dict[str, str] = {
    "google": "google_genai",
    "gemini": "google_genai",
    "google_genai": "google_genai",
    "openai": "openai",
    "anthropic": "anthropic",
}
_CONTINUATION_PROMPT = "Continue from the conversation above and return the requested model output."


def _normalise_message_input(value: Any) -> Any:
    """Make provider message-role requirements explicit at one boundary.

    LangGraph state commonly ends with an ``AIMessage`` produced by the
    preceding node. That is valid conversation history, but it is not a valid
    final request turn for providers such as Gemini. A synthetic user turn
    asks the model to continue without mutating graph state. Tool responses
    remain untouched because a provider must be allowed to consume them as the
    final function/tool turn.
    """

    if isinstance(value, Mapping) and "messages" in value:
        copied = dict(value)
        copied["messages"] = _normalise_message_input(copied["messages"])
        return copied
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, BaseMessage)):
        return value
    messages = list(value)
    if messages and isinstance(messages[-1], AIMessage) and not messages[-1].tool_calls:
        messages.append(HumanMessage(content=_CONTINUATION_PROMPT))
    return messages


class _MessageContractRunnable(Runnable[Any, Any]):
    """Preserve the message contract after bind-tools/structured-output."""

    def __init__(self, runnable: Runnable[Any, Any]) -> None:
        self._runnable = runnable

    @override
    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        return self._runnable.invoke(_normalise_message_input(input), config=config, **kwargs)

    @override
    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        return await self._runnable.ainvoke(
            _normalise_message_input(input), config=config, **kwargs
        )

    @override
    def stream(self, input: Any, config: Any = None, **kwargs: Any) -> Iterator[Any]:
        return self._runnable.stream(_normalise_message_input(input), config=config, **kwargs)

    @override
    async def astream(self, input: Any, config: Any = None, **kwargs: Any) -> AsyncIterator[Any]:
        async for chunk in self._runnable.astream(
            _normalise_message_input(input), config=config, **kwargs
        ):
            yield chunk


class _MessageContractChatModel(BaseChatModel):
    """Provider-independent model wrapper enforcing valid final turns."""

    _wrapped_model: BaseChatModel = PrivateAttr()

    def __init__(self, wrapped_model: BaseChatModel) -> None:
        super().__init__()
        self._wrapped_model = wrapped_model

    @property
    @override
    def _llm_type(self) -> str:
        return self._wrapped_model._llm_type

    @property
    @override
    def _identifying_params(self) -> dict[str, Any]:
        return {"wrapped_model": self._wrapped_model._llm_type}

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        return self._wrapped_model._generate(
            _normalise_message_input(messages), stop=stop, run_manager=run_manager, **kwargs
        )

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        return await self._wrapped_model._agenerate(
            _normalise_message_input(messages), stop=stop, run_manager=run_manager, **kwargs
        )

    @override
    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        return self._wrapped_model._stream(
            _normalise_message_input(messages), stop=stop, run_manager=run_manager, **kwargs
        )

    @override
    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        async for chunk in self._wrapped_model._astream(
            _normalise_message_input(messages), stop=stop, run_manager=run_manager, **kwargs
        ):
            yield chunk

    @override
    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        bound = self._wrapped_model.bind_tools(tools, tool_choice=tool_choice, **kwargs)
        return _MessageContractRunnable(bound)


def _split_model_spec(model_name: str, configured_provider: str) -> tuple[str, str]:
    provider_name, separator, bare_model = model_name.partition(":")
    if separator:
        provider = _PROVIDER_ALIASES.get(provider_name.lower(), "")
        if not provider or not bare_model:
            message = f"Unsupported chat model specification {model_name!r}"
            raise ValueError(message)
        return provider, bare_model
    provider = _PROVIDER_ALIASES.get(configured_provider.lower(), configured_provider.lower())
    bare_model = model_name
    if not provider or not bare_model:
        message = (
            f"Unsupported chat model specification {model_name!r}; use provider:model "
            "or configure AI_MODEL_PROVIDER"
        )
        raise ValueError(message)
    return provider, bare_model


def default_model_name(tier: ModelTier, *, provider: str | None = None) -> str:
    """Resolve a tier to a model without leaking provider defaults to callers."""
    configured_provider = provider or settings.AI_MODEL_PROVIDER
    provider_name = _PROVIDER_ALIASES.get(configured_provider.lower(), configured_provider.lower())
    return _default_model_name(provider_name, tier)


def _default_model_name(provider: str, tier: ModelTier) -> str:
    configured = {
        "fast": settings.AI_FAST_MODEL,
        "reasoning": settings.AI_REASONING_MODEL,
        "vision": settings.AI_VISION_MODEL,
    }[tier]
    if configured:
        return configured
    if provider == "google_genai":
        return {
            "fast": settings.GEMINI_FLASH_MODEL,
            "reasoning": settings.GEMINI_PRO_MODEL,
            "vision": settings.GEMINI_VISION_MODEL,
        }[tier]
    if provider == "openai":
        return settings.OPENAI_SMALL_MODEL if tier == "fast" else settings.OPENAI_LARGE_MODEL
    if provider == "anthropic":
        return settings.ANTHROPIC_SMALL_MODEL if tier == "fast" else settings.ANTHROPIC_LARGE_MODEL
    message = (
        f"No default model is configured for provider {provider!r}; set AI_{tier.upper()}_MODEL"
    )
    raise ValueError(message)


def _api_key(provider: str) -> str:
    keys = {
        "google_genai": settings.GEMINI_API_KEY,
        "openai": settings.OPENAI_API_KEY,
        "anthropic": settings.ANTHROPIC_API_KEY,
    }
    key = keys.get(provider)
    if key is None:
        message = (
            f"Unsupported chat model provider {provider!r}; configure a provider supported "
            "by init_chat_model"
        )
        raise ValueError(message)
    value = key.get_secret_value()
    if not value.strip():
        message = f"Missing API key for chat model provider {provider!r}"
        raise ValueError(message)
    return value


def build_chat_model(
    model_name: str | None = None,
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int | None = None,
    streaming: bool = False,
    cached_content: str | None = None,
    implementation: Literal["generic", "google_genai"] = "generic",
    model_provider: str | None = None,
    model_tier: ModelTier = "reasoning",
    **kwargs: Any,
) -> BaseChatModel:
    """Return a provider-neutral, message-contract-safe chat model.

    Model names may be passed as ``provider:model`` (for example
    ``openai:gpt-4o``), or selected centrally with ``AI_MODEL_PROVIDER`` and
    the ``AI_*_MODEL`` tier settings. Existing Gemini settings remain the
    default for backwards compatibility.
    """

    configured_provider = model_provider or settings.AI_MODEL_PROVIDER
    if implementation == "google_genai":
        configured_provider = "google_genai"
    provider_hint = _PROVIDER_ALIASES.get(configured_provider.lower(), configured_provider.lower())
    resolved_model_name = model_name or default_model_name(model_tier, provider=provider_hint)
    provider, resolved_model_name = _split_model_spec(resolved_model_name, configured_provider)
    resolved_temperature: int | float = (
        temperature if temperature is not None else settings.GEMINI_TEMPERATURE
    )
    resolved_top_p: int | float = top_p if top_p is not None else settings.GEMINI_TOP_P
    resolved_top_k: int = top_k if top_k is not None else settings.GEMINI_TOP_K
    resolved_max_tokens: int = max_tokens or settings.GEMINI_MAX_TOKENS
    api_key = _api_key(provider)

    if provider == "google_genai" and implementation == "google_genai":
        model = ChatGoogleGenerativeAI(
            model=resolved_model_name,
            thinking_level="medium",
            temperature=resolved_temperature,
            top_p=resolved_top_p,
            top_k=resolved_top_k,
            max_tokens=resolved_max_tokens,
            api_key=api_key,
            streaming=streaming,
            timeout=settings.TAVILY_TIMEOUT_SECONDS,
            cached_content=cached_content,
            **kwargs,
        )
        return _MessageContractChatModel(model)

    provider_kwargs: dict[str, Any] = {
        "temperature": resolved_temperature,
        "top_p": resolved_top_p,
        "max_tokens": resolved_max_tokens,
        "api_key": api_key,
        "streaming": streaming,
        **kwargs,
    }
    if provider == "google_genai":
        provider_kwargs.update(
            {
                "top_k": resolved_top_k,
                "max_output_tokens": resolved_max_tokens,
                "thinking_level": "medium",
            }
        )
        provider_kwargs.pop("max_tokens", None)
        if cached_content is not None:
            provider_kwargs["cached_content"] = cached_content
    elif cached_content is not None:
        message = f"cached_content is only supported by the google_genai provider, not {provider!r}"
        raise ValueError(message)
    model = init_chat_model(
        model_provider=provider,
        model=resolved_model_name,
        **provider_kwargs,
    )
    return _MessageContractChatModel(cast("BaseChatModel", model))


async def acreate_gemini_context_cache(
    messages: list[BaseMessage],
    *,
    model: BaseChatModel | None = None,
    ttl: str | None = None,
    tools: list[BaseTool | type[BaseModel] | dict[str, Any] | Callable[..., Any]] | None = None,
    tool_choice: str | bool | None = None,
) -> str:
    """
    Create an explicit Gemini context cache for large reusable prompts.

    Use this for shared context that would otherwise be re-sent on every request,
    such as long system instructions, logs, code snapshots, or uploaded file refs.
    """
    raw_model = model._wrapped_model if isinstance(model, _MessageContractChatModel) else model
    llm: ChatGoogleGenerativeAI = cast(
        "ChatGoogleGenerativeAI",
        raw_model
        if isinstance(raw_model, ChatGoogleGenerativeAI)
        else build_chat_model(implementation="google_genai"),
    )
    resolved_ttl: str = ttl or settings.GEMINI_CONTEXT_CACHE_TTL
    return await asyncio.to_thread(
        create_context_cache,
        model=llm,
        messages=messages,
        ttl=resolved_ttl,
        tools=tools,
        tool_choice=tool_choice,
    )


def serialize_to_toon(payload: Any) -> str:
    """
    Serialize structured prompt context with TOON for lower token overhead than JSON.

    Use this when passing large tables, records, or nested objects into prompts.
    """
    return toons.dumps(payload)


# ---------------------------------------------------------------------------
# Text inference
# ---------------------------------------------------------------------------


async def ainvoke_text(
    prompt: str,
    *,
    system: str | None = None,
    model: BaseChatModel | None = None,
) -> str:
    """Single async text call, returns plain string."""
    llm: BaseChatModel = model or build_chat_model()
    messages: list[BaseMessage] = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=prompt))
    result: AIMessage = await llm.ainvoke(messages)
    return str(result.content)


async def abatch_text(
    prompts: list[str],
    *,
    system: str | None = None,
    model: BaseChatModel | None = None,
    max_concurrency: int | None = None,
) -> list[str]:
    """
    Batch async text calls.
    Uses LangChain's native abatch which honours max_concurrency.
    """
    llm: BaseChatModel = model or build_chat_model()
    max_c = max_concurrency or 5

    def _build(prompt: str) -> list[BaseMessage]:
        msgs: list[BaseMessage] = []
        if system:
            msgs.append(SystemMessage(content=system))
        msgs.append(HumanMessage(content=prompt))
        return msgs

    message_batches: list[list[BaseMessage]] = [_build(p) for p in prompts]
    results: list[AIMessage] = await llm.abatch(
        cast("Any", message_batches), config={"max_concurrency": max_c}
    )
    return [str(r.content) for r in results]


async def astream_text(
    prompt: str,
    *,
    system: str | None = None,
    model: BaseChatModel | None = None,
) -> AsyncIterator[str]:
    """
    Async generator that yields text tokens as they arrive.

    Usage in FastAPI::

        async def sse_endpoint():
            async for chunk in astream_text("Hello"):
                yield f"data: {chunk}\\n\\n"
    """
    llm: BaseChatModel = model or build_chat_model(streaming=True)
    parser = StrOutputParser()
    chain = llm | parser
    messages: list[BaseMessage] = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=prompt))
    async for chunk in chain.astream(messages):
        yield chunk


# ---------------------------------------------------------------------------
# Multimodal inference
# ---------------------------------------------------------------------------


def _encode_file(path: str | Path) -> tuple[str, str]:
    """Return (base64_data, mime_type) for a local file."""
    p = Path(path)
    raw = p.read_bytes()
    mime, _ = mimetypes.guess_type(str(p))
    if not mime:
        msg = f"Cannot guess MIME type for {p}"
        raise ValueError(msg)
    return base64.b64encode(raw).decode(), mime


async def _build_image_message(
    text: str,
    *,
    image_path: str | Path | None = None,
    image_url: str | None = None,
    image_b64: str | None = None,
    mime_type: str = "image/jpeg",
) -> HumanMessage:
    """
    Build a multimodal HumanMessage with text + image.
    Accepts a local path, a URL, or raw base64 bytes.
    """
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]

    if image_path:
        b64, mime = await asyncio.to_thread(_encode_file, image_path)
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            }
        )
    elif image_url:
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    elif image_b64:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
            }
        )
    else:
        msg = "Provide one of image_path, image_url, or image_b64"
        raise ValueError(msg)

    return HumanMessage(content=cast("Any", content))


async def ainvoke_multimodal(
    text: str,
    *,
    image_path: str | Path | None = None,
    image_url: str | None = None,
    image_b64: str | None = None,
    system: str | None = None,
    model: BaseChatModel | None = None,
) -> str:
    llm = model or build_chat_model(
        model_tier="vision",
        media_resolution="low",
    )
    messages: list[BaseMessage] = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(
        await _build_image_message(
            text=text,
            image_path=image_path,
            image_url=image_url,
            image_b64=image_b64,
        )
    )
    result: AIMessage = await llm.ainvoke(messages)
    return str(result.content)


async def abatch_multimodal(
    items: list[dict[str, Any]],
    *,
    system: str | None = None,
    model: BaseChatModel | None = None,
    max_concurrency: int | None = None,
) -> list[str]:
    """
    Batch multimodal calls.

    Each item in `items` should have keys: text, and one of
    image_path | image_url | image_b64.
    """
    tasks = [
        ainvoke_multimodal(
            text=item["text"],
            image_path=item.get("image_path"),
            image_url=item.get("image_url"),
            image_b64=item.get("image_b64"),
            system=system,
            model=model,
        )
        for item in items
    ]
    sem = asyncio.Semaphore(max_concurrency or 5)

    async def bounded(coro: Any) -> str:
        async with sem:
            return await coro

    return await asyncio.gather(*[bounded(coro=t) for t in tasks])


# ---------------------------------------------------------------------------
# Structured output
# ---------------------------------------------------------------------------


async def aget_chat_model(
    *,
    model_name: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int | None = None,
    streaming: bool = False,
    cached_content: str | None = None,
    implementation: Literal["generic", "google_genai"] = "generic",
    **kwargs: Any,
) -> BaseChatModel:
    """Return a configured chat model, defaulting all behavior from settings."""
    return build_chat_model(
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        streaming=streaming,
        cached_content=cached_content,
        implementation=implementation,
        **kwargs,
    )


async def awith_structured_output(
    schema: type[BaseModel],
    *,
    model: BaseChatModel | None = None,
    method: str = "function_calling",
) -> Any:
    """
    Return a model augmented with structured output.
    Invoke like a normal chain; output is a validated Pydantic model.

    Example::

        class Answer(BaseModel):
            answer: str
            confidence: float

        chain = await awith_structured_output(Answer)
        result: Answer = await chain.ainvoke("What is 2+2?")
    """
    llm = model or build_chat_model()
    return llm.with_structured_output(schema=schema, method=method)
