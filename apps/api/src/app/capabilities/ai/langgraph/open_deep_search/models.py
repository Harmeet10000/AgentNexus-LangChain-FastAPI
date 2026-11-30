"""Process-scoped chat model reuse for the open-deep-search graph."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING

from app.capabilities.ai.llm import build_chat_model

if TYPE_CHECKING:
    from typing import Any

_MODEL_CACHE: dict[tuple[str, int, bool], Any] = {}
_MODEL_CACHE_LOCK = Lock()


def get_cached_model(
    model_name: str,
    max_tokens: int,
    *,
    no_stream_tag: bool = True,
) -> Any:
    """Return the process-scoped, stateless chat model for a construction spec.

    ``build_chat_model`` resolves provider metadata at call time. Building it
    inside a graph node repeats that work on every step of every request. The
    model itself is stateless, so cache one instance per spec and let nodes
    derive the fluent variants they need (``with_structured_output``,
    ``bind_tools``, ``with_retry``) from the shared object. Conversation state
    stays in the graph state and invocation config, never on the cached model.
    """
    key = (model_name, max_tokens, no_stream_tag)
    with _MODEL_CACHE_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is None:
            model = build_chat_model(model_name=model_name, max_tokens=max_tokens)
            if no_stream_tag:
                model = model.with_config({"tags": ["langsmith:nostream"]})
            _MODEL_CACHE[key] = model
        return model
