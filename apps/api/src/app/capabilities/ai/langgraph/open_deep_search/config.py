"""Configuration management for the Open Deep Search graph."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

from fastapi import Request
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field

from app.capabilities.ai.llm import default_model_name
from app.platform.config import get_settings

from .execution import get_research_execution_gate

if TYPE_CHECKING:
    from typing import Any


class Configuration(BaseModel):
    """Runtime configuration for Tavily-backed deep research.

    The graph intentionally does not own MCP configuration or provider-native
    web search. Those concerns live in ``app.mcp`` and the shared
    Tavily service.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    max_structured_output_retries: int = Field(default=3, ge=1, le=10)
    allow_clarification: bool = True
    max_concurrent_research_units: int = Field(default=5, ge=1, le=20)
    max_concurrent_research_tools: int = Field(default=5, ge=1, le=20)
    max_concurrent_search_requests: int = Field(default=10, ge=1, le=20)
    max_concurrent_summaries: int = Field(default=10, ge=1, le=20)
    max_search_queries: int = Field(default=5, ge=1, le=20)
    max_researcher_iterations: int = Field(default=6, ge=1, le=10)
    max_tool_calls_per_turn: int = Field(default=10, ge=1, le=30)
    max_react_tool_calls: int = Field(default=10, ge=1, le=30)

    summarization_model: str = Field(default_factory=lambda: default_model_name("fast"))
    summarization_model_max_tokens: int = Field(default=8192, ge=1)
    max_content_length: int = Field(default=50_000, ge=1_000, le=200_000)

    research_model: str = Field(default_factory=lambda: default_model_name("reasoning"))
    research_model_max_tokens: int = Field(default=10_000, ge=1)

    compression_model: str = Field(default_factory=lambda: default_model_name("reasoning"))
    compression_model_max_tokens: int = Field(default=8192, ge=1)

    final_report_model: str = Field(default_factory=lambda: default_model_name("reasoning"))
    final_report_model_max_tokens: int = Field(default=10_000, ge=1)

    @classmethod
    def from_runnable_config(cls, config: RunnableConfig | None = None) -> Configuration:
        """Create a Configuration instance from RunnableConfig and environment."""
        configurable = config.get("configurable", {}) if config else {}
        field_names = list(cls.model_fields.keys())
        settings_values = get_settings().model_dump()
        values: dict[str, Any] = {
            field_name: configurable.get(field_name, settings_values.get(field_name.upper()))
            for field_name in field_names
        }
        return cls(**{k: v for k, v in values.items() if v is not None})


def build_open_deep_search_config(
    request: Request,
    *,
    thread_id: str,
    configurable: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> RunnableConfig:
    """Build graph config with lifespan-owned clients attached."""
    return RunnableConfig(
        configurable={
            "thread_id": thread_id,
            "httpx_client": request.app.state.httpx_client,
            "tavily_http_client": getattr(request.app.state, "tavily_http_client", None),
            "crawl4ai_crawler": getattr(request.app.state, "crawl4ai_crawler", None),
            "research_execution_gate": getattr(
                request.app.state,
                "research_execution_gate",
                get_research_execution_gate(),
            ),
            **(configurable or {}),
        },
        metadata=metadata or {},
        run_id=uuid4(),
        tags=["open_deep_search", *(tags or [])],
    )
