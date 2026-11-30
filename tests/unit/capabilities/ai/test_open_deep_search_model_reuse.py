"""Process-scoped model and graph reuse for the open-deep-search capability."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph

from app.capabilities.ai.langgraph.open_deep_search import graph as ods_graph
from app.capabilities.ai.langgraph.open_deep_search import models as ods_models
from app.capabilities.ai.langgraph.open_deep_search.state import (
    ClarifyWithUser,
    ResearchQuestion,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

pytestmark = pytest.mark.unit


class FakeChatModel:
    """Fluent stand-in for a cached, stateless chat model."""

    def __init__(self) -> None:
        self.configs: list[dict[str, Any]] = []
        self.invocations: list[Sequence[Any]] = []
        self.schema: Any = None

    def with_config(self, config: dict[str, Any]) -> FakeChatModel:
        self.configs.append(config)
        return self

    def with_structured_output(self, schema: Any) -> FakeChatModel:
        derived = FakeChatModel()
        derived.configs = list(self.configs)
        derived.invocations = self.invocations
        derived.schema = schema
        return derived

    def with_retry(self, **_kwargs: Any) -> FakeChatModel:
        return self

    def bind_tools(self, _tools: list[Any]) -> FakeChatModel:
        return self

    async def ainvoke(self, messages: Sequence[Any], config: Any = None) -> Any:
        _ = config
        await asyncio.sleep(0)
        self.invocations.append(messages)
        if self.schema is ClarifyWithUser:
            return ClarifyWithUser(need_clarification=False, question="", verification="verified")
        if self.schema is ResearchQuestion:
            return ResearchQuestion(research_brief="brief")
        return AIMessage(content=str(messages[-1].content))


@pytest.fixture(autouse=True)
def _fresh_model_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test observes a cold cache so build counts are unambiguous."""
    monkeypatch.setattr(ods_models, "_MODEL_CACHE", {})


def test_model_is_built_once_per_spec_and_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[dict[str, Any]] = []

    def fake_build(**kwargs: Any) -> FakeChatModel:
        built.append(kwargs)
        return FakeChatModel()

    monkeypatch.setattr(ods_models, "build_chat_model", fake_build)

    first = ods_models.get_cached_model("gemini-pro", 10_000)
    second = ods_models.get_cached_model("gemini-pro", 10_000)

    assert first is second
    assert built == [{"model_name": "gemini-pro", "max_tokens": 10_000}]
    assert first.configs == [{"tags": ["langsmith:nostream"]}]


def test_model_spec_is_part_of_the_cache_key(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[dict[str, Any]] = []

    def fake_build(**kwargs: Any) -> FakeChatModel:
        built.append(kwargs)
        return FakeChatModel()

    monkeypatch.setattr(ods_models, "build_chat_model", fake_build)

    models = [
        ods_models.get_cached_model("gemini-pro", 100),
        ods_models.get_cached_model("gemini-pro", 200),
        ods_models.get_cached_model("gemini-flash", 100),
    ]

    assert len({id(model) for model in models}) == 3
    assert [entry["max_tokens"] for entry in built] == [100, 200, 100]
    assert [entry["model_name"] for entry in built] == ["gemini-pro", "gemini-pro", "gemini-flash"]


def test_cache_is_bounded_and_evicts_least_recently_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ods_models, "_MODEL_CACHE_MAX_ENTRIES", 2)
    monkeypatch.setattr(ods_models, "build_chat_model", lambda **_kwargs: FakeChatModel())

    first = ods_models.get_cached_model("alpha", 100)
    ods_models.get_cached_model("beta", 100)
    assert ods_models.get_cached_model("alpha", 100) is first
    ods_models.get_cached_model("gamma", 100)

    assert len(ods_models._MODEL_CACHE) == 2
    assert ("alpha", 100, True) in ods_models._MODEL_CACHE
    assert ("beta", 100, True) not in ods_models._MODEL_CACHE
    assert ("gamma", 100, True) in ods_models._MODEL_CACHE


def test_tool_models_keep_their_original_untagged_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ods_models, "build_chat_model", lambda **_kwargs: FakeChatModel())

    tagged = ods_models.get_cached_model("flash", 8192)
    untagged = ods_models.get_cached_model("flash", 8192, no_stream_tag=False)

    assert tagged is not untagged
    assert tagged.configs == [{"tags": ["langsmith:nostream"]}]
    assert untagged.configs == []


@pytest.mark.asyncio
async def test_graph_nodes_reuse_one_cached_model(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeChatModel()
    built: list[dict[str, Any]] = []

    def fake_build(**kwargs: Any) -> FakeChatModel:
        built.append(kwargs)
        return fake

    monkeypatch.setattr(ods_models, "build_chat_model", fake_build)
    config = {
        "configurable": {
            "research_model": "gemini-pro",
            "research_model_max_tokens": 10_000,
            "final_report_model": "gemini-pro",
            "final_report_model_max_tokens": 10_000,
            "max_structured_output_retries": 2,
        }
    }

    brief_command = await ods_graph.write_research_brief(
        {"messages": [HumanMessage(content="what changed?")]}, config
    )
    report = await ods_graph.final_report_generation(
        {"notes": [], "research_brief": "brief", "messages": []}, config
    )

    assert brief_command.update["research_brief"] == "brief"
    assert "brief" in str(report["final_report"])
    assert len(built) == 1
    assert len(fake.invocations) == 2


@pytest.mark.asyncio
async def test_concurrent_requests_do_not_share_conversation_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeChatModel()
    built: list[dict[str, Any]] = []

    def fake_build(**kwargs: Any) -> FakeChatModel:
        built.append(kwargs)
        return fake

    monkeypatch.setattr(ods_models, "build_chat_model", fake_build)
    config = {
        "configurable": {
            "final_report_model": "gemini-pro",
            "final_report_model_max_tokens": 10_000,
        }
    }

    async def run(brief: str) -> str:
        result = await ods_graph.final_report_generation(
            {"notes": [], "research_brief": brief, "messages": []}, config
        )
        return str(result["final_report"])

    alpha, beta = await asyncio.gather(run("ALPHA-SCOPE"), run("BETA-SCOPE"))

    assert "ALPHA-SCOPE" in alpha
    assert "BETA-SCOPE" not in alpha
    assert "BETA-SCOPE" in beta
    assert "ALPHA-SCOPE" not in beta
    assert len(built) == 1
    assert len(fake.invocations) == 2


def test_compiled_graphs_are_built_once_and_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    original_compile = StateGraph.compile
    compile_calls: list[Any] = []

    def recording_compile(self: Any, *args: Any, **kwargs: Any) -> Any:
        compile_calls.append(self)
        return original_compile(self, *args, **kwargs)

    monkeypatch.setattr(StateGraph, "compile", recording_compile)
    monkeypatch.setattr(ods_graph, "supervisor_subgraph", None)
    monkeypatch.setattr(ods_graph, "researcher_subgraph", None)
    monkeypatch.setattr(ods_graph, "deep_researcher", None)

    supervisor = ods_graph.get_supervisor_subgraph()
    researcher = ods_graph.get_researcher_subgraph()
    deep_researcher = ods_graph.get_deep_researcher()

    assert ods_graph.get_supervisor_subgraph() is supervisor
    assert ods_graph.get_researcher_subgraph() is researcher
    assert ods_graph.get_deep_researcher() is deep_researcher
    assert len(compile_calls) == 3


def test_concurrent_first_use_builds_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[dict[str, Any]] = []
    construction_gate = Event()

    def slow_build(**kwargs: Any) -> FakeChatModel:
        built.append(kwargs)
        construction_gate.wait(timeout=2)
        return FakeChatModel()

    monkeypatch.setattr(ods_models, "build_chat_model", slow_build)

    def acquire() -> Any:
        return ods_models.get_cached_model("race-model", 1024)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(acquire) for _ in range(6)]
        results = [future.result(timeout=10) for future in futures]

    assert len(built) == 1
    assert all(result is results[0] for result in results)


def test_concurrent_first_use_compiles_each_graph_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_compile = StateGraph.compile
    compile_calls: list[Any] = []
    compilation_gate = Event()

    def slow_compile(self: Any, *args: Any, **kwargs: Any) -> Any:
        compile_calls.append(self)
        compilation_gate.wait(timeout=2)
        return original_compile(self, *args, **kwargs)

    monkeypatch.setattr(StateGraph, "compile", slow_compile)
    monkeypatch.setattr(ods_graph, "supervisor_subgraph", None)
    monkeypatch.setattr(ods_graph, "researcher_subgraph", None)
    monkeypatch.setattr(ods_graph, "deep_researcher", None)

    getters = (
        ods_graph.get_supervisor_subgraph,
        ods_graph.get_researcher_subgraph,
        ods_graph.get_deep_researcher,
    )

    with ThreadPoolExecutor(max_workers=9) as pool:
        futures = [pool.submit(getter) for getter in getters for _ in range(3)]
        results = [future.result(timeout=20) for future in futures]

    for offset in range(len(getters)):
        expected = results[offset * 3]
        assert all(result is expected for result in results[offset * 3 : offset * 3 + 3])
    assert len(compile_calls) == 3
