"""Exercise LangChain's real nested callback stream through AG-UI projection."""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableConfig, RunnableLambda

from app.features.agent_saul.adapters.inbound.agui.encoder import RunEncoder
from app.features.agent_saul.application.projection.events import StatePatch
from app.features.agent_saul.application.projection.project import project
from app.features.agent_saul.graph.specialist_events import invoke_specialist


@pytest.mark.parametrize("failed", [False, True])
async def test_nested_specialist_owns_its_streamed_text_and_terminal(*, failed: bool) -> None:
    model = FakeListChatModel(responses=["specialist"])

    async def parent(_input: object) -> str:
        async def specialist(config: RunnableConfig) -> str:
            output = await model.ainvoke("Review the document", config=config)
            if failed:
                message = "private tool details"
                raise RuntimeError(message)
            return str(output.content)

        try:
            return await invoke_specialist("risk", specialist)
        except RuntimeError:
            return "Handled by parent"

    encoder = RunEncoder(
        "3145b524-742b-466b-a27e-1d1906198339", "a1be4f5f-30a8-4a9d-a9d2-bd7c1152a705"
    )
    encoder.start(StatePatch())
    rows = [
        frame.model_dump(mode="json", by_alias=True)
        async for raw in RunnableLambda(parent).astream_events(None, version="v2")
        if (event := project(raw, 1)) is not None
        for frame in encoder.encode(event)
    ]

    assert rows[0]["type"] == "SUBAGENT_STARTED"
    child_id = rows[0]["subagentRunId"]
    assert child_id != rows[0]["parentRunId"]
    chunks = [
        row
        for row in rows
        if row["type"] in {"TEXT_MESSAGE_START", "TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_END"}
    ]
    assert chunks
    assert {chunk["subagentRunId"] for chunk in chunks} == {child_id}
    assert rows[-1]["type"] == ("SUBAGENT_ERROR" if failed else "SUBAGENT_FINISHED")
    assert rows[-1]["subagentRunId"] == child_id
    assert "private tool details" not in str(rows)
