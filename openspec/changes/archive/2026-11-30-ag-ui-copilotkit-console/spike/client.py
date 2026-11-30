"""Compare native and projected CopilotKit streams over HTTP."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING
from uuid import uuid4

import httpx

if TYPE_CHECKING:
    from typing import Any

BASE_URL = "http://127.0.0.1:8765"


async def stream_run(path: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    async with (
        httpx.AsyncClient(base_url=BASE_URL, timeout=20.0, trust_env=False) as client,
        client.stream("POST", path, json=payload) as response,
    ):
        response.raise_for_status()
        if not response.headers["content-type"].startswith("text/event-stream"):
            message = "Expected an SSE response"
            raise RuntimeError(message)
        events.extend(
            [
                json.loads(line.removeprefix("data: "))
                async for line in response.aiter_lines()
                if line.startswith("data: ")
            ]
        )
    return events


async def verify(path: str, *, expect_delta: bool) -> None:
    thread_id = uuid4().hex
    first = await stream_run(
        path,
        {
            "threadId": thread_id,
            "runId": uuid4().hex,
            "messages": [{"id": "user-1", "role": "user", "content": "Start the spike"}],
        },
    )
    start_types = [event["type"] for event in first]
    start = first[-1]
    if start["type"] != "RUN_FINISHED" or start["outcome"]["type"] != "interrupt":
        message = "Expected a terminal interrupt outcome"
        raise RuntimeError(message)
    (approval,) = start["outcome"]["interrupts"]
    delta = [event["delta"] for event in first if event["type"] == "STATE_DELTA"]
    if (
        "TEXT_MESSAGE_CONTENT" not in start_types
        or "STATE_SNAPSHOT" not in start_types
        or bool(delta) != expect_delta
        or "approved" not in approval["responseSchema"]["properties"]
    ):
        message = "Initial stream did not match the expected text, state, and schema contract"
        raise RuntimeError(message)
    if delta and delta != [[{"op": "replace", "path": "/phase", "value": "awaiting_approval"}]]:
        message = "Unexpected state patch"
        raise RuntimeError(message)

    resumed = await stream_run(
        path,
        {
            "threadId": thread_id,
            "runId": uuid4().hex,
            "messages": [],
            "resume": [
                {
                    "interruptId": approval["id"],
                    "status": "resolved",
                    "payload": {"approved": True},
                }
            ],
        },
    )
    resume_types = [event["type"] for event in resumed]
    if (
        resumed[-1]["type"] != "RUN_FINISHED"
        or (resumed[-1].get("outcome") or {}).get("type", "success") != "success"
        or not any(event.get("delta") == "Spike: approval received (True)." for event in resumed)
    ):
        message = "Resume did not produce the approval text and a successful terminal event"
        raise RuntimeError(message)
    sys.stdout.write(
        json.dumps(
            {
                "path": path,
                "start": start_types,
                "interrupt_reason": approval["reason"],
                "interrupt_has_message": "message" in approval,
                "state_delta": delta,
                "resume": resume_types,
            }
        )
        + "\n"
    )


async def main() -> None:
    await verify("/agent", expect_delta=False)
    await verify("/projected-agent", expect_delta=True)


if __name__ == "__main__":
    asyncio.run(main())
