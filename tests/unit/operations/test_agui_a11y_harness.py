from __future__ import annotations

import json
import math
import time
from pathlib import Path

import httpx
import pytest
from tools.operations.live_measurement import agui_a11y_harness as harness
from tools.operations.live_measurement import agui_a11y_walkthrough as walkthrough
from tools.operations.live_measurement.agui_a11y_harness import DECISION_SUBMISSION_ERROR_MESSAGE
from tools.operations.live_measurement.agui_a11y_walkthrough import (
    CRITERIA,
    evaluate_evidence,
    extract_speech,
)


def _client(tmp_path: Path) -> httpx.AsyncClient:
    app = harness.build_app(console_dist=tmp_path)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


def _auth_headers() -> dict[str, str]:
    return {
        "X-Agent-Console": "1",
        "Cookie": f"{harness.BRIDGE_COOKIE_NAME}={harness.SYNTHETIC_TOKEN}",
    }


def test_harness_has_no_database_provider_or_feature_imports() -> None:
    source = Path(harness.__file__).read_text(encoding="utf-8")
    forbidden = (
        "sqlalchemy",
        "asyncpg",
        "beanie",
        "motor",
        "redis",
        "neo4j",
        "app.features",
        "from app.",
        "testing_user",
    )
    assert not [token for token in forbidden if token in source]


def test_scenario_selection_is_deterministic_from_wire_body() -> None:
    assert harness.scenario_from_body({"messages": [{"content": "A11YERROR"}]}) == "error"
    assert harness.scenario_from_body({"messages": [{"content": "A11YRETRY"}]}) == "retry"
    assert harness.scenario_from_body({"messages": [{"content": "A11YREVIEW"}]}) == "review"
    assert harness.scenario_from_body({"messages": [{"content": "A11YPLAN"}]}) == "plan"
    assert harness.scenario_from_body({}) == "plan"


def test_plan_scenario_emits_interrupt_with_decision_context() -> None:
    events = [
        event
        for event, _ in harness.run_events(scenario="plan", phase=0, thread_id="t", run_id="r")
    ]
    types = [event["type"] for event in events]
    assert types[0] == "RUN_STARTED"
    assert "STATE_SNAPSHOT" in types
    assert "TEXT_MESSAGE_CONTENT" in types
    assert types[-1] == "RUN_FINISHED"
    terminal = events[-1]
    assert terminal["outcome"]["type"] == "interrupt"
    interrupt = terminal["outcome"]["interrupts"][0]
    assert interrupt["reason"] == "plan_approval"
    context = interrupt["metadata"]["decisionContext"]
    assert context["type"] == "plan_approval"
    assert [step["stepId"] for step in context["steps"]] == [
        "a11y-step-1",
        "a11y-step-2",
    ]


def test_decision_error_scenario_gates_then_refuses_resume() -> None:
    assert (
        harness.scenario_from_body({"messages": [{"content": "A11YDECISIONERROR"}]})
        == "decision_error"
    )
    events = [
        event
        for event, _ in harness.run_events(
            scenario="decision_error", phase=0, thread_id="t", run_id="r"
        )
    ]
    assert events[-1]["type"] == "RUN_FINISHED"
    assert events[-1]["outcome"]["interrupts"][0]["reason"] == "plan_approval"


async def test_decision_resume_refusal_is_a_decision_level_409(tmp_path: Path) -> None:
    body = {
        "threadId": "t-decision-error",
        "runId": "r-decision-error",
        "messages": [{"content": "A11YDECISIONERROR"}],
    }
    async with _client(tmp_path) as client:
        first = await client.post(
            "/api/v2/agent-saul/agui/runs", headers=_auth_headers(), json=body
        )
        refusal = await client.post(
            "/api/v2/agent-saul/agui/runs",
            headers=_auth_headers(),
            json={**body, "runId": "r-decision-error-2", "resume": [{"interruptId": "i"}]},
        )
    assert first.status_code == 200
    assert refusal.status_code == 409
    assert harness.DECISION_SUBMISSION_ERROR_MESSAGE in refusal.text
    assert harness.DECISION_SUBMISSION_ERROR_CODE in refusal.text


def test_error_scenario_emits_fixed_non_retryable_terminal_code() -> None:
    events = [
        event
        for event, _ in harness.run_events(scenario="error", phase=0, thread_id="t", run_id="r")
    ]
    terminal = events[-1]
    assert terminal["type"] == "RUN_ERROR"
    assert terminal["code"] == harness.SAFE_TERMINAL_CODE
    assert "retryable" not in terminal
    assert harness.SAFE_TERMINAL_EXPLANATION.startswith("This run stopped with")


def test_retry_scenario_drops_without_terminal_event() -> None:
    events = [
        event
        for event, _ in harness.run_events(scenario="retry", phase=0, thread_id="t", run_id="r")
    ]
    assert events[-1]["type"] == "__DROP__"
    assert not any(event["type"] in {"RUN_ERROR", "RUN_FINISHED"} for event in events)


def test_resumed_phase_holds_starting_state_long_enough_for_speech() -> None:
    timed = harness.run_events(scenario="plan", phase=1, thread_id="t", run_id="r")
    assert timed[0][0]["type"] == "__DELAY__"
    assert timed[0][1] >= 3.0
    assert harness.run_events(scenario="plan", phase=0, thread_id="t", run_id="r")[0][1] == 0


async def test_bridge_sets_only_synthetic_secure_http_only_cookie(tmp_path: Path) -> None:
    async with _client(tmp_path) as client:
        response = await client.get(harness.SESSION_PATH)
    assert response.status_code == 204
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie
    assert "Secure" in cookie
    assert "SameSite=Lax" in cookie
    assert harness.SYNTHETIC_TOKEN in cookie
    assert "testing" not in cookie.lower()
    assert "password" not in cookie.lower()


async def test_bootstrap_is_flag_gated_then_auth_gated(tmp_path: Path) -> None:
    async with _client(tmp_path) as client:
        no_flag = await client.get("/api/v2/agent-saul/agui/bootstrap")
        no_cookie = await client.get(
            "/api/v2/agent-saul/agui/bootstrap", headers={"X-Agent-Console": "1"}
        )
        ok = await client.get("/api/v2/agent-saul/agui/bootstrap", headers=_auth_headers())
    assert no_flag.status_code == 404
    assert no_cookie.status_code == 401
    assert ok.status_code == 200
    assert ok.json()["data"]["identity_epoch"] == "a11y-epoch-1"


async def test_tenant_document_history_and_transcript_contracts(tmp_path: Path) -> None:
    async with _client(tmp_path) as client:
        tenants = await client.get("/api/v2/auth/tenants", headers=_auth_headers())
        document = await client.get(
            f"/api/v2/documents/{harness.SYNTHETIC_DOCUMENT_ID}/status",
            headers=_auth_headers(),
        )
        preflight_one = await client.post(
            "/api/v2/agent-saul/sessions", headers=_auth_headers(), json={}
        )
        preflight_two = await client.post(
            "/api/v2/agent-saul/sessions", headers=_auth_headers(), json={}
        )
        sessions = await client.get("/api/v2/agent-saul/sessions?limit=30", headers=_auth_headers())
        transcript = await client.get(
            "/api/v2/agent-saul/sessions/a11y-session-1/transcript?limit=100",
            headers=_auth_headers(),
        )
    assert [option["displayName"] for option in tenants.json()["data"]["tenants"]] == [
        "AGUI A11Y Workspace",
        "AGUI A11Y Secondary Workspace",
    ]
    assert document.json()["data"]["status"] == "completed"
    assert preflight_one.json()["data"]["thread_id"] != preflight_two.json()["data"]["thread_id"]
    assert sessions.json()["data"]["sessions"][0]["attentionRequired"] is True
    assert transcript.json()["data"]["rows"][1]["redacted"] is True


async def test_sse_run_and_offline_control_are_deterministic(tmp_path: Path) -> None:
    async with _client(tmp_path) as client:
        response = await client.post(
            "/api/v2/agent-saul/agui/runs",
            headers=_auth_headers(),
            json={"threadId": "t-sse", "runId": "r-sse", "messages": [{"content": "A11YERROR"}]},
        )
        frames = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        offline = await client.post(harness.CONTROL_PATH, json={"offline": True})
        history = await client.get("/api/v2/agent-saul/sessions", headers=_auth_headers())
    assert response.headers["content-type"].startswith("text/event-stream")
    assert frames[0]["type"] == "RUN_STARTED"
    assert frames[-1]["type"] == "RUN_ERROR"
    assert frames[-1]["code"] == harness.SAFE_TERMINAL_CODE
    assert offline.json()["offline"] is True
    assert history.status_code == 503


def test_extract_speech_parses_only_presenter_utterances() -> None:
    log = (
        "10:00:00 - EVENT MANAGER: noise\n"
        "10:00:01 - SPEECH PRESENTER: Adjusted text: 'Approve plan'\n"
        "10:00:02 - SPEECH PRESENTER: Adjusting 'Approve plan' from [button]\n"
        "10:00:03 - SPEECH PRESENTER: Adjusted text: 'Decision pending server confirmation'\n"
    )
    assert extract_speech(log) == [
        "SPEECH PRESENTER: Adjusted text: 'Approve plan'",
        "SPEECH PRESENTER: Adjusted text: 'Decision pending server confirmation'",
    ]


def _all_speech_evidence() -> dict[str, dict[str, object]]:
    return {
        criterion: {
            "speech": [f"SPEECH PRESENTER: Adjusted text: '{token}'" for token in tokens],
            "provenance": [
                {
                    "segment": "plan",
                    "selector": "test",
                    "action": "test",
                    "enabled": True,
                    "focused": True,
                    "line": f"SPEECH PRESENTER: Adjusted text: '{token}'",
                }
                for token in tokens
            ],
        }
        for criterion, tokens in CRITERIA.items()
    }


def test_evaluate_evidence_fails_closed_for_missing_or_wrong_speech() -> None:
    valid = {"orca_attached": True, "criteria": _all_speech_evidence()}
    assert evaluate_evidence(valid) == []

    no_orca = {"orca_attached": False, "criteria": _all_speech_evidence()}
    assert "orca_attached is false" in evaluate_evidence(no_orca)

    missing = {"orca_attached": True, "criteria": dict(_all_speech_evidence())}
    missing["criteria"]["plan_step_editors"] = {"speech": []}
    assert any("plan_step_editors" in failure for failure in evaluate_evidence(missing))

    wrong = {"orca_attached": True, "criteria": dict(_all_speech_evidence())}
    wrong["criteria"]["review_override_outcome"] = {
        "speech": ["SPEECH PRESENTER: Adjusted text: 'unrelated'"]
    }
    assert any("review_override_outcome" in failure for failure in evaluate_evidence(wrong))

    dom_only = {"orca_attached": True, "criteria": dict(_all_speech_evidence())}
    dom_only["criteria"]["decision_submission_error"] = {"speech": ["role=alert: decision failed"]}
    assert any("decision_submission_error" in failure for failure in evaluate_evidence(dom_only))

    partial = {"orca_attached": True, "criteria": _all_speech_evidence()}
    partial["criteria"]["plan_decision_controls"] = {
        "speech": ["SPEECH PRESENTER: Adjusted text: 'Approve plan'"]
    }
    assert any("plan_decision_controls" in failure for failure in evaluate_evidence(partial))


@pytest.mark.parametrize("criterion", sorted(CRITERIA))
def test_every_normative_criterion_has_a_speech_assertion(criterion: str) -> None:
    assert CRITERIA[criterion]


async def test_collect_speech_waits_for_every_configured_token() -> None:
    utterances = ["SPEECH PRESENTER: Adjusted text: 'Sending your decision'"]
    reads = 0

    def read() -> list[str]:
        nonlocal reads
        reads += 1
        if reads > 1:
            utterances.append("SPEECH PRESENTER: Adjusted text: 'Preparing review'")
        return list(utterances)

    lines = await walkthrough.collect_speech(
        read,
        tokens=("Sending your decision", "Preparing review"),
        wait_seconds=1.0,
        quiet_seconds=0.5,
        poll_seconds=0.01,
    )
    assert len(lines) == 2


async def test_collect_speech_returns_on_quiet_output_and_on_deadline() -> None:
    lines = await walkthrough.collect_speech(
        lambda: ["SPEECH PRESENTER: Adjusted text: 'Approve plan'"],
        wait_seconds=2.0,
        quiet_seconds=0.05,
        poll_seconds=0.01,
    )
    assert lines == ["SPEECH PRESENTER: Adjusted text: 'Approve plan'"]

    partial = await walkthrough.collect_speech(
        lambda: ["SPEECH PRESENTER: Adjusted text: 'Approve plan'"],
        tokens=("Reject with feedback",),
        wait_seconds=0.1,
        quiet_seconds=0.05,
        poll_seconds=0.01,
    )
    assert len(partial) == 1


def test_segment_evidence_is_conjoined_not_replaced() -> None:
    evidence = {
        "orca_attached": True,
        "criteria": {criterion: {"speech": [], "provenance": []} for criterion in CRITERIA},
        "deferred_criteria": {
            criterion: {"speech": [], "owner": walkthrough.DEFERRED_OWNERS[criterion]}
            for criterion in walkthrough.DEFERRED_CRITERIA
        },
    }

    def record(line: str) -> dict[str, object]:
        return {
            "segment": "plan",
            "selector": "button",
            "action": "verified_focus+orca_speech",
            "enabled": True,
            "focused": True,
            "line": line,
        }

    first = {
        "plan_decision_controls": {
            "provenance": [record("SPEECH PRESENTER: Adjusted text: 'Approve plan'")]
        }
    }
    second = {
        "plan_decision_controls": {
            "provenance": [
                record("SPEECH PRESENTER: Adjusted text: 'Reject with feedback'"),
                record("SPEECH PRESENTER: Adjusted text: 'Modify and approve'"),
            ]
        }
    }
    walkthrough.merge_segment_evidence(evidence, first, [])
    assert any(
        "Reject with feedback" in failure for failure in walkthrough.evaluate_evidence(evidence)
    )
    walkthrough.merge_segment_evidence(evidence, second, [])
    assert not [f for f in walkthrough.evaluate_evidence(evidence) if "plan_decision_controls" in f]


async def test_focus_verified_reads_json_serialized_bidi_state(tmp_path: Path) -> None:
    session = walkthrough.SegmentSession(
        work_dir=tmp_path,
        firefox=tmp_path / "firefox",
        base_url="http://localhost",
        bidi_port=0,
        name="test",
        quiet=True,
    )

    async def dom(_expression: str) -> object:
        return '{"focused": true, "enabled": true}'

    session.dom = dom  # type: ignore[method-assign]
    assert await session.focus_verified("selector") == {"focused": True, "enabled": True}


def _reference() -> float:
    local = time.localtime()
    return time.mktime((local.tm_year, local.tm_mon, local.tm_mday, 12, 0, 0, 0, 0, -1))


def _window(
    *,
    trigger_at: float,
    boundary_at: float,
    tokens: tuple[str, ...],
    selector: str = "button",
    targets: tuple[str, ...] = ("plan_decision_controls",),
) -> walkthrough.ActionWindow:
    return walkthrough.ActionWindow(
        segment="plan",
        selector=selector,
        action="verified_focus+orca_speech",
        tokens=tokens,
        trigger_at=trigger_at,
        trigger_offset=0,
        boundary_at=boundary_at,
        enabled=True,
        focused=True,
        targets=targets,
    )


def test_speech_events_carry_original_timestamp_and_exact_line() -> None:
    reference = _reference()
    events = walkthrough.extract_speech_events(
        "09:10:10.138575 - SPEECH PRESENTER: Adjusted text: 'Reject with feedback'\n\n"
        "noise SPEECH PRESENTER: Adjusted text: 'Approve plan'\n",
        reference,
    )
    assert len(events) == 1
    assert events[0].at == pytest.approx(
        walkthrough.orca_time_to_epoch("09:10:10.138575", reference)
    )
    assert events[0].line == "SPEECH PRESENTER: Adjusted text: 'Reject with feedback'"


def test_clock_axis_is_normalized_and_asserted() -> None:
    reference = _reference()
    trigger = reference - 1.0
    events = [
        walkthrough.SpeechEvent(
            walkthrough.orca_time_to_epoch("12:00:01.000000", reference), 0, "line"
        )
    ]
    walkthrough.assert_clock_axis(trigger, reference, events)
    with pytest.raises(RuntimeError, match="epoch wall clock"):
        walkthrough.assert_clock_axis(reference + 10.0, reference, events)
    with pytest.raises(RuntimeError, match="trigger epoch clock"):
        walkthrough.assert_clock_axis(trigger, reference, [walkthrough.SpeechEvent(1.0, 0, "line")])


def test_day_rollover_keeps_event_nearest_reference() -> None:
    midnight = time.mktime((2026, 11, 30, 0, 0, 0, 0, 0, -1))
    after_midnight = walkthrough.orca_time_to_epoch("00:00:01.000000", midnight + 2)
    assert after_midnight == pytest.approx(midnight + 1)
    before_midnight = walkthrough.orca_time_to_epoch("23:59:58.000000", midnight + 2)
    assert before_midnight == pytest.approx(midnight - 2)


def test_late_file_arrival_with_in_window_original_time_is_accepted() -> None:
    window = _window(trigger_at=100.0, boundary_at=math.inf, tokens=("Approve plan",))
    late = walkthrough.SpeechEvent(118.5, 900, "SPEECH PRESENTER: Adjusted text: 'Approve plan'")
    assert walkthrough.attribute_speech([late], [window])[0] == [late]


def test_speech_after_boundary_before_trigger_and_at_boundary_is_rejected() -> None:
    window = _window(trigger_at=100.0, boundary_at=110.0, tokens=("Approve plan",))
    events = [
        walkthrough.SpeechEvent(99.9, 1, "SPEECH PRESENTER: Adjusted text: 'Approve plan'"),
        walkthrough.SpeechEvent(110.0, 2, "SPEECH PRESENTER: Adjusted text: 'Approve plan'"),
        walkthrough.SpeechEvent(118.0, 3, "SPEECH PRESENTER: Adjusted text: 'Approve plan'"),
    ]
    assert all(not lines for lines in walkthrough.attribute_speech(events, [window]).values())


def test_ambiguous_and_overlapping_windows_reject_one_line_from_both() -> None:
    first = _window(trigger_at=100.0, boundary_at=120.0, tokens=("Approve plan",), selector="first")
    second = _window(
        trigger_at=105.0, boundary_at=130.0, tokens=("Approve plan",), selector="second"
    )
    line = walkthrough.SpeechEvent(115.0, 7, "SPEECH PRESENTER: Adjusted text: 'Approve plan'")
    attributed = walkthrough.attribute_speech([line], [first, second])
    assert all(not lines for lines in attributed.values())


def test_decision_error_substring_is_attributed_only_to_its_error_action() -> None:
    error = _window(
        trigger_at=100.0,
        boundary_at=math.inf,
        tokens=(DECISION_SUBMISSION_ERROR_MESSAGE,),
        selector="role=alert",
        targets=("decision_submission_error",),
    )
    approve = _window(
        trigger_at=90.0, boundary_at=100.0, tokens=("Approve plan",), selector="approve"
    )
    alert_line = walkthrough.SpeechEvent(
        105.0,
        12,
        'SPEECH PRESENTER: Adjusted text: \'HTTP 409: {"error":{"message":"'
        + DECISION_SUBMISSION_ERROR_MESSAGE
        + "\"}}'",
    )
    attributed = walkthrough.attribute_speech([alert_line], [approve, error])
    assert attributed[0] == []
    assert attributed[1] == [alert_line]


async def test_action_speech_wait_times_out_without_matching_token() -> None:
    window = _window(trigger_at=100.0, boundary_at=math.inf, tokens=("Reject review",))
    result = await walkthrough.wait_for_action_speech(
        list, window, wait_seconds=0.1, poll_seconds=0.01
    )
    assert result == []


def test_normative_evidence_never_credits_incidental_full_log_match() -> None:
    evidence = {
        "orca_attached": True,
        "criteria": {criterion: {"speech": [], "provenance": []} for criterion in CRITERIA},
        "deferred_criteria": {
            criterion: {"speech": [], "owner": walkthrough.DEFERRED_OWNERS[criterion]}
            for criterion in walkthrough.DEFERRED_CRITERIA
        },
    }
    walkthrough.merge_segment_evidence(
        evidence, {}, ["SPEECH PRESENTER: Adjusted text: 'Reconnecting'"]
    )
    assert all(not entry["speech"] for entry in evidence["criteria"].values())
    assert "Reconnecting" in " ".join(
        evidence["deferred_criteria"]["status_reconnecting"]["speech"]
    )


async def test_collect_speech_does_not_settle_before_expected_token() -> None:
    calls = 0

    def read() -> list[str]:
        nonlocal calls
        calls += 1
        if calls > 1:
            return [
                "SPEECH PRESENTER: Adjusted text: 'Approve plan'",
                "SPEECH PRESENTER: Adjusted text: 'Decision pending server confirmation'",
            ]
        return ["SPEECH PRESENTER: Adjusted text: 'Approve plan'"]

    lines = await walkthrough.collect_speech(
        read,
        tokens=("Decision pending server confirmation",),
        wait_seconds=1.0,
        quiet_seconds=0.01,
        poll_seconds=0.01,
    )
    assert len(lines) == 2


def test_private_display_selection_uses_unused_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    def exists(path: Path) -> bool:
        return str(path).endswith("X90")

    monkeypatch.setattr(walkthrough.Path, "exists", exists)  # type: ignore[arg-type]
    assert walkthrough.free_display() == ":91"


def test_animation_helpers_tolerate_missing_gsettings(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> object:
        message = "gsettings is unavailable"
        raise FileNotFoundError(message)

    monkeypatch.setattr(walkthrough.subprocess, "run", fail)
    assert walkthrough.animation_setting() is None
    walkthrough.set_animations("true")
