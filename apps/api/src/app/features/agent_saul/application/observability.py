"""Bounded Agent Saul run metrics shared by the HTTP and WS adapters."""

from opentelemetry import metrics
from opentelemetry.metrics import Counter, Histogram, Meter


def _create_instruments(meter: Meter) -> tuple[Histogram, Histogram, Counter, Counter]:
    return (
        meter.create_histogram(
            "saul_agui_run_duration_seconds",
            unit="s",
            description="Agent Saul phase duration",
        ),
        meter.create_histogram(
            "saul_agui_interrupt_wait_seconds",
            unit="s",
            description="Time from pause to accepted resume",
        ),
        meter.create_counter(
            "saul_agui_resume_refusals_total", description="Refused Agent Saul resume attempts"
        ),
        meter.create_counter(
            "saul_agui_stream_aborts_total", description="Aborted Agent Saul SSE streams"
        ),
    )


_run_duration, _interrupt_wait, _resume_refusals, _stream_aborts = _create_instruments(
    metrics.get_meter("app.features.agent_saul.agui")
)


def record_run_duration(duration: float, *, phase: str, outcome: str) -> None:
    _run_duration.record(duration, {"phase": phase, "outcome": outcome})


def record_interrupt_wait(duration: float) -> None:
    _interrupt_wait.record(max(0.0, duration))


def record_resume_refusal(reason: str) -> None:
    safe_reason = (
        reason if reason in {"authorization", "stale_interrupt", "expired", "invalid"} else "other"
    )
    _resume_refusals.add(1, {"reason": safe_reason})


def record_stream_abort(reason: str) -> None:
    safe_reason = reason if reason in {"client_cancelled", "consumer_overflow"} else "other"
    _stream_aborts.add(1, {"reason": safe_reason})
