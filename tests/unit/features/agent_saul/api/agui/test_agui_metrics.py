from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.sdk.metrics import MeterProvider

from app.features.agent_saul.application.observability import _create_instruments
from app.platform.observability import integrations


def test_agent_saul_metrics_are_exported_without_unbounded_identity_labels(monkeypatch) -> None:
    reader = PrometheusMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    meter = provider.get_meter("app.features.agent_saul.agui.test")
    run_duration, interrupt_wait, refusals, aborts = _create_instruments(meter)
    run_duration.record(0.25, {"phase": "start", "outcome": "paused"})
    interrupt_wait.record(1.5)
    refusals.add(1, {"reason": "authorization"})
    aborts.add(1, {"reason": "client_cancelled"})

    monkeypatch.setattr(integrations, "get_prometheus_reader", lambda: reader)
    body, _ = integrations.get_prometheus_metrics()
    exposition = body.decode()
    assert "saul_agui_run_duration_seconds" in exposition
    assert "saul_agui_interrupt_wait_seconds" in exposition
    assert "saul_agui_resume_refusals_total" in exposition
    assert "saul_agui_stream_aborts_total" in exposition
    assert 'phase="start"' in exposition
    assert 'reason="authorization"' in exposition
    assert 'reason="client_cancelled"' in exposition
    assert "thread_id" not in exposition
    assert "tenant_id" not in exposition
    assert "document_id" not in exposition
    provider.shutdown()
