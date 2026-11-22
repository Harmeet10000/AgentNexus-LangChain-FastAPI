"""Tests for OpenTelemetry exporter configuration policy."""

import pytest

from app.platform.observability.configuration import exporter_enabled
from app.platform.observability.logs import normalize_otel_attributes


def test_exporter_policy_disables_none_and_empty_values() -> None:
    assert exporter_enabled("none") is False
    assert exporter_enabled(" NONE ") is False
    assert exporter_enabled("") is False


def test_exporter_policy_enables_configured_exporters() -> None:
    assert exporter_enabled("otlp") is True
    assert exporter_enabled("prometheus") is True


def test_observability_policy_is_derived_from_settings() -> None:
    from types import SimpleNamespace

    from app.platform.observability.configuration import ObservabilityPolicy

    policy = ObservabilityPolicy.from_settings(
        SimpleNamespace(
            LOG_LEVEL="DEBUG",
            LOG_FORMAT="json",
            OTEL_ENABLED=True,
            OTEL_SERVICE_NAME="api",
            OTEL_EXPORTER_OTLP_ENDPOINT="http://collector:4317",
            OTEL_TRACES_EXPORTER="none",
            OTEL_METRICS_EXPORTER="otlp",
            OTEL_LOGS_EXPORTER="none",
            OTEL_SAMPLE_RATE=0.25,
        )
    )

    assert policy.log_level == "DEBUG"
    assert policy.structured is True
    assert policy.service_name == "api"
    assert policy.traces_enabled is False
    assert policy.metrics_enabled is True
    assert policy.logs_enabled is False
    assert policy.sample_rate == pytest.approx(0.25)


def test_otel_attributes_are_normalized_to_exportable_values() -> None:
    attributes = normalize_otel_attributes(
        {
            "path": {"id": 42},
            "items": ["one", 2],
            "object": object(),
        }
    )

    assert attributes["path"] == "{'id': 42}"
    assert attributes["items"] == ["one", "2"]
    assert isinstance(attributes["object"], str)


def test_otlp_reader_receives_exporter_as_named_argument(monkeypatch) -> None:
    """Keep the reader/exporter contract compatible with current OTel SDKs."""
    from opentelemetry import metrics as otel_metrics
    from opentelemetry.sdk.resources import Resource

    from app.platform.observability import metrics as metrics_module

    captured: dict[str, object] = {}

    class FakeExporter:
        def __init__(self, **kwargs: object) -> None:
            captured["exporter_instance"] = self
            captured["exporter_kwargs"] = kwargs

    class FakePeriodicReader:
        def __init__(self, *, exporter: object, export_interval_millis: int) -> None:
            captured["reader_exporter"] = exporter
            captured["reader_interval"] = export_interval_millis

    class FakePrometheusReader:
        pass

    class FakeMeterProvider:
        def __init__(self, *, resource: object, metric_readers: list[object]) -> None:
            captured["resource"] = resource
            captured["readers"] = metric_readers

    monkeypatch.setattr(metrics_module, "OTLPMetricExporter", FakeExporter)
    monkeypatch.setattr(metrics_module, "PeriodicExportingMetricReader", FakePeriodicReader)
    monkeypatch.setattr(metrics_module, "PrometheusMetricReader", FakePrometheusReader)
    monkeypatch.setattr(metrics_module, "_otel_prometheus_reader", None)
    monkeypatch.setattr(metrics_module, "MeterProvider", FakeMeterProvider)
    monkeypatch.setattr(otel_metrics, "set_meter_provider", lambda _provider: None)

    metrics_module._setup_meter_provider(
        Resource.create({"service.name": "test"}),
        export_interval_ms=321,
        endpoint="http://collector:4317",
    )

    assert captured["exporter_kwargs"] == {"endpoint": "http://collector:4317"}
    assert captured["reader_exporter"] is captured["exporter_instance"]
    assert captured["reader_interval"] == 321


def test_shutdown_otel_clears_provider_references() -> None:
    import importlib

    otel_module = importlib.import_module("app.platform.observability")

    class Provider:
        def force_flush(self, *, timeout_millis: int) -> None:
            assert timeout_millis == 10000

        def shutdown(self) -> None:
            return None

    otel_module._otel_tracer_provider = Provider()
    otel_module._otel_meter_provider = Provider()
    otel_module._otel_logger_provider = None
    otel_module._otel_initialized = True

    otel_module.shutdown_otel()

    assert otel_module._otel_tracer_provider is None
    assert otel_module._otel_meter_provider is None
    assert otel_module._otel_logger_provider is None
    assert otel_module._otel_initialized is False


def test_shutdown_otel_continues_after_provider_flush_failure() -> None:
    import importlib

    otel_module = importlib.import_module("app.platform.observability")
    shutdowns: list[str] = []

    class BrokenProvider:
        def force_flush(self, *, timeout_millis: int) -> None:
            error = "flush failed"
            raise RuntimeError(error)

        def shutdown(self) -> None:
            shutdowns.append("broken")

    class HealthyProvider:
        def force_flush(self, *, timeout_millis: int) -> None:
            shutdowns.append("flushed")

        def shutdown(self) -> None:
            shutdowns.append("healthy")

    otel_module._otel_tracer_provider = BrokenProvider()
    otel_module._otel_meter_provider = HealthyProvider()
    otel_module._otel_logger_provider = None
    otel_module._otel_initialized = True

    otel_module.shutdown_otel()

    assert shutdowns == ["flushed", "healthy"]
    assert otel_module._otel_tracer_provider is None
    assert otel_module._otel_meter_provider is None
