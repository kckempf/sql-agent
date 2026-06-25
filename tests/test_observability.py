"""Tests for the agent-level OTel tracing module.

Two surfaces under test:

  1. `init_telemetry()` — idempotent one-shot bootstrapping. Must not blow up
     when env vars are unset (the dev/test path); must wire an OTLP exporter
     when they are (the production path); must register HTTPXClientInstrumentor
     so the Anthropic SDK's outbound calls inherit the active span context.

  2. `tracer` — a module-level OTel Tracer. Tests don't assert on real exports;
     they use the SDK's InMemorySpanExporter to capture spans inline and inspect
     names + attributes. That keeps the test suite hermetic and fast while still
     exercising the same Tracer API the production code uses."""
from __future__ import annotations

import logging

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import sql_agent.observability as obs


@pytest.fixture
def in_memory_spans(monkeypatch) -> InMemorySpanExporter:
    """Swap the global tracer provider for one that writes to memory.

    The OTel SDK only allows one provider per process — but for tests we
    just want a clean slate per test. SimpleSpanProcessor flushes synchronously
    so finished spans are visible immediately to assertions."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    # bypass the once-only set_tracer_provider check by writing the internal slot
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", provider)
    # Force the module-level tracer to rebind off the new provider
    monkeypatch.setattr(obs, "tracer", provider.get_tracer("sql_agent"))
    yield exporter
    exporter.clear()


def test_init_telemetry_is_idempotent(monkeypatch) -> None:
    """Calling init_telemetry twice must not raise or double-register processors.
    The CLI invokes it once; library callers that build their own graphs may
    invoke it again — both paths need to be safe."""
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    obs.init_telemetry()
    obs.init_telemetry()  # second call must be a no-op, not an error


def test_init_telemetry_noop_when_endpoint_unset(monkeypatch) -> None:
    """Without an OTLP endpoint configured, init_telemetry must still complete
    cleanly and return a tracer that emits no-op spans. This is the dev path —
    `pytest` and `python -m sql_agent` should work without any OTel setup."""
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    # Reset the init guard so this test exercises the cold path
    monkeypatch.setattr(obs, "_INITIALIZED", False)
    obs.init_telemetry()
    # Tracer should exist and be usable without raising
    with obs.tracer.start_as_current_span("smoke") as span:
        span.set_attribute("k", "v")


def test_tracer_emits_span_with_attributes(in_memory_spans: InMemorySpanExporter) -> None:
    """The tracer must round-trip span name + attributes through to the exporter.
    This is the contract the graph nodes rely on — `agent.think` with
    `agent.retries=0` has to land in the export with both fields."""
    with obs.tracer.start_as_current_span("agent.test") as span:
        span.set_attribute("agent.node", "test")
        span.set_attribute("agent.retries", 2)

    spans = in_memory_spans.get_finished_spans()
    assert len(spans) == 1
    s = spans[0]
    assert s.name == "agent.test"
    assert s.attributes["agent.node"] == "test"
    assert s.attributes["agent.retries"] == 2


def test_tracer_parent_child_relationship(in_memory_spans: InMemorySpanExporter) -> None:
    """`agent.ask` wraps the whole invoke; nodes nest underneath. The parent
    span ID on each child must match the parent span's ID — that's what makes
    Langfuse render them as one trace tree."""
    with obs.tracer.start_as_current_span("agent.ask") as parent:
        parent_id = parent.get_span_context().span_id
        with obs.tracer.start_as_current_span("agent.think") as child:
            child_parent_id = child.parent.span_id

    assert child_parent_id == parent_id
