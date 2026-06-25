"""Tests for the agent-level OTel tracing + structured logging module.

Three surfaces under test:

  1. `init_telemetry()` — idempotent one-shot bootstrapping. Must not blow up
     when env vars are unset (the dev/test path); must wire an OTLP exporter
     when they are (the production path); must register HTTPXClientInstrumentor
     so the Anthropic SDK's outbound calls inherit the active span context.

  2. `tracer` — a module-level OTel Tracer. Tests don't assert on real exports;
     they use the SDK's InMemorySpanExporter to capture spans inline and inspect
     names + attributes. That keeps the test suite hermetic and fast while still
     exercising the same Tracer API the production code uses.

  3. `init_logging()` + `JsonFormatter` + `TraceContextFilter` — JSON lines to
     stderr, trace_id/span_id auto-injected from the active span. Tests stream
     log records through the real formatter and parse the JSON back to assert
     on field shape, so a future change to the format breaks the test rather
     than silently breaking downstream log consumers."""
from __future__ import annotations

import io
import json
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


# ---------- structured logging ---------------------------------------------


@pytest.fixture
def captured_log_stream(monkeypatch) -> io.StringIO:
    """Replace the root logger's handlers with a StringIO-backed JSON handler
    so tests can read back exactly what would be written to stderr in
    production. Restores the prior handlers at teardown so other tests don't
    inherit the swap."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(obs.JsonFormatter())
    handler.addFilter(obs.TraceContextFilter())

    root = logging.getLogger()
    prior_handlers = list(root.handlers)
    prior_level = root.level
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)
    try:
        yield stream
    finally:
        root.handlers = prior_handlers
        root.setLevel(prior_level)


def _records(stream: io.StringIO) -> list[dict]:
    """Parse the StringIO of JSON-lines into dicts. Bad lines fail loudly —
    a non-JSON line is a formatter bug we want to see."""
    return [json.loads(line) for line in stream.getvalue().splitlines() if line]


def test_json_formatter_emits_one_line_per_record(captured_log_stream: io.StringIO) -> None:
    """Each log call must produce exactly one parseable JSON object. Multi-line
    output would break log shippers that split on newlines."""
    log = logging.getLogger("test.shape")
    log.info("hello world")
    log.info("second message")
    recs = _records(captured_log_stream)
    assert len(recs) == 2
    assert recs[0]["msg"] == "hello world"
    assert recs[1]["msg"] == "second message"
    assert recs[0]["level"] == "INFO"
    assert recs[0]["logger"] == "test.shape"
    assert "ts" in recs[0]  # ISO-ish timestamp present


def test_json_formatter_includes_extras(captured_log_stream: io.StringIO) -> None:
    """Fields passed via logger.info(msg, extra={...}) must appear at the top
    level of the JSON, not nested. That's the structured-log contract — caller
    decides the keys, the formatter doesn't relocate them."""
    log = logging.getLogger("test.extras")
    log.info("query rejected", extra={"sql": "DROP TABLE t", "reason": "ddl"})
    recs = _records(captured_log_stream)
    assert recs[0]["sql"] == "DROP TABLE t"
    assert recs[0]["reason"] == "ddl"


def test_trace_context_filter_injects_ids_when_span_active(
    captured_log_stream: io.StringIO,
    in_memory_spans: InMemorySpanExporter,
) -> None:
    """When a logger.info() fires inside an active span, the JSON line must
    carry trace_id + span_id from that span. That's what lets a log line be
    correlated back to a Langfuse trace after the fact."""
    log = logging.getLogger("test.context")
    with obs.tracer.start_as_current_span("agent.test") as span:
        log.info("inside span")
        ctx = span.get_span_context()

    recs = _records(captured_log_stream)
    assert recs[0]["trace_id"] == format(ctx.trace_id, "032x")
    assert recs[0]["span_id"] == format(ctx.span_id, "016x")


def test_trace_context_filter_omits_ids_when_no_span(
    captured_log_stream: io.StringIO,
) -> None:
    """Without an active span, trace_id/span_id must NOT appear in the JSON.
    Emitting zero-valued IDs would create false positives in log queries."""
    log = logging.getLogger("test.no_context")
    log.info("no span here")
    recs = _records(captured_log_stream)
    assert "trace_id" not in recs[0]
    assert "span_id" not in recs[0]


def test_init_logging_idempotent(monkeypatch) -> None:
    """Like init_telemetry(), init_logging() may be called more than once —
    by the CLI at startup and by a library embedder. The second call must
    not duplicate handlers (which would print each record twice)."""
    # Reset guard so the cold path runs once
    monkeypatch.setattr(obs, "_LOGGING_INITIALIZED", False)
    obs.init_logging()
    handlers_after_first = len(logging.getLogger().handlers)
    obs.init_logging()
    assert len(logging.getLogger().handlers) == handlers_after_first


def test_init_logging_respects_log_level_env(monkeypatch) -> None:
    """LOG_LEVEL=WARNING should set the root logger to WARNING, dropping
    INFO records on the floor. Production wants this lever."""
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setattr(obs, "_LOGGING_INITIALIZED", False)
    obs.init_logging()
    assert logging.getLogger().level == logging.WARNING


def test_json_formatter_includes_exc_info(captured_log_stream: io.StringIO) -> None:
    """Exceptions logged via .exception() must serialize the traceback into
    the JSON under `exc` — otherwise post-mortem debugging from log shippers
    means going back to the live process, which defeats the point."""
    log = logging.getLogger("test.exc")
    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("operation failed")
    recs = _records(captured_log_stream)
    assert "exc" in recs[0]
    assert "ValueError" in recs[0]["exc"]
    assert "boom" in recs[0]["exc"]
