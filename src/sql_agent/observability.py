"""Agent-level OTel tracing. Wraps each graph node in a span and propagates
trace context to yallmap via httpx instrumentation, so the Langfuse trace tree
becomes:

    agent.ask                              <- this module (parent of one question)
    ├── agent.think                        <- this module
    │   ├── POST /v1/messages              <- yallmap (LLM span, becomes our child)
    │   └── POST /v1/messages              <- yallmap (tool-call turn)
    ├── agent.query
    │   └── POST /v1/messages              <- yallmap
    └── agent.answer
        └── POST /v1/messages              <- yallmap

Without this module the LLM spans land as orphans on yallmap's side, with no
agent-level grouping. With it, the propagation is automatic:
`HTTPXClientInstrumentor` injects `traceparent` on every outbound httpx call
(which is what the anthropic SDK uses under the hood), yallmap's existing
HTTP server instrumentation reads that header, and the rest is W3C trace
context plumbing.

Off by default: `init_telemetry()` is a no-op when `OTEL_EXPORTER_OTLP_ENDPOINT`
isn't set, so `pytest` and an offline REPL session run with zero OTel
overhead. Setting the env var flips on real export to whichever OTLP
collector (Langfuse, Tempo, an OTel Collector) is configured."""
from __future__ import annotations

import logging
import os

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


# Module-level tracer. Safe to import before init_telemetry() runs — the OTel
# API hands back a no-op tracer until a real provider is installed.
tracer = trace.get_tracer("sql_agent")


# init_telemetry() guards against double-init: the CLI calls it once at
# startup, but a library caller embedding the graph might call it again.
# Re-registering a BatchSpanProcessor would duplicate every span, and
# re-instrumenting httpx would wrap the client twice.
_INITIALIZED = False


def init_telemetry() -> None:
    """Configure the OTel SDK and instrument httpx for trace propagation.

    Reads three OTel-standard env vars:
      - OTEL_EXPORTER_OTLP_ENDPOINT — OTLP HTTP receiver URL. If unset, the
        function is a no-op and the module tracer stays in no-op mode.
      - OTEL_EXPORTER_OTLP_HEADERS  — auth headers for the receiver
        (Langfuse expects `Authorization=Basic <base64-pk:sk>`). Standard
        URL-encoded comma-separated `key=value` format the exporter parses.
      - OTEL_SERVICE_NAME           — resource attribute. Defaults to
        `sql-agent` so the agent and yallmap show up as distinct services
        in the trace UI.

    Idempotent. Safe to call multiple times — second and later calls return
    without touching the SDK.

    The httpx instrumentation is what makes yallmap's LLM spans become
    children of ours: `traceparent` is injected on every outbound HTTP call
    the anthropic SDK makes, yallmap's HTTP server reads it, and the W3C
    spec handles the rest."""
    global _INITIALIZED
    if _INITIALIZED:
        return

    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        # No-op path: leave the global no-op tracer in place. The graph still
        # calls start_as_current_span(...), but those spans aren't recorded
        # anywhere — zero overhead in dev/test.
        _INITIALIZED = True
        return

    resource = Resource.create({
        "service.name": os.getenv("OTEL_SERVICE_NAME", "sql-agent"),
    })
    provider = TracerProvider(resource=resource)
    # BatchSpanProcessor batches and exports on a background thread so the
    # synchronous request path isn't blocked on the OTLP roundtrip.
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)

    # Rebind our module tracer off the real provider so spans created via
    # `observability.tracer` actually go through the new pipeline. Without
    # this rebind, the tracer captured at import time stays no-op.
    global tracer
    tracer = trace.get_tracer("sql_agent")

    # Instrument the HTTP client the anthropic SDK uses, so traceparent gets
    # injected on the outbound /v1/messages call to yallmap. This is the
    # single thing that makes yallmap's spans become children of ours.
    HTTPXClientInstrumentor().instrument()

    _INITIALIZED = True
    logging.getLogger(__name__).info(
        "otel telemetry initialized: endpoint=%s service=%s",
        endpoint,
        os.getenv("OTEL_SERVICE_NAME", "sql-agent"),
    )
