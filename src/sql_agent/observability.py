"""Agent-level OTel tracing + structured logging. Wraps each graph node in a
span, propagates trace context to yallmap via httpx instrumentation, and
emits JSON log lines correlated to the active span by trace_id / span_id.

The Langfuse trace tree becomes:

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
collector (Langfuse, Tempo, an OTel Collector) is configured.

Logging side: `init_logging()` configures stdlib logging with a JSON formatter
and a `TraceContextFilter` that pulls trace_id / span_id off the current OTel
span onto every record. Log lines and trace spans share the same context, so
a log shipper can pivot from a Langfuse trace to its log lines (and vice
versa). Zero runtime deps beyond stdlib + opentelemetry — the JSON formatter
is small enough to own."""
from __future__ import annotations

import json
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
        Recommended: point at yallmap's `/otel` path (e.g.
        `http://localhost:3001/otel`) — yallmap forwards to Langfuse with
        its own credentials injected, so this process doesn't hold Langfuse
        keys.
      - OTEL_EXPORTER_OTLP_HEADERS  — auth headers for the receiver, in
        URL-encoded comma-separated `key=value` format. Only needed if
        pointing OTEL_EXPORTER_OTLP_ENDPOINT directly at Langfuse rather
        than through yallmap (Langfuse then expects
        `Authorization=Basic <base64-pk:sk>`).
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
        "otel_telemetry_initialized",
        extra={
            "otel_endpoint": endpoint,
            "service_name": os.getenv("OTEL_SERVICE_NAME", "sql-agent"),
        },
    )


# ---------- structured logging --------------------------------------------

# Fields that LogRecord already carries from the stdlib. Anything outside this
# set on a record is treated as user-supplied via `extra=` and gets promoted
# to the top level of the JSON payload. Computed once at import time.
_RESERVED_RECORD_FIELDS = (
    set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__)
    | {"message", "asctime"}
)


class JsonFormatter(logging.Formatter):
    """One JSON object per log record on its own line.

    Layout: `{ts, level, logger, msg, ...trace_ids?, ...extras?, exc?}`.
    `extra={...}` keys passed to the logger appear at the top level — callers
    own the schema, the formatter doesn't relocate or rename. Exceptions
    serialize to `exc` as a multi-line traceback string so post-mortem
    debugging works straight off the log shipper without needing the live
    process."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # TraceContextFilter sets these as attributes when a span is active
        # at log time; absent means no span — don't fabricate zero IDs.
        for attr in ("trace_id", "span_id"):
            if hasattr(record, attr):
                payload[attr] = getattr(record, attr)
        # Promote anything the caller passed via `extra=...` (i.e. anything
        # on the record that isn't a stdlib LogRecord field) to the top level.
        for k, v in record.__dict__.items():
            if k in _RESERVED_RECORD_FIELDS or k in payload:
                continue
            payload[k] = v
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        # default=str handles datetime / Path / Exception / etc. without
        # caller-side gymnastics — anything not natively JSON-able becomes
        # its str() form, which is what a debugging log line wants anyway.
        return json.dumps(payload, default=str)


class TraceContextFilter(logging.Filter):
    """Inject trace_id + span_id from the current OTel span onto every record.

    A no-op when no span is active (the span context's `is_valid` is False).
    Lets logs and traces be cross-correlated: a Langfuse trace pivots to the
    log lines emitted under it, and a log line pivots to the trace it ran in."""

    def filter(self, record: logging.LogRecord) -> bool:
        span = trace.get_current_span()
        ctx = span.get_span_context() if span else None
        if ctx is not None and ctx.is_valid:
            # OTel IDs are ints; format to the W3C hex widths so the logged
            # values match what shows up in a Langfuse URL and a trace
            # backend search.
            record.trace_id = format(ctx.trace_id, "032x")
            record.span_id = format(ctx.span_id, "016x")
        return True


_LOGGING_INITIALIZED = False


def init_logging() -> None:
    """Wire JSON logging to stderr with a trace-context filter. Idempotent.

    Reads LOG_LEVEL from env (defaults to INFO). The CLI should call this
    early — ideally before init_telemetry() and before any module-level
    logger.info() runs — so the first setup log line is structured. A second
    call is a no-op so library callers embedding the graph don't double-
    register handlers."""
    global _LOGGING_INITIALIZED
    if _LOGGING_INITIALIZED:
        return

    level = os.getenv("LOG_LEVEL", "INFO").upper()

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    handler.addFilter(TraceContextFilter())

    root = logging.getLogger()
    # Replace handlers wholesale so we don't end up with stdlib's default
    # stderr handler + ours both printing each record. Existing handlers
    # added by libraries (e.g. langchain debug loggers) are not preserved
    # by design — they'd defeat the structured-output guarantee.
    root.handlers = [handler]
    root.setLevel(level)

    _LOGGING_INITIALIZED = True


def get_logger(name: str) -> logging.Logger:
    """Thin wrapper so call sites don't need to know whether the logger came
    from this module or stdlib. Keeps the import surface small."""
    return logging.getLogger(name)
