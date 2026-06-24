"""ChatAnthropic factory. Reads ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY from env
so the same code points at api.anthropic.com or yallmap with no code change.

Sets `x-session-id` on every request so yallmap's OTel spans carry a
`session.id` attribute identifying this run in Langfuse. Honors X_SESSION_ID
from .env if set; otherwise auto-generates `sql-agent-<uuid8>` per build_llm()
call (typically once per REPL session)."""
from __future__ import annotations

import os
import uuid

from langchain_anthropic import ChatAnthropic


DEFAULT_MODEL = "claude-opus-4-8"


def make_session_id() -> str:
    """Return X_SESSION_ID from env, or a fresh `sql-agent-<uuid8>` if absent."""
    return os.getenv("X_SESSION_ID") or f"sql-agent-{uuid.uuid4().hex[:8]}"


def build_llm(
    model: str | None = None,
    session_id: str | None = None,
    temperature: float = 0.0,
) -> tuple[ChatAnthropic, str]:
    """Build a ChatAnthropic and return it alongside the session id used.

    Defaults to temperature=0 (greedy decoding) because the dominant workload
    is structured output — tool-call argument JSON, SQL, the checker's
    rewrite-or-echo decision. Sampling diversity at those points is pure
    noise that produces hallucinated columns, malformed tool arguments, or
    flaky test runs. The answer node opts back into modest temperature via
    `graph.ANSWER_TEMPERATURE` (bound per-call), so NL replies don't read
    like a court transcript.

    Sends two gateway-only headers on every request (yallmap strips them before
    forwarding upstream):
      - `x-session-id` — yallmap mirrors as the `session.id` OTel attribute,
        so each REPL run is filterable in Langfuse.
      - `x-capture-content: true` — opts in to per-request capture of
        `gen_ai.prompt` / `gen_ai.completion` on the span, so prompts and
        completions show up in the Langfuse trace view. Disable with
        CAPTURE_LLM_CONTENT=false for sensitive runs."""
    session_id = session_id or make_session_id()
    capture = os.getenv("CAPTURE_LLM_CONTENT", "true").lower() == "true"
    headers = {"x-session-id": session_id}
    if capture:
        headers["x-capture-content"] = "true"
    # Streaming has two wins here: (1) upstream sends response headers as soon
    # as inference starts, so yallmap's headersTimeout doesn't fire while a
    # slow local model is still generating; (2) the REPL gets live token
    # output. .invoke() still returns a complete AIMessage; streaming is an
    # internal detail of the langchain-anthropic ↔ Anthropic-SDK plumbing.
    llm = ChatAnthropic(
        model=model or os.getenv("MODEL", DEFAULT_MODEL),
        default_headers=headers,
        streaming=True,
        temperature=temperature,
    )
    return llm, session_id
