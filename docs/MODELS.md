# Supported models

This agent is built to target **open-weight local models** routed through
[yallmap](https://github.com/kckempf/yallmap) → [Ollama](https://ollama.com).
The architecture deliberately *does not* paper over weak models — instead,
it targets a capability bar and uses the benchmark below to decide which
models qualify.

## Capability bar

A model must hit *all four* of these to be considered supported:

1. **Emits proper structured `tool_calls`** when given a tool spec — not
   fence-block JSON in message content. The schema-discovery loop in
   `graph._discover_schema` depends on this.
2. **Follows "output only SQL" instructions** with reasonable consistency.
   Verbose chain-of-thought prose around the SQL is a signal of weakness.
3. **Maintains coherence across ~5 multi-turn LLM calls** (discovery + plan
   + query + check + answer). Losing context partway through breaks the
   retry loop.
4. **Generates reasonable SQLite-flavored SQL** on a 5-table normalized
   schema with the glossary's indicator codes. Hallucinating columns or
   `CORR()` (which SQLite doesn't have) blows past the retry budget.

The benchmark (`scripts/benchmark_models.py`) is the empirical test of these.

Top-k indicator retrieval via `IndicatorRetriever` runs on every question
by default — the glossary's indicator section is populated from the top-k
cosine-similar matches to the user's question, not from the full 28-code
list. Retrieval is unconditional; the no-retriever configuration was
removed once the A/B (see the README) showed it was strictly worse.
Ollama with `nomic-embed-text` is a hard prereq for running the agent.

## Current default

**`ollama/qwen3-coder:30b`** — Qwen's coder-specialized model, ~18 GB on disk,
trained for agentic coding workflows. Reliable structured tool calls, clean
SQL output, follows instructions well.

### Benchmark results (2026-06-25, M5 Max via yallmap + Ollama)

The benchmark output of record — re-run when the recommended set changes.
Numbers are grading the 5-question set × 3 trials per cell, with the
stability/correctness grader described in the README.

| Model | Success | Avg latency | Avg retries | Stable | Correct | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **qwen3-coder:30b** | **15/15** | **14.6 s** | **0.00** | **100%** | **100%** | Current recommended config. Top-k indicator retrieval keeps `SH.DYN.MORT` / `SH.STA.MMRT` from competing in the prompt. |
| qwen3-coder:30b (historical, pre-retrieval) | 15/15 | 15.6 s | 0.00 | 93% | 87% | Historical A/B baseline — no longer runnable from the codebase since the no-retriever path was removed. Retained as the measured evidence that motivated making retrieval unconditional. Q5 drops to 67/33 because under-5 vs. maternal mortality codes are both in the glossary; 2 of 3 trials pick wrong. Q1–Q4 still 100/100. |

Earlier model entries (qwen3:14b, gpt-oss:20b) were graded under the
pre-tool-call architecture and are not directly comparable to the current
agent. They need re-benchmarking before going back in this table.

The benchmark is the empirical gate; re-run it after any prompt or graph
changes to make sure the recommended set still passes.

## Recommended set

| Model | Size | Notes |
| --- | --- | --- |
| **`qwen3-coder:30b`** | ~18 GB | **Default.** 100/100 in the current recommended config; ~15 s per question; zero retries on successes. |
| `qwen3:14b` | ~9 GB | Smaller fallback under the pre-tool-call architecture; not re-benchmarked yet. |

## Untested but worth trying

These haven't been benchmarked here yet; capability is plausible but the
data isn't in.

| Model | Size | Why it might work |
| --- | --- | --- |
| `llama3.3:70b` | ~40 GB | Meta's industry-standard tool calling. Heavy — needs a Mac with ~48 GB+ unified memory. |
| `devstral:latest` | ~14 GB | Mistral-based, code-focused. |
| `granite3.3:8b` | ~5 GB | IBM, Apache 2.0, enterprise tool-use focus. Smallest of the candidates. |

## Models we don't recommend

These were tested under the pre-tool-call architecture (when SQL was
extracted from message content rather than committed via a typed
`sql_db_query` tool call) and fell below the capability bar:

- **`gpt-oss:20b`** — 0/5 in the prior benchmark. Emitted SQL interleaved
  with prose explanations, so SQL extracted from content was systematically
  malformed. The new architecture requires `tool_calls` for SQL commit, so
  the same prose-leak failure mode now manifests as the prose-only retry
  path (`_query` returns "model returned no tool call"); behavior is
  different but capability is still in question. Not re-benchmarked.
- **`qwen2.5-coder:14b`** — does not emit structured `tool_calls`; produces
  fence-block JSON in content. Incompatible with the current discovery and
  query loops, which both depend on real `tool_calls`.
- **`qwen3:8b`** — emits verbose chain-of-thought reasoning around SQL even
  when told to output only SQL; gets stuck in tool-call loops on repeated
  identical args; produces inconsistent SQL across runs of the same question.

## Running the benchmark

```bash
# yallmap up, Ollama up, target models pulled
cd ~/Documents/sql-agent
python scripts/benchmark_models.py

# Custom set of models
python scripts/benchmark_models.py --models ollama/qwen3-coder:30b,ollama/devstral:latest

# Subset of questions (1-5, see the QUESTIONS constant)
python scripts/benchmark_models.py --questions 1,3,5

# Custom output path
python scripts/benchmark_models.py --output runs/2026-06-25-evening.json
```

Each run produces:

- **Live console output** — per-question success/failure, latency, retry count.
- **`benchmark-results.json`** — full per-question transcript (answer, SQL,
  scratchpad) for hand-grading correctness.
- **Per-model summary table** at the end.
- **Langfuse traces** — each run uses a fresh `session.id` like
  `sql-agent-<uuid8>`, so individual runs are filterable in Langfuse for
  deeper analysis (per-node latency, token usage, cost).

## Adding a new model to the supported set

1. Pull it: `ollama pull <model>`.
2. Add it to the benchmark default list in `scripts/benchmark_models.py`
   (`DEFAULT_MODELS`).
3. Run the benchmark. Read the JSON output, hand-grade the correctness of
   each answer.
4. If it passes the capability bar empirically (≥4/5 questions correct, no
   timeouts, reasonable latency), add a row to the table above with notes.
