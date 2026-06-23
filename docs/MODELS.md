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

## Current default

**`ollama/qwen3-coder:30b`** — Qwen's coder-specialized model, ~18 GB on disk,
trained for agentic coding workflows. Reliable structured tool calls, clean
SQL output, follows instructions well.

### Benchmark results (2026-06-23, M5 Max via yallmap + Ollama)

The benchmark output of record — re-run when the recommended set changes.

| Model | Success | Avg latency | Avg retries | Notes |
| --- | --- | --- | --- | --- |
| **qwen3-coder:30b** | **4/5** | **15.7 s** | **0.00** | Fastest + cleanest. Q5 failure was an infra hiccup (Ollama transient error, fallback chain landed on placeholder Anthropic key — not a model failure). |
| qwen3:14b | 4/5 | 114.4 s | 0.40 | Works but 7× slower than the coder variant. Q5 failed with retry budget exhausted: emitted a multi-CTE statement with prose between the CTEs that the extractor couldn't put back together. |
| gpt-oss:20b | 0/5 | 56.4 s | 2.00 | **Below the bar.** Emits SQL inline with prose explanations ("Then we need `JOIN ...`"), so the extracted SQL is consistently missing its leading `SELECT` clause. Hits retry budget on every question. |

The benchmark is the empirical gate; re-run it after any prompt or graph
changes to make sure the recommended set still passes.

## Recommended set

| Model | Size | Notes |
| --- | --- | --- |
| **`qwen3-coder:30b`** | ~18 GB | **Default.** 4/5 on the benchmark, ~15s per question, zero retries on successes. |
| `qwen3:14b` | ~9 GB | Smaller fallback. Works for 4/5 but ~115s avg — too slow for an interactive REPL. Reach for it only when RAM headroom rules out qwen3-coder. |

## Untested but worth trying

These haven't been benchmarked here yet; capability is plausible but the
data isn't in.

| Model | Size | Why it might work |
| --- | --- | --- |
| `llama3.3:70b` | ~40 GB | Meta's industry-standard tool calling. Heavy — needs a Mac with ~48 GB+ unified memory. |
| `devstral:latest` | ~14 GB | Mistral-based, code-focused. |
| `granite3.3:8b` | ~5 GB | IBM, Apache 2.0, enterprise tool-use focus. Smallest of the candidates. |

## Models we don't recommend

These were tested and fell below the capability bar:

- **`gpt-oss:20b`** — 0/5 in our benchmark. Emits SQL interleaved with
  prose explanations ("We need to JOIN ..."), so by the time `_extract_sql`
  pulls SQL out of the response, the SELECT clause has been left behind in
  the prose. Verbose-CoT-as-output is a fundamental mismatch for this agent.
- **`qwen2.5-coder:14b`** — does not emit structured `tool_calls`; produces
  fence-block JSON in content. The discovery loop silently no-ops.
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
python scripts/benchmark_models.py --output runs/2026-06-23-evening.json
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
