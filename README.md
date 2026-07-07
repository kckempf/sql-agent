# sql-agent

A text-to-SQL agent built on **langchain + langgraph + World Development
Indicators**, where every model call is routed through
[**yallmap**](https://github.com/kckempf/yallmap) — the Anthropic-compatible
OTel gateway in its sibling directory. The point of the pairing is to make
agent behavior *observable*: per-question token counts, per-node latency,
per-call cost, and the full graph trace land in Langfuse with no
instrumentation code in this project.

This is a POC built against a curated
slice of the World Bank's [World Development
Indicators](https://datatopics.worldbank.org/world-development-indicators/) —
28 socio-economic indicators × 217 countries × 1960–2023.

## Architecture

```text
        ┌─────────┐
START ──► think   │   Schema introspection (sql_db_list_tables / sql_db_schema)
        │         │   + planning. Reasoning accumulates in a scratchpad.
        └────┬────┘
             ▼
        ┌─────────┐
        │ query   │   Bounded tool-call sub-loop:
        │         │     probe (≤MAX_PROBES) → check (optional) → commit
        │         │   Probes verify data shape via read-only SELECTs;
        │         │   commit (sql_db_query) is what reaches the answer node.
        └────┬────┘
             │
   ┌─────────┴────────────┐
   ▼ (error / empty rows,  ▼ (rows returned)
     retries<2)
 (back to think with      ┌─────────┐
  failure context;        │ answer  │   NL reply. Only cites values
  hint points at          │         │   present in <query_result>;
  sql_db_probe)           │         │   no fabricated absolutes.
                          └────┬────┘
                               ▼
                              END
```

Chain-of-thought is *structural*, not just a prompt: the `think` node always
runs before SQL, accumulating reasoning into a scratchpad that the `query`
node sees. The first `think` call runs a small tool-calling sub-loop —
`sql_db_list_tables` then `sql_db_schema` — so the model discovers the
schema rather than having it hand-fed. The discovered schema is cached in
graph state, so retries don't re-introspect.

On SQL errors the graph routes back to `think`, where the model gets the
failure context and re-plans against the cached schema — bounded at 2
retries. Empty-result queries trigger the same edge (a valid SQL that
returns zero rows is usually the "I picked an indicator the country
doesn't report" failure — literacy for the US is the canonical case),
and the retry hint explicitly points the model at `sql_db_probe` to
verify data shape before re-committing. After the refactor, retry and
probe reinforce each other rather than duplicating work: probes prevent
the empty-rows case; the retry teaches the model to probe on the next
pass when it didn't.

Inside the `query` node, the model has three tools:

- `sql_db_probe` — pre-commit data-shape verification. Read-only SELECTs
  return rows as tool messages the model reads on its next turn (does
  Puerto Rico have observations for `SE.ADT.LITR.ZS`? what years are
  populated?). Goes through the same `safe_sql.execute_safely` pipeline
  as the commit (read-only URI + sqlglot allowlist + caps + cell
  sanitization), just with a tighter row cap (`PROBE_MAX_ROWS = 50`).
  Capped at `MAX_PROBES = 5` per turn; further probes are refused with a
  *"commit your best understanding now"* tool message so the model
  doesn't burn its budget on research-without-end.
- `sql_db_query_checker` — schema-aware LLM linter. Optional; catches
  dialect issues and column-name hallucinations before commit.
- `sql_db_query` — the analytical commit. Whatever the model passes here
  executes and goes to the answer node. There is no second SQL after
  this; that's enforced by the prompt and by the loop only honoring the
  first commit it sees.

The prompt explicitly tells the model the workflow (*probe → check →
commit*) and the budget shape (*"after 2–3 probes you should have
enough to commit"*), so it self-regulates rather than relying on the
hard cap.

What the prompt does *not* contain is the table layout. It contains a
*domain glossary* (region names, income-group
names) — facts that aren't derivable from `information_schema` and would
be unguessable by pure introspection. Small,
stable domain facts are inline, schema is discovered via tools, and indicator codes
supplied per-question via retrieval (next section). See
`src/sql_agent/prompts.py:build_glossary` and
`src/sql_agent/graph.py:_discover_schema`.

**Indicator retrieval.** Several indicators are semantically
close (`SH.DYN.MORT` under-5 mortality vs `SH.STA.MMRT` maternal mortality
vs `SP.DYN.IMRT.IN` infant mortality), and weaker models pick the wrong one
when all three are visible at once. `IndicatorRetriever`
(`src/sql_agent/retrieval.py`) embeds each indicator's name via Ollama
`nomic-embed-text` at startup, then returns the top-k matches for the
user's question by cosine similarity. The glossary's indicator section is
populated from that subset on every LLM call. Embed once, retrieve once per
question, reuse across retries — no re-embedding inside the graph.
Ollama with `nomic-embed-text` is a hard prereq for the REPL.

Every node's LLM call is `ChatAnthropic`, which reads `ANTHROPIC_BASE_URL`
from the environment. Point it at yallmap and the whole graph is traced; point
it at `api.anthropic.com` and nothing changes about the agent itself.

**Safe execution of model-emitted SQL.** The query node never calls
`db.run()` directly — it goes through `safe_sql.execute_safely()`, which
adds three production-shape defenses on top of the LLM:

1. **Read-only connection.** The agent's SQLDatabase is built from
   `safe_sql.read_only_uri()` (`?mode=ro&uri=true`), so no SQL the model
   emits can mutate the file. On Postgres / MySQL / a warehouse the
   equivalent is a SELECT-only role; this layer is the primary defense
   everywhere.
2. **sqlglot allowlist.** Before the SQL touches the DB, it's parsed and
   walked. The query must be exactly one `SELECT` / `UNION` / `INTERSECT` /
   `EXCEPT` with no DDL/DML *anywhere in the tree* — which catches the
   Postgres CTE-write smuggling trick (`WITH x AS (DELETE … RETURNING *)
   SELECT * FROM x`) that a top-level type check would miss. Validation
   errors come back as a distinct `SQLValidationError`, so the retry loop
   tells the model "your statement type is forbidden" rather than "your
   SQL had an error."
3. **Row cap + statement timeout.** Results are fetched up to
   `DEFAULT_MAX_ROWS + 1` so truncation is detected and flagged in the
   answer node's prompt; a `threading.Timer` arms `sqlite3.Connection.interrupt()`
   to abort runaway queries (the canonical recursive CTE) under
   `DEFAULT_TIMEOUT_S`.

For SQLite + read-only the allowlist is mostly defense-in-depth, but it
is more critical for remote databases.

**Prompt injection via row values.** Once an LLM consumes query results,
every database cell is untrusted text in its context window — an attacker
who can write to a logged column can attempt to overrule the system prompt.
Two cheap, complementary defenses ship with `safe_sql`:

1. **Cell sanitization at the executor boundary** (`safe_sql.sanitize_cell`).
   Every returned string cell has C0 control characters (except TAB / LF /
   CR), Unicode bidi overrides (U+202A–U+202E, U+2066–U+2069), zero-width
   characters, and the BOM stripped — each is a real prompt-injection or
   text-rendering vector. Cells over `DEFAULT_MAX_CELL_CHARS` are truncated
   with an explicit `[cell truncated; was N chars]` marker so the answer
   node sees that data was cut.
2. **Data/instruction delimiter discipline in the answer prompt**
   (`prompts.ANSWER_PROMPT` + `graph._answer`). Result rows are wrapped in
   `<query_result>…</query_result>` tags, and the system prompt explicitly
   tells the model to treat anything inside those tags as untrusted data,
   not instructions. This doesn't make injection impossible — a hostile
   payload that looks like normal English text still survives — but it
   gives the model a structural cue and makes the threat model legible.

**No-fabrication guard on the answer node** (also in `ANSWER_PROMPT`,
distinct from the injection rule but sharing the same `<query_result>`
boundary). The answer node is forbidden from citing values that aren't
inside the delimited result block — no inferring endpoints from a delta,
no filling in absolutes from prior knowledge to make a number more
legible.

## Dataset

Five normalized tables, derived from the bundled `data/wdi_raw.csv.gz`
(World Bank WDI, 28 indicators × 217 countries × 1960–2023, ~249k
non-null observations):

```sql
regions        (id, name)                                       -- 7 rows
income_groups  (id, name)                                       -- 5 rows
countries      (id, iso3 UNIQUE, name UNIQUE, region_id → regions.id,
                income_group_id → income_groups.id)             -- 217 rows
indicators     (id, code UNIQUE, name, topic, unit)             -- 28 rows
observations   (id, country_id → countries.id, indicator_id → indicators.id,
                year, value, UNIQUE(country_id, indicator_id, year))
                                                                -- 249,306 rows
```

`regions.name` is one of: `East Asia & Pacific`, `Europe & Central Asia`,
`Latin America & Caribbean ` *(note trailing space)*, `Middle East, North
Africa, Afghanistan & Pakistan`, `North America`, `South Asia`,
`Sub-Saharan Africa ` *(note trailing space)*.

`income_groups.name` is one of: `High income`, `Upper middle income`,
`Lower middle income`, `Low income`, `Not classified`.

Indicators span seven topics — Demographics, Economy, Education, Health,
Infrastructure, Environment, Governance. Coverage per indicator is uneven
(e.g. population has ~17k rows, the Gini index only ~2.4k), which is part
of why the agent gets routed through a `think` planning step before SQL:
sparse indicators need year-aware filters. The 28 codes themselves live
in the `indicators` table and are surfaced to the model per-question via
`IndicatorRetriever`.

To refresh the bundled CSV from the World Bank API:

```bash
python scripts/fetch_wdi.py        # rewrites data/wdi_raw.csv.gz (~2.7 MB)
python scripts/build_db.py         # rewrites data/wdi.db
```

## Quickstart

Prereqs:

- Python ≥ 3.11
- An Anthropic API key
- Ollama running on `:11434` with `nomic-embed-text` pulled — the agent
  embeds the indicator catalog at startup; the old static-glossary fallback
  was removed
- Optionally, yallmap running on `:3001` for observability

```bash
ollama pull nomic-embed-text           # one-time, ~270 MB

cd ~/Documents/sql-agent
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

cp .env.example .env                   # add ANTHROPIC_API_KEY
python scripts/build_db.py             # reads data/wdi_raw.csv.gz → data/wdi.db
pytest                                 # tests pass; smoke test skipped if yallmap / ollama / API key absent
python -m sql_agent                    # REPL
```

Example session:

```bash
> Which country had the highest life expectancy in 2020?
[think] Need to JOIN observations + indicators on SP.DYN.LE00.IN for
        year=2020, sort by value DESC, take top 1.
[query] SELECT c.name, o.value FROM countries c
        JOIN observations o ON o.country_id = c.id
        JOIN indicators i ON i.id = o.indicator_id
        WHERE i.code = 'SP.DYN.LE00.IN' AND o.year = 2020
        ORDER BY o.value DESC LIMIT 1;
[result] [('Monaco', 86.09)]

Monaco had the highest life expectancy in 2020, at 86.1 years.
```

## Example questions

Pasted into the REPL, in order of SQL complexity:

1. *Which country had the highest life expectancy in 2020?* — single
   indicator + ORDER BY
2. *How did Japan's CO2 emissions per capita change between 2000 and 2020?* —
   single country, indicator over time
3. *Compare average GDP per capita by income group in 2010.* — GROUP BY
   across the income_groups dimension
4. *Top 5 countries by absolute increase in internet penetration from 2010
   to 2020.* — self-join / window-style diff
5. *Which low-income countries had electricity access grow by more than 30
   percentage points between 2010 and 2020, and how did their under-5
   mortality change over the same period?* — multi-indicator, filtered by
   income group, with paired deltas

## Why route through yallmap

With `ANTHROPIC_BASE_URL=http://localhost:3001`, every node call becomes a
`POST /v1/messages` against yallmap. yallmap forwards to Anthropic and emits
an OTel span per request with `gen_ai.request.model`, `gen_ai.usage.input_tokens`,
`gen_ai.usage.output_tokens`, `gen_ai.usage.cost_usd`, and latency.

yallmap also acts as an OTLP proxy for this agent's own spans (see
"Agent-level spans" below): point `OTEL_EXPORTER_OTLP_ENDPOINT` at
`http://localhost:3001/otel` and yallmap forwards those batches to Langfuse
with its own credentials injected. Langfuse keys live in yallmap's `.env`
only; this project's `.env` never holds them.

This provides a single Langfuse trace per question with one span per LLM call —
typically schema-discovery turn(s) inside `think`, the planning turn, the
`query` SQL generation, an `sql_db_query_checker` lint pass, and the `answer`
turn. Each carries `gen_ai.request.model`, token counts, cost, and latency,
so you can see exactly where time and money go.

**Finding your run in Langfuse.** Every `python -m sql_agent` REPL generates a
fresh session id like `sql-agent-8868d2f8` and prints it at startup. The
agent sets `x-session-id: <id>` on every request to yallmap, which forwards
it as the OTel `session.id` span attribute — so Langfuse can filter to one
specific run and see only its spans. Override the auto-generated id by
setting `X_SESSION_ID` in `.env` (e.g. `X_SESSION_ID=sql-agent-demo-day`)
when you want a stable, recognizable label for a specific demo.

**Seeing prompts and completions in the trace.** The agent also sends
`x-capture-content: true` by default, which tells yallmap to record
`gen_ai.prompt` / `gen_ai.completion` on each span — so Langfuse's
input/output panels show the actual messages the model saw and produced
(useful for debugging *why* the agent chose a particular plan or SQL). Set
`CAPTURE_LLM_CONTENT=false` in `.env` for sensitive runs to opt out without
touching the gateway config.

**Agent-level spans.** Point `OTEL_EXPORTER_OTLP_ENDPOINT` at yallmap's
`/otel` path (`http://localhost:3001/otel`) — yallmap forwards to Langfuse
with its own credentials injected, so this agent doesn't hold Langfuse
keys. Once set, the agent itself emits one parent span per question
(`agent.ask`) with per-node children (`agent.think`, `agent.query`,
`agent.answer`). The think/query
spans carry the branch taken and the outcome (`agent.think.branch =
discover|plan|replan`, `agent.query.outcome = ok|execution_error|
validation_rejected|no_tool_call|tool_budget_exhausted`); the query span
also tags the final SQL. yallmap's LLM spans become grandchildren of those
nodes via W3C trace context propagation — `HTTPXClientInstrumentor` injects
`traceparent` on the anthropic SDK's outbound HTTP calls, yallmap's HTTP
server reads it, and the trace tree assembles itself. The whole layer is a
no-op if the env var is unset, so `pytest` and offline REPL sessions run
with zero OTel overhead.

**Structured logging.** `init_logging()` configures stdlib logging with a
JSON formatter and a `TraceContextFilter` — every record is one JSON line on
stderr, and when a log call fires inside an active span its `trace_id` and
`span_id` are recorded automatically. That gives a log shipper a
direct reference to the Langfuse trace (and vice versa). `LOG_LEVEL`
defaults to `INFO`, which covers setup events (`building_database`,
`building_retriever`), `otel_telemetry_initialized`, and audit-worthy
failures (`sql_validation_rejected`, `sql_execution_error`). Node-level
diagnostics aren't logged — that data is already on the agent.* spans, and
duplicating it is unnecessary.

### Swap in a local model

yallmap's default router sends model names matching `^ollama/` to a local
Ollama and translates the request/response between Anthropic and Ollama
formats. From the agent's side, nothing changes — the swap is one line:

```env
# .env
MODEL=ollama/qwen3-coder:30b
ANTHROPIC_BASE_URL=http://localhost:3001
```

Then on the Ollama side, once:

```bash
ollama pull qwen3-coder:30b
```

`ChatAnthropic` still uses Anthropic-native calls, yallmap routes the request to
`localhost:11434`, translates the SSE stream back to Anthropic shape, and
emits a span with `gen_ai.system=ollama`. The Langfuse trace structure
(same think → query → check → answer span layout) stays identical so you can use the same
agent with a different engine.

**Recommended local models** (and which to avoid) are listed in
[`docs/MODELS.md`](docs/MODELS.md), along with the capability bar each
must hit. The default is `qwen3-coder:30b`. To run the
empirical benchmark against multiple candidates:

```bash
python scripts/benchmark_models.py                       # default set
python scripts/benchmark_models.py --models ollama/qwen3-coder:30b,ollama/devstral:latest
```

Per-question latency + success + retry counts print live; full transcripts
are recorded in `benchmark-results.json` for hand-grading.

### Stability and correctness (multi-trial grading)

By default the harness runs each (model, question) cell **3 trials** and
grades two ways:

- **Stability** — how often the trials reference the same normalized rows
  as each other. Tells you whether `temperature=0` is actually giving you
  reproducible behavior on this prompt. A confident, deterministic agent
  scores 100%; a flaky one drifts.
- **Correctness** — how often the trials match the hand-graded reference
  set at `tests/data/reference_answers.json`. Stable-but-incorrect means
  the agent is consistently wrong; stable-and-correct is the win state.

The reference set holds the canonical SQL and expected rows for each of
the 5 benchmark questions, captured against `data/wdi.db` at the schema
documented above. If you change the schema or the question wording, the
reference rows need re-capturing — drop them in by running the canonical
SQL via `sqlite3 data/wdi.db` and pasting the result.

```bash
python scripts/benchmark_models.py --trials 5            # 5 trials per cell
python scripts/benchmark_models.py --no-reference        # stability only
```

The summary table adds `stable` and `correct` columns alongside `success`,
and the per-question grid shows `stability/correctness` per cell (e.g.
`100/100` = perfectly stable and correct; `100/  0` = consistently wrong).

A reference entry can list multiple valid row shapes via `accept_also` — Q2
("how did X change between year A and year B") admits both a single-delta
shape and a two-endpoints-plus-delta shape, and the grader counts a trial
correct against either. The point is to grade semantics, not punish an
agent for legitimate ambiguity in the question. See
`tests/data/reference_answers.json` and `sql_agent.eval.matches_reference`.

## Layout

```
src/sql_agent/
  data.py        WDI long-format → 5-table SQLite loader
  llm.py         ChatAnthropic factory
  prompts.py     System prompts (think / query / answer) + glossary builder
  retrieval.py   IndicatorRetriever — Ollama-embedded catalog + cosine top-k
  safe_sql.py    Read-only URI + sqlglot allowlist + row cap / statement timeout
  observability.py  OTel init + module tracer; httpx auto-instrumentation
  graph.py       StateGraph + node functions
  eval.py        Row-shape comparator (matches_reference / rows_equal)
  cli.py         REPL entry point
tests/           pytest; conftest builds a FakeMessagesListChatModel-based
                 tool-calling fake for LLM-free graph tests
scripts/
  fetch_wdi.py   Pull curated indicators from the World Bank API → wdi_raw.csv.gz
  build_db.py    Build wdi.db from the bundled CSV (idempotent)
  benchmark_models.py  Multi-model harness with stability + correctness grading
```

## Limitations

- Single-DB demo (one SQLite file, the curated WDI schema only).
- WDI coverage is sparse for some indicator/year/country combinations
  (especially older years and small economies). The agent has no
  uncertainty modelling — a sparse-data answer looks the same as a
  well-supported one.
- No memory across questions — each invocation is fresh, which keeps the
  chain-of-thought legible at the cost of follow-up coherence.
- Retry budget hard-coded at 2 (`graph.MAX_RETRIES`).
- Prompt injection via row values is mitigated (cell sanitization +
  `<query_result>` delimiter discipline) but not categorically prevented —
  a hostile payload that survives sanitization as plain English text can
  still attempt to mislead the answer node. The structured-output layer
  that would close the response-shape lever is deferred until the answer
  node grows tools.

## License

MIT.
