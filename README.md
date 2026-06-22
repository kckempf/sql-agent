# sql-agent

A text-to-SQL agent built on **langchain + langgraph + World Development
Indicators**, where every model call is routed through
[**yallmap**](https://github.com/kckempf/yallmap) — the Anthropic-compatible
OTel gateway in its sibling directory. The point of the pairing is to make
agent behavior *observable*: per-question token counts, per-node latency,
per-call cost, and the full graph trace land in Langfuse with no
instrumentation code in this project.

Modelled on the resume bullet "Presented a POC for an AI-powered SQL query tool
that uses plain language to query a data store, using python, langchain/langgraph,
and chain-of-thought pattern." This is that POC, rebuilt against a curated
slice of the World Bank's [World Development
Indicators](https://datatopics.worldbank.org/world-development-indicators/) —
28 socio-economic indicators × 217 countries × 1960–2023.

## Architecture

```
        ┌─────────┐
START ──► think   │   LLM reads question + schema, writes plan to scratchpad
        └────┬────┘
             ▼
        ┌─────────┐
        │ query   │   LLM crafts SQL; SQLDatabase.run() executes it
        └────┬────┘
             │
   ┌─────────┴─────────┐
   ▼ (error, retries<2) ▼ (ok)
 (back to think)    ┌─────────┐
                    │ answer  │   LLM turns rows into natural-language reply
                    └────┬────┘
                         ▼
                        END
```

Chain-of-thought is *structural*, not just a prompt: the `think` node always
runs before SQL, accumulating reasoning into a scratchpad that the `query`
node sees. On SQL errors the graph routes back to `think`, where the model
gets the failure context and re-plans — bounded at 2 retries.

Every node's LLM call is `ChatAnthropic`, which reads `ANTHROPIC_BASE_URL`
from the environment. Point it at yallmap and the whole graph is traced; point
it at `api.anthropic.com` and nothing changes about the agent itself.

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
sparse indicators need year-aware filters. The full list of codes (used
verbatim by the agent) lives in `src/sql_agent/prompts.py:SCHEMA_DESC`.

To refresh the bundled CSV from the World Bank API:

```bash
python scripts/fetch_wdi.py        # rewrites data/wdi_raw.csv.gz (~2.7 MB)
python scripts/build_db.py         # rewrites data/wdi.db
```

## Quickstart

Prereqs: Python ≥ 3.11, an Anthropic API key, and (optionally) yallmap running
on `:3001`.

```bash
cd ~/Documents/sql-agent
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

cp .env.example .env                   # add ANTHROPIC_API_KEY
python scripts/build_db.py             # reads data/wdi_raw.csv.gz → data/wdi.db
pytest                                 # tests pass; smoke test skipped if yallmap down
python -m sql_agent                    # REPL
```

Example session:

```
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

The payoff: a single Langfuse trace per question with three sibling spans
(`think`, `query`, `answer`), showing exactly where tokens and time are going.
That visibility is most of what makes an agent debuggable in production.

Set `X_SESSION_ID` in `.env` (and have the agent forward it as `x-session-id`)
to thread per-conversation traces in Langfuse — useful once you've added
multi-turn memory.

### Swap in a local model

yallmap's default router sends model names matching `^ollama/` to a local
Ollama and translates the request/response between Anthropic and Ollama
formats. From the agent's side, nothing changes — the swap is one line:

```env
# .env
MODEL=ollama/qwen2.5-coder:14b
ANTHROPIC_BASE_URL=http://localhost:3001
```

Then on the Ollama side, once:

```bash
ollama pull qwen2.5-coder:14b
```

`ChatAnthropic` keeps speaking Anthropic; yallmap routes the request to
`localhost:11434`, translates the SSE stream back to Anthropic shape, and
emits a span with `gen_ai.system=ollama`. The Langfuse trace structure
(three sibling spans for `think`/`query`/`answer`) stays identical, which
makes it a fair side-by-side: same agent, same observability, different
engine.

Suggested local picks on an Apple Silicon box (in rough order for this
workload):

- `qwen2.5-coder:14b` — strongest SQL of the small models; the default.
- `qwen3:8b` — has thinking mode built in, so the `think` node reads more
  like real reasoning.
- `deepseek-r1:14b` (distilled) — reasoning-tuned; verbose CoT, weaker
  raw SQL than Qwen Coder.
- `granite3.1-dense:8b` — IBM, Apache 2.0, purpose-built for code.

## Layout

```
src/sql_agent/
  data.py        WDI long-format → 5-table SQLite loader
  llm.py         ChatAnthropic factory
  prompts.py     System prompts (think / query / answer) + schema description
  graph.py       StateGraph + node functions
  cli.py         REPL entry point
tests/           pytest, with FakeListChatModel for LLM-free graph tests
scripts/
  fetch_wdi.py   Pull curated indicators from the World Bank API → wdi_raw.csv.gz
  build_db.py    Build wdi.db from the bundled CSV (idempotent)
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
- The agent has no SQL injection concerns *for this demo* (read-only SQLite,
  not exposed over the network); don't lift this directly onto a production DB
  without sandboxing the executor.

## License

MIT.
