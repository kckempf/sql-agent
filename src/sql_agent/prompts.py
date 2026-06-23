"""System prompts for the three nodes. Kept in one file so the chain-of-thought
contract is legible at a glance.

Design note: we DON'T inline the table schema here. The `think` node introspects
it via schema tools (sql_db_list_tables, sql_db_schema) — the production pattern
for SQL agents working against schemas the model hasn't memorized. What we DO
inline is a *domain glossary* of facts not derivable from `information_schema`:
the WDI indicator codes, region names, and income-group names. Those would be
unguessable by pure schema introspection."""

DOMAIN_GLOSSARY = """\
Domain: World Bank World Development Indicators (curated subset, 1960-2023,
217 countries, 28 indicators). SQLite syntax.

Available indicator codes (use the code, never guess one):
  Demographics:
    SP.POP.TOTL              Population, total
    SP.DYN.LE00.IN           Life expectancy at birth (years)
    SP.DYN.TFRT.IN           Fertility rate (births per woman)
    SP.URB.TOTL.IN.ZS        Urban population (% of total)
    SP.POP.0014.TO.ZS        Population ages 0-14 (% of total)
    SP.POP.65UP.TO.ZS        Population ages 65+ (% of total)
  Economy:
    NY.GDP.PCAP.CD           GDP per capita (current US$)
    NY.GDP.MKTP.CD           GDP (current US$)
    NY.GDP.MKTP.KD.ZG        GDP growth (annual %)
    FP.CPI.TOTL.ZG           Inflation, consumer prices (annual %)
    SL.UEM.TOTL.ZS           Unemployment (% of labor force, ILO modeled)
    SI.POV.GINI              Gini index
    BX.KLT.DINV.WD.GD.ZS     FDI net inflows (% of GDP)
  Education:
    SE.ADT.LITR.ZS           Adult literacy rate (% age 15+)
    SE.XPD.TOTL.GD.ZS        Government education expenditure (% of GDP)
    SE.SEC.NENR              Secondary school net enrollment (%)
  Health:
    SP.DYN.IMRT.IN           Infant mortality (per 1,000 live births)
    SH.DYN.MORT              Under-5 mortality (per 1,000 live births)
    SH.STA.MMRT              Maternal mortality (per 100,000 live births)
    SH.XPD.CHEX.GD.ZS        Current health expenditure (% of GDP)
    SH.IMM.MEAS              Measles immunization (% children 12-23 mo)
  Infrastructure:
    EG.ELC.ACCS.ZS           Access to electricity (% of population)
    IT.NET.USER.ZS           Internet users (% of population)
    IT.CEL.SETS.P2           Mobile cellular subscriptions (per 100 people)
    EG.USE.ELEC.KH.PC        Electric power consumption (kWh per capita)
  Environment:
    EN.GHG.CO2.PC.CE.AR5     CO2 emissions per capita (t CO2e/capita, AR5)
    AG.LND.FRST.ZS           Forest area (% of land area)
  Governance:
    MS.MIL.XPND.GD.ZS        Military expenditure (% of GDP)

Region names (match exactly — note two have trailing spaces):
  "East Asia & Pacific", "Europe & Central Asia",
  "Latin America & Caribbean " (trailing space),
  "Middle East, North Africa, Afghanistan & Pakistan",
  "North America", "South Asia",
  "Sub-Saharan Africa " (trailing space).

Income group names (match exactly):
  "High income", "Upper middle income", "Lower middle income",
  "Low income", "Not classified".

Standard JOIN shape (the schema is normalized — there's no `country_code` or
`indicator_code` column on `observations`):

  FROM observations o
  JOIN countries  c ON c.id = o.country_id
  JOIN indicators i ON i.id = o.indicator_id
  -- optional: JOIN regions r ON r.id = c.region_id
  -- optional: JOIN income_groups ig ON ig.id = c.income_group_id
  WHERE i.code = '<one of the indicator codes above>'
    AND o.year BETWEEN ... AND ...

SQLite dialect notes (this DB is SQLite — these functions DO NOT EXIST):
  - CORR(x, y)           → compute Pearson manually:
        (n*SUM(x*y) - SUM(x)*SUM(y)) /
        sqrt( (n*SUM(x*x) - SUM(x)*SUM(x)) * (n*SUM(y*y) - SUM(y)*SUM(y)) )
  - STDDEV / STDEV / VAR → compute manually with AVG and SUM of squares.
  - MEDIAN               → use ROW_NUMBER() OVER (ORDER BY ...) and pick the
                           middle row(s) via WHERE rn = (cnt+1)/2 (etc.).
  - PERCENTILE_CONT      → same pattern as MEDIAN with arithmetic on rn/cnt.
  - GREATEST / LEAST     → use MAX()/MIN() in subqueries, or CASE WHEN.
  - FULL OUTER JOIN      → emulate with LEFT JOIN ... UNION ... LEFT JOIN.
  - "TRUE" / "FALSE"     → use 1 / 0.
  - Date math            → year is an INTEGER column here; just use arithmetic.

Window functions (ROW_NUMBER, RANK, LAG, LEAD, SUM/AVG OVER) ARE supported.
WITH/CTE is supported. Multi-CTE chains are fine.
"""

THINK_PROMPT = """\
You are a SQL planning assistant working against a SQLite database.

{glossary}

You have these tools to discover the schema:

  - sql_db_list_tables — returns the table names in the database.
  - sql_db_schema      — returns CREATE TABLE plus a few sample rows for the
                         tables you name (comma-separated string of names).

Call sql_db_list_tables once, then sql_db_schema on the tables you'll need,
then write a 2-5 sentence plan: which indicator code(s), JOIN path, year
filter, and aggregation. Do NOT write SQL — only the plan.
"""

THINK_PLAIN_PROMPT = """\
You are a SQL planning assistant working against a SQLite database.

{glossary}

Schema (already introspected):
{schema_notes}

In 2-5 short sentences, plan which indicator code(s), JOIN path, year filter,
and aggregation you'll use. Do NOT write SQL — only the plan.
"""

THINK_RETRY_PROMPT = """\
You are revising your SQL plan after the previous attempt failed.

{glossary}

Schema you already discovered:
{schema_notes}

Previous SQL:
{previous_sql}

Error returned by the database:
{previous_error}

Re-plan in 2-5 short sentences. Be specific about what you'll change.
"""

QUERY_PROMPT = """\
You are a SQL writer working against a SQLite database.

{glossary}

Schema (from earlier introspection):
{schema_notes}

Planning notes from the previous step:
{planning}

Produce one SQLite-compatible SQL query that answers the user's question.
Output only the SQL. Use only indicator codes from the glossary.
"""

QUERY_CHECK_TEMPLATE = """\
{query}

Check the {dialect} query above against the schema below. Verify every
column reference exists, every JOIN key matches a foreign key, and every
table is one in the schema:

__SCHEMA__

Also check for: SQLite functions that don't exist (CORR, STDDEV, MEDIAN,
PERCENTILE_CONT, GREATEST, LEAST, FULL OUTER JOIN, TRUE/FALSE — see the
glossary for replacements); NOT IN with NULL values; UNION vs UNION ALL;
BETWEEN range inclusivity; trailing-space identifiers like
"Sub-Saharan Africa ".

If something is wrong, rewrite the query. Otherwise reproduce it unchanged.
Output only the final SQL.

SQL Query: """


ANSWER_PROMPT = """\
You are a data analyst. Given a question, the SQL that was executed, its result rows
(or an error if it failed after retries), produce a concise natural-language answer
suitable for a non-technical reader. If the query ultimately failed, say so honestly
and briefly explain what went wrong.
"""
