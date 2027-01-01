# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt text shared outside the ReAct agent's own prompts."""

# Functions the LLM reaches for (Postgres / Snowflake / BigQuery / PostGIS
# habits) that are absent from the stdlib SQLite build used at execution time.
# Math builtins (sin/cos/acos/radians/sqrt/pi/pow/ln/log/exp/mod/…) ARE
# available, so distance math can be written by hand.
_SQLITE_DIALECT_RULES = (
    "**SQLite-specific (STRICT — these will error at execution)**\n"
    "- No LEAST / GREATEST. Use scalar MIN(a, b, …) / MAX(a, b, …) instead.\n"
    "- No spatial / PostGIS functions (ST_Distance, ST_X, ST_Y, ST_DWithin, "
    "POINT, distance(), …). Compute great-circle distance by hand with the "
    "Haversine formula using sin/cos/acos/radians/sqrt (all available).\n"
    "- No statistical aggregates (STDDEV, STDDEV_POP, VARIANCE, VAR_POP, "
    "PERCENTILE_CONT, PERCENTILE_DISC, MEDIAN, CORR, REGR_*). Derive them with "
    "plain arithmetic (AVG, SUM, COUNT, window functions).\n"
    "- No STRING_AGG / ARRAY_AGG — use GROUP_CONCAT. No generate_series.\n"
    "- No EXTRACT(...) / DATE_TRUNC / DATE_PART / AGE / NOW() / INTERVAL "
    "literals. Use strftime(), date(), datetime() for all date/time work.\n"
    "- No :: casts and no ILIKE. Use CAST(x AS type); LIKE is case-insensitive "
    "for ASCII.\n"
    "- Coordinates and other composite columns are stored as TEXT, not JSON or "
    "arrays. Do NOT use json_extract on non-JSON text — inspect the value shape "
    "and parse with substr()/instr()/CAST as needed.\n"
    "- Prefer built-in aggregate/math functions and window functions only.\n\n"
)


# Snowflake folds unquoted identifiers to UPPERCASE. Datasets loaded from
# BigQuery/Google-public-data (e.g. Spider2 PATENTS) keep their original
# lowercase, case-sensitive column names, so an unquoted/upper reference raises
# "invalid identifier". Nested BigQuery RECORD/REPEATED fields land as VARIANT
# arrays that need LATERAL FLATTEN to unnest.
_SNOWFLAKE_DIALECT_RULES = (
    "**Snowflake-specific (STRICT — these OVERRIDE the generic syntax bans above)**\n"
    "- The general rule against `::` casts and LATERAL joins does NOT apply here: "
    "Snowflake REQUIRES `::type` casts and `LATERAL FLATTEN` to read VARIANT data.\n"
    "- Identifiers are CASE-SENSITIVE when quoted, and Snowflake folds unquoted "
    "names to UPPERCASE. The schema above lists the real stored names. Wrap every "
    "table and column identifier in double quotes using the EXACT case shown, e.g. "
    '`SELECT t."publication_number" FROM "PATENTS"."PUBLICATIONS" AS t`. '
    "Never reference a lowercase column unquoted — it will fail as 'invalid identifier'.\n"
    "- Aliases you define may stay unquoted; only real table/column names need the "
    "exact-case double quotes.\n"
    "- VARIANT / ARRAY / OBJECT columns hold nested (semi-structured) data. To read "
    "fields inside them, use LATERAL FLATTEN: "
    '`FROM "T", LATERAL FLATTEN(input => "T"."assignee_harmonized") f` then '
    'access `f.value:"name"::string`. Selecting a VARIANT column directly returns '
    "the whole JSON, not scalar fields.\n"
    "- Use `:` / `[...]` path syntax for OBJECT fields and `::type` casts on the "
    'extracted values (e.g. `f.value:"name"::string`).\n'
    "- Date columns loaded from BigQuery are often integer epoch/`YYYYMMDD` NUMBERs, "
    "not DATE types — check the sample values and cast/parse accordingly.\n\n"
)


_POSTGRES_DIALECT_RULES = (
    "**PostgreSQL-specific (STRICT — these will error at execution)**\n"
    "- WHERE and HAVING cannot reference SELECT aliases. Repeat the full expression or wrap in a subquery/CTE.\n"
    "- GROUP BY cannot reference SELECT aliases. Repeat the full expression "
    "(including CASE WHEN blocks) in GROUP BY, or wrap the query in a subquery/CTE.\n"
    "- The JSONB ->> operator always returns TEXT, even for JSON numbers. Whenever a JSONB "
    "field holds a numeric metric, score, count, percentage, or measurement, you MUST cast "
    "the ->> expression to NUMERIC (e.g. CAST(col->'a'->>'b' AS NUMERIC)) in SELECT as well "
    "as in WHERE/ORDER BY — never project a numeric JSONB field as raw text.\n"
    "- In PostgreSQL, AVG() and arithmetic (+, -, *, /) on REAL/DOUBLE PRECISION columns "
    "return floating-point (double precision); wrap computed AVG() and arithmetic metric "
    "projections in CAST(... AS NUMERIC) so fractional metrics are returned as NUMERIC.\n"
    "- Postgres folds unquoted identifiers to lowercase. If a table or column name shown in "
    "AVAILABLE TABLES / KNOWN COLUMN MAPPINGS contains any uppercase letter, wrap it in double "
    "quotes using the EXACT case shown — leaving it unquoted silently resolves to the wrong "
    "(lowercase) relation and errors as 'does not exist'. All-lowercase names need no quoting.\n\n"
)


# MySQL's ``/`` never truncates to an integer: it returns a DECIMAL with
# div_precision_increment (by default 4, and Auto Ontology's MySQL connector
# leaves it there) more decimal places than the dividend (integer
# division is the separate DIV operator). So the generic "cast to REAL before
# dividing" rule only adds casts here, and the model's MySQL cast of choice,
# DECIMAL(p, s), changes the digits of the result. Exact graders compare
# values as strings (BEAVER's ex_acc: 150.250000 != 150.25), so a cast result
# fails even when the query is otherwise right. The one cast worth keeping
# widens a small ratio a subquery or CTE stores, which keeps only those 4
# places and divides as zero later; within one expression MySQL keeps the
# precision itself.
_MYSQL_DIALECT_RULES = (
    "**MySQL-specific (these OVERRIDE the generic rules above)**\n"
    "- `/` never truncates in MySQL: integer / integer returns a DECIMAL with, "
    "by default, 4 more decimal places (1 / 3 = 0.3333). Do NOT cast to make "
    "a division fractional; the generic 'cast to REAL before dividing' rule "
    "does not apply.\n"
    "- Do NOT CAST a computed value (an aggregate, average, ratio or window "
    "result), or the column inside it, to DECIMAL(p, s), FLOAT, DOUBLE or REAL, "
    "and do not ROUND it, unless the question asks for a precision or for "
    "rounding: a cast changes the result's digits. Return computed values as "
    "MySQL produces them. The one exception: a ratio computed in a subquery "
    "or CTE keeps only 4 decimal places (1 / 1000000 = 0.0000), so if it is "
    "divided again later, cast its dividend to a DECIMAL with more scale.\n"
    "- STDDEV(), STD() and VARIANCE() are the POPULATION statistics in MySQL "
    "(the same as STDDEV_POP() and VAR_POP()). Use the function the question "
    "names; use STDDEV_SAMP() or VAR_SAMP() only when it asks for a sample "
    "statistic.\n\n"
)


# Microsoft Fabric Warehouses and Lakehouse SQL endpoints speak T-SQL. The
# Fabric connector rewrites a stray LIMIT into TOP, but the rest of the
# model's Postgres habits fail at execution or, worse, return wrong numbers:
# AVG over an INT column and INT / INT both truncate to an integer.
_TSQL_DIALECT_RULES = (
    "**T-SQL / Microsoft Fabric-specific (these OVERRIDE the generic rules above)**\n"
    "- There is no LIMIT. Use `SELECT TOP (n) ...` or "
    "`ORDER BY ... OFFSET 0 ROWS FETCH NEXT n ROWS ONLY`.\n"
    "- INT / INT and AVG() over an INT column both truncate to an integer. Cast "
    "the operand to FLOAT or DECIMAL first, e.g. `AVG(CAST(qty AS FLOAT))`, "
    "`CAST(a AS FLOAT) / b`.\n"
    "- NULLS FIRST / NULLS LAST are not supported. Sort NULLs explicitly: "
    "`ORDER BY CASE WHEN col IS NULL THEN 1 ELSE 0 END, col DESC`.\n"
    "- ORDER BY is not allowed inside a subquery or CTE unless it also uses TOP "
    "or OFFSET/FETCH; order the outer query instead.\n"
    "- WHERE, GROUP BY and HAVING cannot reference SELECT aliases. Repeat the "
    "expression or wrap the query in a subquery/CTE.\n"
    "- No `::` casts, ILIKE, EXTRACT, DATE_TRUNC or INTERVAL. Use CAST(), "
    "UPPER()/LOWER() with LIKE, DATEPART(), DATEADD(), DATEDIFF(), "
    "EOMONTH() and `CAST(col AS DATE)`.\n"
    "- A comparison is not a value: write `CASE WHEN ... THEN 1 ELSE 0 END` "
    "instead of selecting or summing a boolean expression.\n"
    "- Fabric supports `||`, which returns NULL if either operand is NULL. "
    "Use CONCAT() only when NULL operands should count as empty strings. "
    "For other T-SQL engines, check whether `||` is supported.\n"
    "- String equality and LIKE follow the effective collation, including "
    "column overrides. Use an explicit COLLATE when the requested case "
    "sensitivity differs. Quote identifiers with [brackets] or double quotes "
    "using the EXACT case shown.\n\n"
)


# Oracle rejects several things the generic rules (and the model's habits from
# other engines) produce. The connector runs SQL as written, so these rules are
# the only guard; a miss comes back to the model as Oracle's own error.
_ORACLE_DIALECT_RULES = (
    "**Oracle-specific (STRICT — these OVERRIDE the generic rules above and will error at execution)**\n"
    "- Oracle has no LIMIT. Wherever a rule above says to add LIMIT n, write "
    "`FETCH FIRST n ROWS ONLY` after ORDER BY instead (`OFFSET m ROWS` before it to skip rows).\n"
    "- Never put AS before a table or subquery alias: write `FROM orders o` and "
    "`FROM (SELECT ...) t`, not `FROM orders AS o`. AS is only valid for column aliases.\n"
    "- A SELECT with no table needs `FROM DUAL`.\n"
    "- Do not end the statement with a semicolon.\n"
    "- Oracle folds unquoted identifiers to UPPER case. Table and column names shown in "
    "AVAILABLE TABLES / KNOWN COLUMN MAPPINGS in upper case need no quoting; a name containing "
    "any lowercase letter must be wrapped in double quotes using the EXACT case shown.\n"
    "- An empty string is NULL in Oracle: test with IS NULL / IS NOT NULL, never `= ''`.\n"
    "- A column whose data type is BOOLEAN (Oracle 23ai and later) takes TRUE / FALSE or can be "
    "used as a condition on its own. Any other column holding a flag stores it as text or a "
    "number: compare against the stored value (for example 'Y'/'N' or 1/0) shown in the "
    "sample values, never TRUE / FALSE.\n"
    "- Use Oracle functions: NVL or COALESCE, SUBSTR, `||` for concatenation, TO_CHAR / TO_DATE "
    "with an explicit format, TRUNC(date, 'MM') instead of DATE_TRUNC, EXTRACT(YEAR FROM d), "
    "SYSDATE or CURRENT_DATE, ADD_MONTHS, and LISTAGG(...) WITHIN GROUP (ORDER BY ...). "
    "Date literals are written `DATE 'YYYY-MM-DD'`.\n"
    "- `/` never truncates in Oracle: NUMBER / NUMBER is fractional, so do not cast to make a "
    "division fractional.\n"
    "- GROUP BY, WHERE and HAVING cannot reference SELECT aliases. Repeat the full expression "
    "or wrap the query in a subquery/CTE.\n\n"
)


# Redshift came from Postgres 8.0 and kept little of what Postgres added since,
# so the model's Postgres habits fail at execution, and two of them return wrong
# numbers rather than an error: AVG over an integer column and INT / INT both
# truncate. Each line below was checked against a live Redshift cluster.
_REDSHIFT_DIALECT_RULES = (
    "**Amazon Redshift-specific (STRICT — these OVERRIDE the generic rules above)**\n"
    "- AVG() over an INTEGER/BIGINT column and INT / INT both truncate to an "
    "integer. Cast first, to a DECIMAL wide enough for the input and the result: "
    "`AVG(CAST(qty AS DECIMAL(23,4)))`, `CAST(a AS DECIMAL(23,4)) / b` (23,4 "
    "holds every BIGINT).\n"
    "- No `FILTER (WHERE ...)`: move the condition into a CASE inside the same "
    "aggregate and keep its argument: `SUM(CASE WHEN cond THEN amount END)`, "
    "`AVG(CASE WHEN cond THEN x END)`, `COUNT(CASE WHEN cond THEN 1 END)` for "
    "`COUNT(*) FILTER (WHERE cond)`.\n"
    "- No `DISTINCT ON`: pick one row per group with "
    "`ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...)` in a subquery and keep `= 1`.\n"
    "- No STRING_AGG or ARRAY_AGG: use `LISTAGG(col, ',') WITHIN GROUP (ORDER BY ...)`.\n"
    "- No make_interval() or AGE(). Use `DATEADD(day, -7, GETDATE())`, "
    "`DATEDIFF(day, start_col, end_col)`, `interval '24 hours'`, DATE_TRUNC and "
    "EXTRACT.\n"
    "- There is no JSON or JSONB type and no `->` / `->>`. A JSON string is read "
    "with `JSON_EXTRACT_PATH_TEXT(col, 'a', 'b')`; a SUPER column with dot paths "
    "(`col.a.b`).\n"
    "- generate_series() and array literals work only without a table; never join "
    "them to a table.\n"
    "- `x AS alias` can be reused later in the same SELECT, WHERE and GROUP BY "
    "(lateral column aliases), but repeating the expression is always safe.\n\n"
)


def format_dialect_rules(dialect: str | None) -> str:
    """Return dialect-specific SQL rules for the ``dialect_rules`` prompt slot.

    SQLite lacks many functions the model habitually emits (spatial,
    LEAST/GREATEST, stats aggregates, EXTRACT/DATE_TRUNC). Snowflake needs
    identifier-quoting and VARIANT/FLATTEN guidance for case-sensitive
    lowercase columns (Spider2 PATENTS etc.). MySQL needs the generic
    division-cast rule lifted, since its casts round results. T-SQL (Microsoft
    Fabric) needs TOP instead of LIMIT and casts against integer truncation.
    Oracle needs its row-limiting and aliasing syntax, which the generic rules
    get wrong. Redshift rejects most of what Postgres added after 8.0 and
    truncates integer AVG and division.
    Returns '' for other dialects.
    """
    normalized = (dialect or "").strip().lower()
    if normalized == "sqlite":
        return _SQLITE_DIALECT_RULES
    if normalized == "snowflake":
        return _SNOWFLAKE_DIALECT_RULES
    if normalized in ("postgres", "postgresql"):
        return _POSTGRES_DIALECT_RULES
    if normalized == "mysql":
        return _MYSQL_DIALECT_RULES
    if normalized in ("fabric", "tsql"):
        return _TSQL_DIALECT_RULES
    if normalized == "oracle":
        return _ORACLE_DIALECT_RULES
    if normalized == "redshift":
        return _REDSHIFT_DIALECT_RULES
    return ""


#: Marks a turn of the history whose answer cited uploaded documents.
FROM_DOCUMENTS = "Taken from uploaded documents"

#: Without it the rewrite copies a document's rule out of the earlier answer,
#: and the agent takes it for the user's own: it is neither looked up again,
#: though the document may have changed, nor cited.
_FOLLOW_UP_DOCUMENTS = f"""
A turn marked "{FROM_DOCUMENTS}" got its rules, definitions, limits and other
facts from those files, which may have changed since. When the current question
depends on one of them:
- name the thing and its document in standalone_question, for example "How many
  premium titles are there, as rental-policy.md defines a premium title?"
- never put the value or rule itself in standalone_question, nor a condition
  taken from that turn's SQL: it has to be looked up again.
A value the user stated in their own words is theirs. Keep it.
"""


def create_follow_up_resolution_prompt(
    *, question: str, conversation_history: str, cites_documents: bool = False
) -> str:
    """Build the prompt that turns a contextual follow-up into a standalone query.

    *cites_documents* says that a turn of the history is marked
    :data:`FROM_DOCUMENTS`, and adds how to treat one.
    """
    documents = _FOLLOW_UP_DOCUMENTS if cites_documents else ""

    return f"""
You resolve conversational follow-up questions for a data assistant.

Use only the completed conversation turns below. Never invent a table, filter,
entity, metric, date range, or other constraint that is not present in the
current question or the history.

Return:
- is_follow_up=true only when the current question depends on prior context,
  such as pronouns, omitted subjects, "same", "also", "instead", "what about",
  or a modification to the preceding request.
- standalone_question as a complete, natural-language question containing all
  context needed to answer the current request.
- For an independent question, set is_follow_up=false and copy the current
  question unchanged into standalone_question.
{documents}
Do not answer the question and do not generate SQL.

COMPLETED CONVERSATION HISTORY:
{conversation_history}

CURRENT QUESTION:
{question}
""".strip()
