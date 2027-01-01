<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Auto-Ontology architecture

This page lists every step Auto-Ontology runs to generate an ontology and to
answer a question: what each step does, whether it calls a model, whether it
runs by default, and the setting that controls it. The
[README](../README.md#how-it-works) has the short version.

Model roles are the four in [Models](../README.md#models): `REASONING`,
`NON_REASONING`, `EMBED`, and `RERANK`. "LLM" below names which of the first
two a step uses.

- [Services](#services)
- [Generate an ontology](#generate-an-ontology)
- [Answer a question](#answer-a-question)
- [Settings](#settings)

## Services

```mermaid
flowchart LR
  subgraph clients["Clients"]
    direction TB
    ui["Browser: web UI"]
    rest["Scripts: REST API with API tokens"]
    mcpc["MCP clients: Cursor, Claude Desktop, agents"]
  end
  mcp["MCP server: read-only tools (FastMCP, port 3003)"]
  fe["Web app, auth, API gateway (Next.js, port 3000)"]
  subgraph private["Private network"]
    direction TB
    be["Backend: text-to-SQL agent, catalog and ontology APIs (FastAPI, port 3001)"]
    ing["Ingestion and semantic compilation (FastAPI, port 3002)"]
    pg[("Postgres + pgvector: app data, catalog, ontology, embeddings")]
  end
  src[("Source databases: 13 connectors")]
  models["Model endpoints: NVIDIA NIM or OpenAI-compatible (reasoning, non-reasoning, embed, rerank)"]
  vault["Vault (optional): connection credentials"]
  kumo["KumoRFM (optional): predictions"]
  ui --> fe
  rest --> fe
  mcpc --> mcp
  mcp -- "public API" --> fe
  fe --> be
  fe -- "users, sessions, settings" --> pg
  be -- "trigger ingest and compile" --> ing
  be --> pg
  ing --> pg
  be -- "run SQL" --> src
  ing -- "read schema, sample values" --> src
  be --> models
  ing --> models
  be -.-> vault
  ing -.-> vault
  be -.-> kumo
```

| From | To | Why |
| --- | --- | --- |
| Browser, REST scripts | Web app (3000) | All client traffic, authenticated by Better Auth sessions or API tokens |
| MCP server (3003) | Web app (3000) | Calls the public API as the signed-in user (`AUTO_ONTOLOGY_API_URL`) |
| Web app | Backend (3001) | Proxies `/api/...` and forwards the user identity (`PYTHON_API_URL`) |
| Web app | Postgres | Users, sessions, settings (Prisma, `frontend` schema) |
| Backend | Ingestion service (3002) | Triggers ingest, delete, reset, and compile; takes uploaded documents (`INGESTION_SERVICE_URL`) |
| Backend, ingestion service | Postgres + pgvector | Catalog, ontology, embeddings (`public` schema) |
| Backend, ingestion service | Source databases | Answer queries; extract schemas and sample values |
| Backend, ingestion service | Model endpoints | Every model call below |
| Backend, ingestion service | Vault (optional) | Connection credentials, when Vault is configured (`VAULT_ADDR` and related variables) |
| Backend | KumoRFM (optional) | Predictions, when the `kumo_prediction_enabled` flag is on (off by default; needs `KUMO_RFM_API_URL` to reach the service) |

The MCP server isn't part of Docker Compose or the Helm chart; run it next to
your deployment as described in [docs/mcp.md](./mcp.md). Keep ports 3001 and
3002 on a private network: the backend trusts the identity the web app
forwards, and the ingestion service has no authentication of its own.

## Generate an ontology

```mermaid
flowchart TD
  subgraph inputs["Inputs"]
    direction LR
    i1[("Schema, keys, declared foreign keys")]
    i2[("Query history")]
  end
  subgraph ingest["Catalog ingest"]
    direction LR
    c1["SQL: extract tables, columns, keys, views, queries"] --> c2["Rules + LLM: detect PII"] --> c3["EMBED: index tables and columns"]
  end
  subgraph pertable["Semantic compilation: per-table pass"]
    direction LR
    p1["SQL: sample values, distinct values, date formats"] --> p2["LLM: foreign key candidates, junction tables"] --> p3["LLM: column descriptions, terms, synonyms"]
  end
  subgraph cross["Semantic compilation: cross-table pass"]
    direction LR
    x0["Rules: group copies of a schema into term families"] --> x1["EMBED + LLM: semantic foreign keys, confirmed against the data"] --> x2["LLM: attach foreign key columns left unlinked"] --> x3["LLM: SQL attributes from query history"] --> x4["LLM + RERANK: SQL attributes for bridge tables"] --> x5["LLM: describe column attributes"]
  end
  subgraph output["Output"]
    direction LR
    o1[("Ontology and embeddings: Postgres + pgvector")] --> o2["Certify: test with questions, refine, mark certified (UI or REST)"]
    o1 <--> o3["Import or export: Ossie YAML"]
  end
  inputs --> ingest --> pertable --> cross --> output
  output -. "edits are kept; the next run compiles only tables without a term" .-> pertable
  classDef model fill:#eaf5d6,stroke:#76b900,color:#111
  classDef det fill:#f2f2f2,stroke:#777,color:#111
  classDef optional stroke-dasharray:5 5
  class c2,c3,p2,p3,x1,x2,x3,x4,x5 model
  class c1,p1,x0 det
  class c2 optional
```

Green: model call. Gray: deterministic (SQL or rules). Dashed: off by default or optional.

Catalog ingest runs in the ingestion service at startup, every 24 hours, and
whenever a connection is added. Semantic compilation is off until an admin
turns it on in **Settings → Management**; then it runs at startup,
every 24 hours, and on demand. Each compilation processes only tables that don't have a term
yet, so terms you've edited are kept.

### Inputs

| Input | Source | Required |
| --- | --- | --- |
| Tables, columns, views, primary keys, declared foreign keys | Each connection | Yes |
| Table and column descriptions | Comments in the source, where the connector reads them (PostgreSQL `COMMENT ON`, BigQuery table descriptions). A comment becomes the description of a table or column the first time it is catalogued. Later ingests keep the stored description, so edits made in the UI are not overwritten. A column with no stored description can receive its source comment on a later ingest that changes its data type or nullability. Compilation writes a description only for columns that have none. | No |
| Query history | The connector, where the engine exposes it (for example Snowflake's `QUERY_HISTORY`) | No |
| Custom analyses (saved SQL) | Created in the UI or API, or imported | No |
| Prior ontologies and semantic models | **Settings → Import / Export** (Ossie YAML) | No |

### Catalog ingest

`auto_ontology/ingestion_service/ingest.py` (`run_ingest`)

| Step | Kind | Default | Controlled by |
| --- | --- | --- | --- |
| Extract tables, columns, keys, views, and query history | SQL | On | Connections (**Settings → Connections** or `CONNECTION_STRINGS`) |
| Detect PII and tag columns | Rules first, then `REASONING` LLM for columns the rules can't decide | Off | **Settings → Management** (PII Detection) |
| Embed tables and columns into pgvector | `EMBED` | On | `EMBED_*` |
| Replay tagging rules (only when compilation is off) | Rules | On when rules exist | **Settings → Rules** |

### Per-table pass

`auto_ontology/semantic/visit_enter.py` (`process_table`), three tables at a
time. All LLM calls in compilation use the `REASONING` model, capped at
`SEMANTIC_LLM_MAX_INFLIGHT` (6) concurrent requests, or at `LLM_MAX_INFLIGHT`
when that is set lower.

| Step | Kind | Default | Controlled by |
| --- | --- | --- | --- |
| Sample up to 1,000 rows (random sample where supported when `distinct_value_probing_enabled` is on, else first rows); mark a column unique when at least 95% of its sampled values are distinct (`distinct_ratio`), re-checking sampled-unique columns over the whole table when the sample is partial and `distinct_value_probing_enabled` is on; keep the lowest 20 distinct values of suspected FK/PK columns (`SELECT DISTINCT ... ORDER BY ... LIMIT 20`, which sorts the whole column when unindexed) | SQL | On | Needs a live connection. The row sample runs when any of `data_profiling_enabled` (uniqueness and `distinct_ratio`), `columns_sample_values_enabled` (sample values) or `date_time_format_detection_enabled` is on; each saves only its own part. Random sampling and whole-table uniqueness re-checks require `distinct_value_probing_enabled`. The ascending key probe is gated by `semantic_fk_validation_enabled` |
| Distinct values of low-cardinality text columns (`SELECT DISTINCT ... LIMIT 26`): runs on non-unique, non-empty text columns with at most 25 distinct values in the 1,000-row sample; `LIMIT 26` bounds returned rows, while genuinely low-cardinality columns never reach 26 values and read the whole column to the end | SQL | On | `distinct_value_probing_enabled` flag (**Settings → Management**); also needs `columns_sample_values_enabled` |
| Find columns that hold no value: a column that is NULL in every sampled row is counted over the whole table, one `COUNT` statement per 500 columns. A column with no value is stored with an empty `sample_values` list, and text-to-SQL says so when it shows the column | SQL | On | Same flags as the distinct values step: `distinct_value_probing_enabled` and `columns_sample_values_enabled` |
| Take sample values from column descriptions instead (`Possible values: …`, `Example: …`): the foreign key detection call below names the values and the passages listing them; the values are stored as `sample_values` and the passages removed from the description. No sample, distinct or key values are queried or stored; earlier ones are kept, since a recompile no longer sees removed values | LLM, in the foreign key detection call (`semantic/description_values.py`) | Off | `description_sample_values_enabled` flag (env `DESCRIPTION_SAMPLE_VALUES_ENABLED`); overrides `columns_sample_values_enabled`, `distinct_value_probing_enabled` and the key-value probes of `semantic_fk_validation_enabled` |
| Infer date formats from samples | Rules (`semantic/date_format.py`) | On | `date_time_format_detection_enabled` flag |
| Find foreign key candidates; mark junction tables | LLM, merged with declared keys (`semantic/fk_suggester.py`) | On; a table is marked as a junction only when the `junction_tables_enabled` flag is on (on by default; env `JUNCTION_TABLES_ENABLED`) | — |
| Write column descriptions | LLM (`semantic/deterministic.py`) | When the `description_generation_enabled` flag is on (on by default; env `DESCRIPTION_GENERATION_ENABLED`). Also gates the descriptions written for unmatched foreign key columns | — |
| Name terms, with descriptions, synonyms, and display names. The first call labels the first `TERM_COLUMN_BATCH_SIZE` (40) columns and sees the rest by name, type and a short description, so its terms cover the whole table; each further batch gets a follow-up call that assigns its columns to those terms, asking once more for any it leaves out. Columns whose follow-up fails, or that are still left out or given no usable label, keep their column names and are named in the compile log | LLM (`semantic/term_extractor.py`) | On | `TERM_COLUMN_BATCH_SIZE`, `TERM_MAX_TOKENS` (4,096) |
| Embed terms | `EMBED` (`semantic/embed.py`) | On | — |
| Propose derived-metric SQL attributes from each term's columns | LLM + rules (`semantic/sql_attribute_extractor.py`) | Off | `table_sql_attributes_enabled` flag (env `TABLE_SQL_ATTRIBUTES_ENABLED`) |

### Cross-table pass

`auto_ontology/semantic/compile.py` (`run_semantic_compilation`)

| Step | Kind | Default | Code |
| --- | --- | --- | --- |
| Group tables that are copies of one schema told apart by a name prefix (`OLD_ROOMS`, `NEW_ROOMS`) into term families, so later stages can tell the copies apart | Rules (+ `EMBED` to re-index changed attributes) | On | `semantic/term_families.py` (`resolve_term_families`) |
| Link each foreign key column to the term attribute it references: declared key first; otherwise embedding search and an LLM pick, confirmed by comparing the two columns' stored lowest values and, when needed, a whole-column containment count (`IN (SELECT key FROM target)` over both full columns, retried once over at most 1,000 distinct FK values on timeout, resource exhaustion, or connection failure for the LLM's pick, plus uncapped chance comparisons when the pick's full match rate is low) and a shortlist of keys whose values hold the column's. With validation on, an inferred link must pass the coincidence guard (for every non-PII candidate whose name shares no word with the target key or table, scans `MIN`/`MAX` over the FK column first and, when both bounds are integers, counts distinct in-range target keys; same-named text columns go straight to meaning-only judgement) and requires a matching row (`JOIN ... LIMIT 1`, retried with both sides cast to text unless the query failed from timeout, resource exhaustion, or connection loss), a duplicate-free non-null target key after any explicit cast or trim, and a fresh non-multiplying source match. Sampled uniqueness nominates candidates; it does not verify the key. Concurrent checks share one duplicate scan per target and comparison mode. A timeout or exhausted FK check budget leaves the source eligible for a later compile rather than attaching it as an unmatched attribute. An inferred link never points into another family's copy of a table | `EMBED` + LLM + SQL | On; the value, containment, chance, coincidence-guard, target-key uniqueness, and join checks run only when the `semantic_fk_validation_enabled` flag is on (on by default; env `SEMANTIC_FK_VALIDATION_ENABLED`) | `semantic/semantic_fk.py` (`resolve_semantic_fks`) |
| Choose one default join per group of alternative links | LLM, deterministic fallback | On | `select_semantic_fk_join_defaults` |
| Attach foreign key columns no link was found for to their table's term, or to a new term for a junction table | LLM + `EMBED` | On | `semantic/unmatched_fks.py` (`attach_unmatched_fk_columns`) |
| Suggest SQL attributes from up to 10 expressions per term in query history. Usage ranking isn't active yet, so these are the first 10 found, not the most used | Parse (rules) + LLM | On | `sql_attributes_from_history_enabled` flag; `semantic/sql_attribute_suggester.py` |
| Write SQL attributes for bridge tables; the reranker picks the term that owns each | LLM + `RERANK` | On | `semantic/bridge_tables.py` |
| Describe each column attribute in one sentence from its term, column, samples, format, the foreign keys at either end, and its family | LLM | When the `description_generation_enabled` flag is on | `semantic/attribute_descriptions.py` (`describe_column_attributes`) |
| Digest the Supplements (`frontend.acronyms`, read as `name: description`) this database hasn't digested: notes on tables and columns, and SQL attributes. Notes never rewrite a description: they are shown after it wherever it is embedded or shown to the SQL agent, and the Terms of noted tables are re-embedded. The Term, Column Attribute and catalog table and column pages show them under "Notes from Supplements" (a table's page also its columns'), where a person may remove one from that page, leaving it on the others, until the Supplement's text changes; removed from a Term's page, it also leaves that Term's embedded text, and removed from all its pages, it is deleted; a SQL attribute's page names the Supplement that drafted it until it is curated; and each Supplement on **Settings → Semantic Input** links to the pages it enriched. A note that contradicts a certified or person-edited Term or attribute description is not stored. A failure is logged and doesn't fail the compile | `EMBED` + LLM | Off; `supplement_digest_enabled` flag (env `SUPPLEMENT_DIGEST_ENABLED`). Flag or not, the compile starts by removing the notes and SQL attributes of deleted Supplements and the notes of edited ones (`remove_stale_supplements`) | `semantic/supplements.py` (`digest_supplements`) |
| Replay tagging rules over the catalog and ontology | Rules | On when rules exist | `ingestion_service/semantic_scheduler.py` |

`RERANK` is used only in the bridge-table step. Answering doesn't call it.

### Compilation query limits and large source databases

A `LIMIT` clause bounds the rows a query returns, not the rows the warehouse
reads. Nine compilation query paths can scan a whole column or table when
candidate columns are unindexed:

- **Random row sample** (`_random_sample`, per-table pass): when
  `distinct_value_probing_enabled` is on, samples up to 1,000 rows randomly on
  supported engines (Snowflake `SAMPLE`, DuckDB `USING SAMPLE reservoir`, or
  percentage `TABLESAMPLE` on Postgres, Databricks, Spark, and Trino;
  non-Postgres percentage engines — and Postgres relations without a `pg_class`
  estimate — also run `SELECT COUNT(*)` to size the share). On some engines
  percentage sampling or row counting scans the whole table; otherwise profiling
  falls back to the first-rows `LIMIT 1000` sample.
- **Low-cardinality distinct-value probe** (`_distinct_values_if_low_cardinality`,
  per-table pass): runs `SELECT DISTINCT <col> ... LIMIT 26` on non-unique,
  non-empty text columns with at most 25 distinct values (`_LOW_CARDINALITY_MAX`)
  in the 1,000-row sample. `LIMIT 26` bounds returned rows and may permit early
  termination on high-cardinality columns depending on the execution plan (a
  hash-aggregate plan can still consume the full input), while genuinely
  low-cardinality columns never reach 26 values and read the column to the end.
- **Empty-column count** (`_count_empty_columns`, per-table pass): runs
  `SELECT COUNT(*), COUNT(<col>), ...` over the whole table (one statement per
  500 columns that were NULL in every sampled row).
- **Whole-table uniqueness confirmation** (`_table_distinct_ratios` and
  `_holds_each_value_once`, per-table pass): when the sample is partial (the
  table is larger than the sample, a percentage sample ran, or a connector row
  cap applied) and both `data_profiling_enabled` and
  `distinct_value_probing_enabled` are on, runs one
  `SELECT COUNT(<col>), COUNT(DISTINCT <col>), ...` statement over the whole
  table for distinct-countable columns that looked unique (≥ 95% distinct) in
  the sample. During FK candidate detection (when both
  `semantic_fk_validation_enabled` and `distinct_value_probing_enabled` are on
  and `description_sample_values_enabled` is off), `_holds_each_value_once`
  also calls `_table_distinct_ratios` for individual same-named text columns in
  other tables (cached per `(schema, table, column)` for the run) to check
  whether the candidate target holds each non-null value once (`ratio >= 1.0`).
- **Suspected key probe** (`probe_ascending_distinct_values`, per-table pass;
  also called on demand in the cross-table pass via `_KeyIndex.values` for
  candidate keys without stored values unless `description_sample_values_enabled`
  is on): runs `SELECT DISTINCT <col> ... ORDER BY <col> LIMIT 20`, which sorts
  the whole column when no index covers it.
- **Semantic FK containment count** (`_containment_sql` / `_full_counts`,
  cross-table pass): reads the whole FK column and the whole target key column
  with `IN (SELECT key FROM target)`. On timeout, resource exhaustion, or
  connection failure (`_gave_up`) for the LLM's pick, it retries once over at
  most 1,000 distinct FK values (`_CAPPED_FK_VALUES`, never cast to text).
- **Semantic FK chance comparison** (`_beats_chance`, cross-table pass): when
  the LLM's pick completes a full containment count below `MIN_CONTAINMENT` with
  at least 3 matched values (`_MIN_MATCHED_VALUES`) and a shared name word,
  `_beats_chance` runs additional uncapped (`capped=False`, no 1,000-value
  timeout fallback) whole-column `_containment_sql` scans to confirm the match
  rate is at least 3× (`_CHANCE_FACTOR`) chance: up to 10 shifted-value scans
  (`_VALUE_SHIFTS = (1, -1, 2, -2, 3, -3, 4, -4, 5, -5)`) against the same
  target key for untrimmed integer FKs, or up to 3 unrelated decoy key column
  scans (`_DECOY_COLUMNS = 3`, on other tables sharing no name word and within
  `_DECOY_LENGTH_SLACK = 2` characters of the FK's median length) for text or
  trimmed FKs, stopping early once any comparison rules out clearing 3×.
- **Semantic FK coincidence guard** (`_passes_coincidence_guard` /
  `_dense_key_share`, `_range_sql`, `_keys_in_range_sql`, cross-table pass):
  for every non-PII inferred candidate whose column name shares no word with
  the target key or table (excluding same-named text columns, which go straight
  to meaning-only judgement), first runs `MIN`/`MAX` (`_range_sql`) over the
  whole FK column *before* checking whether its values are integers; only when
  both returned bounds are integers does it also run `COUNT(DISTINCT ...)`
  (`_keys_in_range_sql`) over the target key's in-range values. (PII-tagged FKs
  skip these queries and go straight to meaning-only judgement.)
- **Semantic FK join, target-key uniqueness, and fanout verification**
  (`_join_returns_rows`, `check_target_key` / `_duplicate_target_key_sql`, and
  `_source_matches`, cross-table pass): before storing any inferred FK, runs
  three checks in order:
  1. `SELECT 1 AS hit FROM <source> s JOIN <target> t ON ...` with a 1-row
     limit (`_join_probe_sql`), retried once with both sides cast to text on
     errors other than timeout, resource exhaustion, or connection failure
     (compares trimmed text only when either column has surrounding whitespace).
     Even with a 1-row limit, a non-matching join, hash-join build over an
     unindexed column, or text cast preventing index use can scan both full
     columns.
  2. Target-key duplicate scan (`_duplicate_target_key_sql`): once the join
     returns a row, runs `SELECT 1 AS duplicate_key FROM <target> WHERE <key>
     IS NOT NULL GROUP BY <key> HAVING COUNT(*) > 1` with a 1-row limit under
     the exact cast/trim mode (concurrent callers share one scan per
     `(target, as_text, trim)`, with up to `_TARGET_UNIQUENESS_ATTEMPTS = 2`
     attempts if inconclusive). When unindexed or cast/trimmed, `GROUP BY`
     scans the full target column.
  3. Source fanout check (`_source_matches`, called with `check_fanout=True`):
     runs a whole-table `COUNT(*)` and `LEFT JOIN` aggregate over `<source>`
     and `<target>` (twice with swapped equality operands on SQLite) to confirm
     the join matches at least one row without multiplying source rows.

These queries are bounded by timeouts, circuit breakers, and per-run budgets in
`auto_ontology/semantic/`:

- **Per-query timeout (120 s):** each profiling and semantic-FK query is
  cancelled after `_PROFILING_QUERY_TIMEOUT_SECONDS = 120` on connectors that
  support a statement timeout (`supports_statement_timeout = True`). Two
  connectors can fall back to **uncapped** execution at runtime despite
  advertising timeout support: on **Trino**, if access control denies the
  `query_max_run_time` session property (`PERMISSION_DENIED`), the connector
  logs one warning per instance and runs that and all subsequent statements
  uncapped; on **MySQL-protocol servers** that accept neither
  `max_execution_time` nor `max_statement_time` (`ER_UNKNOWN_SYSTEM_VARIABLE`),
  the connector likewise logs one warning per instance and runs statements
  uncapped. The **Settings → Management** "SQL query timeout" (30 s default,
  `sql_query_timeout_seconds`) applies only to text-to-SQL answering queries,
  not compilation.
- **Per-database sampling circuit breaker and per-run probe / FK check budgets:**
  `_SamplingCircuitBreaker` (keyed by case-folded database name, reset at the
  start of each compilation run by `reset_sampling_breaker`, with skipped or
  failed reads summarized at the end of compilation by `report_skipped_probes`)
  separates source-wide connectivity failures from slow optional scans:
  - **Main sampling streak (`_MAX_CONSECUTIVE_SAMPLE_FAILURES = 3`):** tracks
    consecutive timeouts and connection/infrastructure failures (excluding
    mid-query cutoffs) on first-rows `LIMIT 1000` samples, plus
    connection/infrastructure failures (excluding mid-query cutoffs) on
    optional probes; a successful row sample, random sample, or probe resets
    it. After 3 consecutive failures, further row sampling, empty-column
    counts, whole-table uniqueness checks, and optional probes stop for the
    rest of that database's run.
  - **Dedicated 3-failure streaks** for random sampling (`random_sample`),
    empty-column `COUNT` statements (`counting`), and whole-table uniqueness
    checks (`uniqueness`): each tracks consecutive timeouts and infrastructure
    failures (including mid-query cutoffs) independently and resets only on a
    success of its own class. Tripping one disables only that query class for
    the rest of the database's run (falling back to first-rows sampling, leaving
    columns unmarked, or keeping the sample's uniqueness verdict, respectively)
    without disabling row sampling for later tables.
  - **Optional value-probe budgets (`distinct` and `ascending` probes via
    `_sampling_breaker.probe`):** each `(kind, table, column)` is attempted at
    most once per run and shared between per-table profiling and lazy
    cross-table FK lookups. Before starting each column probe, the breaker
    checks the main breaker, a per-kind consecutive timeout / mid-query-cutoff
    limit (`SEMANTIC_PROBE_MAX_TIMEOUTS`, default 10, reset only on a success
    of the same probe kind), and a shared cumulative probe time budget
    (`SEMANTIC_PROBE_BUDGET_SECONDS`, default 10,800 s / 3 hours, summed across
    parallel queries rather than wall-clock time; already-running probes finish).
    Hitting either limit stops only those optional probes (falling back to
    sampled values or keeping previously stored key values) without disabling
    row sampling for later tables; only genuine connection failures count
    against the main sampling breaker.
  - **Separate FK check time budget (`SEMANTIC_FK_CHECK_BUDGET_SECONDS`,
    default 10,800 s / 3 hours):** all cross-table semantic-FK validation
    queries (containment counts, chance comparisons, coincidence-guard scans,
    join probes, target-key duplicate scans, and source fanout checks) run
    through `execute_fk_check` under this separate cumulative time budget
    (summed across parallel workers, `_WORKERS = 2`). They do **not** feed the
    sampling breaker, so each query can cost up to the 120 s timeout (or run
    uncapped under the Trino/MySQL fallbacks above) — a containment count
    eligible for the 1,000-value capped retry (the LLM's pick) can cost it
    twice, and `_beats_chance` can issue up to 10 (integer) or 3 (text)
    additional uncapped comparisons. Once the budget is spent
    (`FkCheckBudgetExhausted`), remaining FK checks are refused and those FK
    columns are deferred to a later compile (which starts their checks over)
    rather than attached as unmatched attributes.

Before compiling a large or unindexed warehouse, operators can narrow or turn
off these scans with:

- `distinct_value_probing_enabled` (**Settings → Management**): disables random
  sampling, the low-cardinality `DISTINCT` probe, the full-table empty-column
  `COUNT`, the whole-table uniqueness `COUNT(DISTINCT)` confirmation, and
  same-name text key uniqueness checks (leaving only the bounded first-rows
  `LIMIT 1000` sample).
- `semantic_fk_validation_enabled` (**Settings → Management** or
  `SEMANTIC_FK_VALIDATION_ENABLED=false`): disables ascending key probes,
  same-name text key uniqueness checks, containment counts, chance comparisons,
  coincidence-guard scans, join probes, target-key duplicate scans, and source
  fanout checks (inferred FKs are accepted on name and description alone).
- `description_sample_values_enabled` (**Settings → Management** or
  `DESCRIPTION_SAMPLE_VALUES_ENABLED=true`): extracts sample values from column
  descriptions instead, overriding `columns_sample_values_enabled`,
  `distinct_value_probing_enabled`, and ascending key probes (both per-table and
  on-demand cross-table).
- `SEMANTIC_PROBE_BUDGET_SECONDS`, `SEMANTIC_PROBE_MAX_TIMEOUTS`, and
  `SEMANTIC_FK_CHECK_BUDGET_SECONDS`: tighten or raise the per-source,
  per-compile probe and FK check limits (see [`.env.example`](../.env.example)).
- `table_allow_regex` and `table_deny_regex` on the connection
  (**Settings → Connections**): restrict which tables enter the catalog before
  compilation runs.

### Output and certification

- The ontology lives in Postgres (terms, column attributes, SQL attributes,
  semantic foreign keys) with embeddings in pgvector.
- Test the draft with real questions in Chat, or with `ask_question` over MCP.
- Refine terms, descriptions, SQL attributes, and relationships in the UI or
  through the REST API. Edits are re-embedded when saved, so the next question
  uses them, and the next compilation keeps them: it compiles only tables that
  don't have a term yet. One exception: every compilation re-selects which
  semantic foreign key each join uses, so turning one off doesn't stick.
- When the model fails to name a term, compilation stores a placeholder term
  (generation status `fallback`) instead and logs its name. The table then has a term,
  so later compilations skip it; edit the placeholder by hand, or reset the
  semantic layer to regenerate it.
- Certifying a name, description, or attribute marks it as reviewed in the UI
  and in search results. It doesn't change how the agent retrieves.
- Import and export model definitions as Ossie YAML with **Settings → Import /
  Export**, `POST /api/model/import`, or `POST /api/model/export`.

## Answer a question

**ReAct, model-chosen tools.** The answering agent is a loop: the
`REASONING` model starts with no schema and decides which tool to call next
(`auto_ontology/retrieval/text_to_sql/react/`). Its system prompt carries the
glossary definitions and custom prompts from **Settings → Semantic Input**.
Before the loop, Chat rewrites a follow-up as a standalone question with the
`NON_REASONING` model; after it, `format_and_respond` assembles the answer and
Chat draws a chart.

```mermaid
flowchart TD
  q["Question: chat, REST, MCP ask_question, or eval"]
  agent{"Reasoning model: choose the next tool"}
  subgraph tools["Tools"]
    direction LR
    retrieve["retrieve: search the semantic layer by meaning and name; show tables, columns, values, definitions, join paths"]
    runsql["run_sql: check names against the catalog and what retrieve showed, run the query, return rows"]
    grep["grep: search a saved result too long to show"]
  end
  submit{"submit: same checks, run the final query, or answer an information question in words"}
  ans["Answer + SQL + chart, or a worded answer"]
  ref["Refusal: no accepted query"]
  predict["predict: LLM writes PQL; KumoRFM forecast or score"]
  q --> agent
  agent -- "tool call" --> tools
  tools -- "result" --> agent
  agent -- "final answer" --> submit
  submit -- "accepted" --> ans
  submit -- "error, back to the model" --> agent
  agent -- "out of tool calls, or stops calling tools" --> ref
  agent -. "predictive question, KumoRFM enabled" .-> predict
  classDef model fill:#eaf5d6,stroke:#76b900,color:#111
  classDef det fill:#f2f2f2,stroke:#777,color:#111
  classDef react fill:#efe6f7,stroke:#7b3fa0,color:#111
  classDef optional stroke-dasharray:5 5
  class agent react
  class retrieve,predict model
  class runsql,grep,submit det
  class grep,predict optional
```

Green: model call. Gray: deterministic (SQL or rules). Purple: model-chosen tool (ReAct). Dashed: off by default or optional.

### Tools

| Tool | What it does | Kind | Offered |
| --- | --- | --- | --- |
| `retrieve` | Searches the semantic layer by meaning (pgvector) and by name (substring search): terms stand for tables, attributes for columns, plus definitions (SQL attributes) and analyses. Tables and columns the semantic layer doesn't describe, such as foreign keys and link tables, are searched in the catalog directly. Every hit comes back as tables and columns with their descriptions, stored values, and references; definitions with their SQL; join paths from new tables to tables already shown (`find_join_path`); and near-copies of each table. Optional `kinds` narrows to terms, attributes, definitions, or analyses. With `purpose=information`, it shows each term with its description, synonyms, attributes, and definitions instead, and an empty query lists every table, or every term with `kinds=["term"]`. With `purpose=conversation`, off by default, it searches past conversation transcripts. | `EMBED` + SQL, no LLM | Always |
| `run_sql` | Checks the query's table and column names against the catalog of the database it runs on, suggesting the closest real names for unknown ones, and rejects tables no `retrieve` result named. Then runs it under the SQL query timeout and returns up to 100 rows | SQL, no model | Always |
| `submit` | Applies the same checks and runs the final query. A clean run is the answer; an error or a rewrite goes back to the model. For an information question, `sql` is left empty and `response` is the answer | SQL, no model | Always (with `TEXT_TO_SQL_REACT_SUBMIT_TOOL=false`, `run_sql(final=true)` answers instead) |
| `grep` | Searches all rows of a `run_sql` result too long to show | Deterministic | Off; `TEXT_TO_SQL_REACT_GREP=true` |
| `ask_user` | Asks the user a clarification question and returns the reply. Never answers; not offered on the last turn or after the queries run out | Caller's function | Off; `TEXT_TO_SQL_REACT_ASK_USER=true`, the caller sets `ToolContext.ask_user`, and the episode is in `sql` mode (`predict` would not see the reply) |
| `predict` | Builds a KumoRFM graph over the tables `retrieve` showed, writes PQL with the `NON_REASONING` model, and predicts. Ends the episode | `NON_REASONING` LLM + KumoRFM | Only when the `kumo_prediction_enabled` flag is on (off by default); it also needs `KUMO_RFM_API_URL` to reach the service |

The loop uses the reasoning model, and `predict` uses the non-reasoning model.
With `TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS=true` (off by default; without it the
agent never calls synthesis and the answer is the `submit.response` the model
wrote before the query ran, exactly as before), the
non-reasoning model writes the business answer after the final SQL query runs,
from the executed rows and reviewed semantic provenance; the pre-execution
`submit.response` is not shown to it and is not the authority for values. A narrow number check
catches an answer written for a different query: when the rows hold numbers, the
answer cites none of them, and every figure it does cite (other than years, small
counts, and numbers from the question or SQL) is neither in the rows nor follows
from them by a row count, sum, share of a column, or a difference or ratio, the
answer goes back to the model once. An answer that cites its rows and adds a
figure of its own passes; the check is deliberately not a proof of every number.
If synthesis fails, or the rewrite is still contradicted, a
deterministic answer made only from the rows replaces it: one `column = value`
line per row, capped at ten rows. Answers in words without SQL, a query accepted
without running (no budget left), and `predict` responses skip synthesis, since
there are no executed rows to ground them in. A result too large to show the
model whole (about 24,000 characters of rows) also skips it and keeps the
`submit.response`, because a rewrite from part of the rows could not be checked.
A result the database itself returned in part keeps the draft too, with a note
that its figures may not cover every row.
Each answer logs one `answer_synthesis outcome=...` line at INFO (`synthesized`,
`synthesized_after_retry`, `retry_failed_fallback`, `model_failed_fallback`,
`incomplete_result_draft_kept`, `not_run`, `disabled`, `no_structured_output`),
so the share of each path can be counted. There's no separate intent classifier, SQL judge, or repair
model: the reasoning model reads each tool result and decides what to do next,
and the deterministic checks in `run_sql` and `submit` reject unknown names and
failing queries.

Two more `submit` checks are on by default.
`TEXT_TO_SQL_REACT_FANOUT_CHECK=false` disables sending a query back once when a join
repeats the rows an aggregate adds up. It flags only what profiling proves: a
single-column join on a column whose sampled values repeat.
`TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK=false` disables running up to four filters
of an empty result on their own and, once per query, sending back the stored values for
those that match nothing. Neither runs on the last answer attempt, and the
empty-result check doesn't probe where queries are charged. The same setting
covers a final query that returns, as a constant, what an earlier read of a
table found nothing for (`SELECT NULL AS total` after a probe returned no
rows): it reads no table, so it can't be recomputed when the data changes. It
comes back once; submitted again, or on the last answer attempt, it is accepted
and the answer says it is an observation of the current data.

Questions about the data itself (which tables or columns exist, what a term
means, how tables connect, how a measure is defined) are answered without SQL:
the model calls `retrieve` with `purpose=information` and submits the answer in
words. Interactive analysis turns this off and always asks for SQL
(`calculation_only`).

### Stop conditions

| End | Result |
| --- | --- |
| `submit` runs cleanly | Answer, SQL, rows (and a chart in Chat) |
| `submit` with no SQL, for an information question | Answer in words |
| `predict` runs | Forecast or score with an explanation |
| Tool budget used up | Refusal. On the last turn only the answering tool is offered |
| No tool call after two nudges | Refusal |
| The model endpoint keeps failing | Refusal |

The ReAct agent doesn't ask clarifying questions.

### Limits

| Variable | Default | Bounds |
| --- | --- | --- |
| `TEXT_TO_SQL_REACT_MAX_TOOL_CALLS` | 24 | Tool calls per question |
| `TEXT_TO_SQL_REACT_MAX_SQL_RUNS` | 10 | `run_sql` calls per question |
| `TEXT_TO_SQL_REACT_MAX_PREDICT_CALLS` | 2 | `predict` calls per question |
| `TEXT_TO_SQL_REACT_MODEL_RETRIES` | 6 | Attempts per model call |
| `TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS` | 8000 | Characters of one tool result |
| `TEXT_TO_SQL_REACT_MAX_RESULT_ROWS` | 100 | Rows `run_sql` shows |
| `TEXT_TO_SQL_REACT_MAX_TABLES_PER_RETRIEVE` | 6 | Tables one `retrieve` introduces |
| `TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE` | 25 | Columns shown for a wide table |
| `TEXT_TO_SQL_REACT_MAX_SIBLING_COUNTS` | 4 | Row counts one `retrieve` runs for near-copy tables |
| `TEXT_TO_SQL_REACT_SIBLING_COUNT_TIMEOUT_S` | 5 | Seconds one of those row counts may run |
| `TEXT_TO_SQL_REACT_SIBLINGS` | on | `false` stops `retrieve` from showing near-copy tables and their row counts |
| `TEXT_TO_SQL_REACT_CLIP_CATALOG` | on | `retrieve` clips descriptions to `TEXT_TO_SQL_REACT_MAX_DESCRIPTION_CHARS` characters (160 by default), definition SQL to 500 and sample values to 5; `false` shows them whole |
| `TEXT_TO_SQL_REACT_MAX_DESCRIPTION_CHARS` | 160 | Characters of one description in `retrieve` |
| `TEXT_TO_SQL_REACT_MAX_INFORMATION_DESCRIPTION_CHARS` | 200 | Characters of one description in `retrieve(purpose="information")`; sample values there stay at 200 |
| `TEXT_TO_SQL_REACT_MAX_PAGE_ROWS` | 100000 | Rows `grep` saves from one result |

A repeated identical tool call isn't run again; the model is pointed to the
earlier result, and the repeat still counts against the tool budget.

### Relation to the MCP tools

None of the ReAct tools are MCP tools. The MCP server's tools
(`check_readiness`, `search_terms`, `get_term`, `get_term_columns`,
`get_term_sql_attributes`, `get_sql_attribute`, `describe_table`,
`ask_question`) call the public REST API from outside.
The ReAct tools run inside the backend and read the same catalog and ontology
directly. `retrieve` covers what the term and table tools expose, and an MCP
client reaches the ReAct agent through `ask_question`, which calls
`POST /api/chat/completions`.

## Uploaded files

**Settings → File Management** and `POST /api/documents` take one kind of
request for every file. The server applies the same checks to both.

| File | Becomes | Who can find it |
| --- | --- | --- |
| json, txt or md holding a chat transcript as JSON | A conversation, stored before the request returns (`201`) | Its uploader |
| json, txt or md holding a transcript with a broken message, or a ChatGPT, Claude, Gemini API or ShareGPT chat | Nothing; refused with `422` | No one |
| docx, pptx, html, pdf, any other txt, md or json | A document, queued for the ingestion service (`202`) | Upload managers. It is shared, not private to its uploader |

A file counts as a chat only if a speaker in it has a known role name: user,
human, customer, assistant, ai, bot, model or agent. A chat with only other role
names, in a format not listed above, or saved as plain text, is not recognised
and becomes a shared document.

A document moves through `queued`, `parsing` and `embedding` to `ready`, or to
`failed` with the reason. An API caller polls `GET /api/documents/{file_id}`
until it is one of the last two. The file itself is deleted at that point: only
its text, split into chunks, and their embeddings are kept.

- **Reading:** docx, pptx and html are read locally with Docling, and txt, md and
  json by built-in readers. Pdf pages, and the pictures inside docx and pptx
  files, are sent as images to the `PARSE` model, Nemotron Parse. No link in a
  file is followed.
  When that model does not answer, a pdf's own stored text is used: table layout,
  headings and text inside pictures are lost, and a scanned page fails the
  document. Upload the file again with `replace=true` to read it in full later.
  A single page on which the model finds nothing also gets its stored text, if it
  has any.
  The document's `parser` says how it was read: `docling` (docx, pptx, html),
  `text` (txt, md), `json`, and for a pdf `nemotron-parse` or
  `pdf-stored-text` when any page came from the stored text.
- **Replacing:** `replace=true` uploads a new version. The current one stays
  searchable until the new one is ready, and text that did not change keeps its
  embedding.
- **Finding:** `GET /api/documents/search` returns the closest chunks. Each has
  its page, slide, section or JSON path. The answering agent does not search
  documents yet.
- **Not read:** hidden slides, reviewer comments, files with macros, and files
  that need a password.
- **Personal data:** PII detection covers table columns only. Text in uploaded
  documents is indexed without being checked.

The ingestion service keeps waiting files on its own disk, so it runs as a
single replica.

### Page reader

The `PARSE` model reads pdf pages and the pictures inside docx and pptx files.

- **Key:** `PARSE_API_KEY`, or else the shared `DEFAULT_MODELS_API_KEY` or
  `NVIDIA_API_KEY`. The endpoint and model follow from its prefix (`nvapi-` or
  `sk-`). The shared endpoint and model are never used, because a chat model may
  not be able to read a page.
- **No usable key:** pdf uploads are refused and pictures are skipped. This
  includes a shared `sk-` key when `DEFAULT_MODELS_ENDPOINT` is another
  provider's: that key is not sent to NVIDIA. Set `PARSE_API_KEY` or your own
  `PARSE_ENDPOINT`.
- **Your own server:** it must serve Nemotron Parse, since no other model is
  supported. Set `PARSE_ENDPOINT` to its OpenAI-compatible base URL,
  such as `https://parse.internal:8000/v1`, and `PARSE_MODEL` to the model's name
  there. An endpoint that ends in `/parse` is taken for NVIDIA's hosted API.

Restart the backend and the ingestion service after a change. Files that were
already read stay as they are until you upload them again with `replace=true`.

## Settings

| Where | Setting | Affects |
| --- | --- | --- |
| **Settings → Connections** or `CONNECTION_STRINGS` | Source databases and connection tests | Ingest, answering |
| **Settings → Management** | Every feature flag (catalog ingest, PII detection, semantic layer stages, Semantic Compilation, agent features), Reset Semantic Layer, SQL query timeout (30 s default, text-to-SQL answering only; compilation queries use a hard-coded 120 s cap unless Trino or MySQL falls back to uncapped execution) | Ingest, generate, answering |
| **Settings → Tags**, **Rules** | Tagging rules replayed after each pass | Catalog and ontology labels |
| **Settings → Semantic Input** | Supplements (glossary definitions) and custom prompts | Answering; Supplements also the semantic layer, when their digest is on |
| **Settings → Import / Export** | Ossie YAML import and export, Regenerate Embeddings | Ontology |
| **Settings → Single Sign-On** | SSO | Access |
| Environment (`.env`, Helm values) | `REASONING_*`, `NON_REASONING_*`, `EMBED_*`, `RERANK_*`, `PARSE_*`, `DEFAULT_MODELS_*` | Every model call |
| Environment | `DOCUMENTS_PROCESSING_DIR` | Where [uploaded files](#uploaded-files) are kept while processed |
| Environment | `KUMO_RFM_API_URL`, `KUMO_RFM_API_KEY`, `KUMO_PREDICTION_ENABLED`, `KUMO_MAX_*` | Predictions |
| Environment | `TEXT_TO_SQL_REACT_*` | ReAct limits (see [Limits](#limits)) and the optional `submit` checks |
| Environment | `SEMANTIC_PROBE_BUDGET_SECONDS`, `SEMANTIC_PROBE_MAX_TIMEOUTS`, `SEMANTIC_FK_CHECK_BUDGET_SECONDS` | How long one compile may spend on value probes and on foreign key checks per source |
| Environment | `SEMANTIC_LLM_MAX_INFLIGHT`, `SEMANTIC_FK_VALIDATION_ENABLED`, `TABLE_SQL_ATTRIBUTES_ENABLED` | Compilation concurrency, whether foreign key inference queries the source, and whether terms get table-derived SQL attributes. The last two replace `PREVENT_SEMANTIC_FK_DB_QUERIES` (inverted: `true` there is `SEMANTIC_FK_VALIDATION_ENABLED=false`) and `ENABLE_TABLE_SQL_ATTRIBUTES`, which are no longer read |
| Environment | `TERM_COLUMN_BATCH_SIZE`, `TERM_MAX_TOKENS` | Term extraction: columns per call, and the output token cap of the Term calls |

[`.env.example`](../.env.example) documents every environment variable.
