<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Auto Ontology

[![#1 on the BEAVER leaderboard](https://img.shields.io/badge/BEAVER_leaderboard-%231-76b900)](https://beaverbench.github.io/#leaderboard)
[![#2 on the BIRD-Interact leaderboard](https://img.shields.io/badge/BIRD--Interact_leaderboard-%232-76b900)](https://bird-interact.github.io/)

## Introduction

Agents can retrieve documents and query databases, but reliability gates agentic analytics: a revenue metric answered faster is worth nothing if the number is wrong. Agents need context to answer accurately: what each business concept means, where it lives, how it connects, how to calculate it, where it comes from, and whether to trust it. An ontology holds that context: a shared, governed map from the concepts people ask about to the data behind them.

NVIDIA Auto Ontology is an open library that drafts an ontology from existing context (schemas, metadata, query history), reconciles definitions across systems, and serves it to any agent harness through MCP, CLI, and API. It complements the semantic models you already own, and [Apache Ossie](https://ossie.apache.org/) keeps it portable. Structured data analytics (text-to-SQL) is the first use case; the library will expand to unstructured data and more kinds of grounded agentic analysis.

The *Auto* in the name covers the first draft. Expert edits and certification remain essential, especially for business logic that schemas and metadata don't capture, such as how finance recognizes revenue or which customers count as active. Auto Ontology reduces the effort so experts spend their time on the judgment calls.

Judge an ontology by the lift it gives agent answers over the same agent without it: higher accuracy, with fewer tool calls and tokens. Measuring that lift takes evals, and good evals take domain expertise: the questions your users actually ask, with answers someone who knows the business has verified. On public benchmarks, Auto Ontology ranks #2 on [BIRD-Interact](https://bird-interact.github.io/) and #1 on [BEAVER](https://beaverbench.github.io/#leaderboard), which test text-to-SQL accuracy in interactive flows with ambiguous user inputs and on large, messy databases.

Auto Ontology has four toolkits:

- **Build:** draft an ontology from schemas, keys, query history, and sampled
  values; experts test, refine, and certify it. See [How it works](#how-it-works).
- **Answer:** serve that context to any agent through MCP, the REST API, or
  agent skills; each answer returns its SQL and steps. See
  [Use it from your agent](#use-it-from-your-agent).
- **Evaluate:** measure accuracy lift over the same model without the ontology,
  on public benchmarks or your own questions. See [Evaluate](#evaluate) and the
  [auto-ontology-eval repository](https://github.com/NVIDIA/auto-ontology-eval).
- **Exchange:** import and export definitions as Apache Ossie YAML with the
  [Auto Ontology converter](https://github.com/apache/ossie-converters/tree/main/nvidia).
  See [Interoperability](#interoperability).

An ontology matters most when:

- questions are varied, open-ended, and ambiguous
- data spans many disparate sources with overlapping or conflicting
  definitions
- meanings must be reused and governed across runs, teams, and agents
- the model or its context budget can't hold the full documentation
- users ask in business terms and need routing to the right source and grain

For a single well-modeled source and a fixed set of questions, direct SQL may be
enough.

## How it works

Auto Ontology works in two stages: it generates an ontology that people
certify, and the agent answers questions from it.

The ontology answers six questions, each with its own element:

| Question                 | Element       | In Auto Ontology                                                                                                 |
| ------------------------ | ------------- | ---------------------------------------------------------------------------------------------------------------- |
| What does it mean?       | Concept       | A term, such as *Customer* or *Invoice Line*, with a description and synonyms                                    |
| Where is it?             | Mapping       | Column attributes tie each term to the tables and columns that hold it                                           |
| What's connected?        | Relationship  | Joins between tables, including bridge tables: declared keys, plus inferred links confirmed against the data     |
| How do I calculate it?   | Metric        | SQL attributes: reviewed SQL under a term, such as a margin, reused so answers compute each measure the same way |
| Where does it come from? | Lineage       | Each term and attribute links to its source tables and columns, and each answer returns its SQL                  |
| Should I use it?         | Certification | Experts certify names, descriptions, and attributes, and certified elements are marked as reviewed               |

**Build:** the ingestion service builds a first draft from the source
databases, and people refine it. Semantic compilation starts once you turn it
on in **Settings → Configurations**.

- **Catalog ingest:** read tables, columns, keys, views, and query history; tag
  PII if you turn on PII detection; embed tables and columns in pgvector.
- **Per table:** profile values with SQL. A model finds foreign key candidates
  and junction tables, writes column descriptions, and names the terms.
- **Across tables:** group copies of a schema into term families, and link
  foreign keys to the terms they reference, keeping an inferred link only when
  the data confirms it. A model attaches foreign key columns left unlinked,
  suggests SQL attributes from query history and for bridge tables, and
  describes each column attribute.
- **Output:** the ontology in Postgres with embeddings in pgvector, which you
  can import or export as Ossie YAML.
- **Certify:** test the draft with real questions in Chat, or with
  `ask_question` over MCP. Refine terms, descriptions, and SQL attributes in
  the UI or through the API, and certify them once they're correct. Edits are
  re-embedded and persisted.

<p align="center">
<img src="./docs/assets/build-lifecycle.png" alt="Build lifecycle: inputs feed generation tools, then experts test and edit in a certify loop with feedback" width="800">
</p>

The [Generate tool flow](./docs/architecture.md#generate-an-ontology) shows
which steps call a model and which are SQL or rules.

The results are graphs you can explore in the UI. In this example, the people
table and its joins are on the left, and its semantic object with relationships
is on the right:

<p align="center">
<img src="./docs/assets/ontology-graph.jpg" alt="Graph of Wide World Importers tables and joins on the left, and the matching ontology terms and relationships on the right" width="800">
</p>

**Answer:** the reasoning model answers each question in a loop, choosing one
tool at a time:

- **`retrieve`:** search the ontology by meaning and by name for business
  concepts, column meanings, and named calculations. Results come back as
  tables and columns with their descriptions and stored values, definitions
  with their SQL, and join paths. The model searches again whenever something
  is missing.
- **`run_sql`:** look at stored values or test a draft. Before the query runs,
  table and column names are checked against the catalog, and tables against
  what `retrieve` showed.
- **`submit`:** give the final query and an explanation. The query is checked
  and run, and an error goes back to the model to fix. A question about the
  data itself, such as which tables exist or what a term means, is answered in
  words: `retrieve` looks it up with `purpose=information`, and `submit` returns
  the answer without SQL.
- **Result:** the answer comes back with its SQL and the steps it took, and a
  chart in Chat.

<p align="center">
<img src="./docs/assets/answer-evaluation-loop.png" alt="Answer flow: the Q&A agent uses retrieve, run SQL, predict, and submit tools against the ontology, database, and Kumo, with certify and feedback loops" width="800">
</p>

If the model reaches its tool-call limit without an accepted query, the agent
reports that the question can't be answered from this data. The
[Answer tool flow](./docs/architecture.md#answer-a-question) shows the loop,
its tools, and its limits.

In Chat, check the ontology against your data: each answer shows its SQL, and you can view the rows, download them as
CSV, or read them as a chart:

<p align="center">
<img src="./docs/assets/qa-example.png" alt="Chat answering which products drive the most revenue and highest customer count, with the generated SQL and a revenue chart" width="550">
</p>

Architecture:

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

| Component           | Technology                        | Role                                                                                 | Port |
| ------------------- | --------------------------------- | ------------------------------------------------------------------------------------ | ---- |
| Frontend            | Next.js, Better Auth, Prisma      | Web UI for chat, catalog, analytics, and settings; auth and RBAC; public API gateway | 3000 |
| Backend             | FastAPI (Python 3.12+), LangChain | Text-to-SQL agent, catalog, ontology APIs                                            | 3001 |
| Ingestion service   | FastAPI (Python 3.12+)            | Ingestion and semantic compilation                                                   | 3002 |
| MCP server          | FastMCP                           | Read-only agent tools over the public API                                            | 3003 |
| Postgres + pgvector | PostgreSQL 17                     | Catalog, ontology, app data, vector store                                            | 5432 |
| HashiCorp Vault     | Optional                          | Connection credential storage                                                        | n/a  |

Browser and API clients go through the web app on port 3000, and MCP clients
through the MCP server on port 3003, which calls the same public API. Keep
ports 3001 and 3002 on a private network anyway: both services answer 401 to
anything that does not come from the web app, apart from the health probes.
Start every service with the same `AUTH_SECRET`; the backend and ingestion
service refuse to boot without one.

Full pipeline detail, with tool-flow diagrams for generating an ontology and
answering a question: [docs/architecture.md](./docs/architecture.md).

## Evaluate

[auto-ontology-eval](https://github.com/NVIDIA/auto-ontology-eval)
measures the accuracy lift: it asks one model a fixed question set with and
without the ontology on [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) and
scores both, as the Answer diagram above shows. Run it on a public benchmark such as BIRD, or on
[your own questions and gold SQL](https://github.com/NVIDIA/auto-ontology-eval#evaluate-your-own-data).

## Use it from your agent

### MCP server

The [MCP](https://modelcontextprotocol.io) server gives any MCP client read-only
tools over the ontology. Each user signs in through Auto Ontology, and every
call runs with that user's permissions.

| Job           | Tools                                                         |
| ------------- | ------------------------------------------------------------- |
| Readiness     | `check_readiness`: can this deployment answer anything at all |
| Terms         | `search_terms`, `get_term`, `get_term_columns`, `get_term_sql_attributes`, `get_sql_attribute`, `describe_table` |
| Questions     | `ask_question`: the answer, the SQL, and the rows             |

Run the server against your deployment:

```bash
AUTO_ONTOLOGY_API_URL=http://localhost:3000 \
  uvx --from "git+https://github.com/NVIDIA/auto-ontology.git#subdirectory=mcp" auto-ontology-mcp
```

Cursor (`~/.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "auto-ontology": { "url": "http://localhost:3003/mcp" }
  }
}
```

Claude Desktop (`claude_desktop_config.json`), bridged with
[`mcp-remote`](https://www.npmjs.com/package/mcp-remote):

```json
{
  "mcpServers": {
    "auto-ontology": {
      "command": "npx",
      "args": ["mcp-remote", "http://localhost:3003/mcp"]
    }
  }
}
```

Restart the client after editing its config, then sign in when it prompts.
Sign-in, configuration, and troubleshooting are in [docs/mcp.md](./docs/mcp.md).

### Agent skills

Three skills teach a coding agent to work with Auto Ontology. Start at
[AGENTS.md](./AGENTS.md).

| Skill                                                                | Covers                                               |
| -------------------------------------------------------------------- | ---------------------------------------------------- |
| [`nvidia-ontology-setup`](./skills/nvidia-ontology-setup/)           | Install, connect sources, compile, prove readiness   |
| [`nvidia-ontology-management`](./skills/nvidia-ontology-management/) | Inspect, model, certify, import/export, and publish  |
| [`nvidia-ontology-query`](./skills/nvidia-ontology-query/)           | Ask questions and validate the SQL, rows, and answer |

### REST API

Ask a question with `POST /api/chat/completions` on the web app's origin. Mint
an API token under the user menu → **API Tokens**. The response is a
server-sent event stream: a `result` event carries the answer, and
`data: [DONE]` ends the stream.

```bash
curl -N http://localhost:3000/api/chat/completions \
  -H "x-api-key: $AUTO_ONTOLOGY_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "How many orders shipped last week?"}'
```

```python
import json
import os

import requests

response = requests.post(
    "http://localhost:3000/api/chat/completions",
    headers={"x-api-key": os.environ["AUTO_ONTOLOGY_API_TOKEN"]},
    json={"question": "How many orders shipped last week?"},
    stream=True,
    timeout=900,
)
response.raise_for_status()

for line in response.iter_lines(decode_unicode=True):
    if not line or not line.startswith("data:"):
        continue
    payload = line.removeprefix("data:").strip()
    if payload == "[DONE]":
        break
    event = json.loads(payload)
    if event["type"] == "result":
        print(event["answer"]["response"])
        print(event["answer"]["sql_code"])
    elif event["type"] == "error":
        raise RuntimeError(event["message"])
```

Event types, multi-turn conversations, and the gateway trust boundary are in
[docs/conversation-api.md](./docs/conversation-api.md). Every other operation is
in the [OpenAPI spec](./docs/openapi/auto-ontology-api.json).

## Interoperability

Auto Ontology is compatible with [Apache Ossie](https://ossie.apache.org/), the
open standard for exchanging semantic models. Ossie includes a
[converter for Auto Ontology](https://github.com/apache/ossie-converters/tree/main/nvidia),
which Auto Ontology uses to import and export model definitions as Ossie YAML.
Use **Settings → Import / Export**, or `POST /api/model/import` and
`POST /api/model/export`.

If an import reports conflicts (HTTP 409), the response lists each one and how
to resolve it. See the [`nvidia-ontology-management`](./skills/nvidia-ontology-management/)
skill for the full workflow.

## Connectors and models

### Sources

Auto Ontology supports these data sources:

- PostgreSQL
- MySQL
- Oracle
- Databricks
- Snowflake
- ClickHouse
- Trino
- Google BigQuery
- Amazon Athena
- Apache Kyuubi
- HeavyDB
- Microsoft Fabric (Warehouse or Lakehouse SQL endpoint; optional install)
- DuckDB
- SQLite

Add connections under **Settings → Connections**, or list them in
`CONNECTION_STRINGS`. See [docs/connections.md](./docs/connections.md) for
URL schemes, scoping, and credential storage.

### Documents and conversations

Admins upload files under **Settings → File Management** or with
`POST /api/documents`. Auto Ontology accepts docx, pptx, pdf, html, txt, md, and
json. A file that holds a chat transcript as JSON becomes a conversation; any
other file becomes a document. Documents are searchable with
`GET /api/documents/search`, and each result names its page, slide, section, or
JSON path.

Chat can answer from documents too. Turn on **Documents in Chat** under
**Settings → Configurations**; it is off by default. An answer then lists the
passages it used under **Sources**, such as "Q3 Review.pptx, slide 2", and
selecting one opens its text. When sources disagree, a certified definition wins
over a document, a document wins over a past conversation, and the answer says so.

Check a chat export before you upload it, because documents are shared:

- **Refused:** a ChatGPT, Claude, or ShareGPT export or a Gemini API chat saved as
  JSON, or a transcript with a broken message.
- **Becomes a shared document:** a chat in another format, one saved as plain text,
  or one with no known role name. The known names are user, human, customer,
  assistant, ai, bot, model, and agent.

Who can use each source:

| Source                             | Who can use it                                                                                     |
| ---------------------------------- | -------------------------------------------------------------------------------------------------- |
| Data (connected databases)         | Everyone who uses chat. With per-user Databricks sign-in, each user sees what their account allows |
| Slack channels                     | Only members of the channel who use the app                                                        |
| Conversations (uploads, app chats) | Only the person who uploaded the transcript or had the chat                                        |
| Documents                          | Everyone who uses chat, once **Documents in Chat** is on. Searching them directly is for admins    |

Documents are shared, not private to the uploader, and their text is not checked
for personal data. Upload only what every user may read.

Conversation memory is off by default. Turn on **Conversation Memory** under
**Settings → Configurations** to let chat use uploaded transcripts, **Learn from
App Chats** to add app chats, and **Learn from Slack Channels** to add
[Slack](./docs/slack/README.md). See
[Uploaded files](./docs/architecture.md#uploaded-files) for how files are
processed.

### Models

Auto Ontology uses five model roles. With an `nvapi-` key, each defaults to an
NVIDIA NIM on [build.nvidia.com](https://build.nvidia.com):

| Role            | Default model                           | What it does                                                                                                             |
| --------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `REASONING`     | `nvidia/nemotron-3.5-lightning-30b-a3b` | Runs the answering agent, builds the ontology, and detects PII                                                           |
| `NON_REASONING` | `nvidia/nemotron-3.5-lightning-30b-a3b` | Rewrites follow-up questions, plans charts, writes PQL for predictions, and runs the quick steps of interactive analysis |
| `EMBED`         | `nvidia/nemotron-3.5-embed-1b`          | Indexes tables, columns, terms, and SQL attributes in pgvector, and matches each question to them                        |
| `RERANK`        | `nvidia/nemotron-3.5-rerank-8b`         | Picks the term that owns each bridge-table SQL attribute during compilation; not used to answer questions                |
| `PARSE`         | `nvidia/nemotron-3.5-parse`             | Reads the pages of uploaded pdf files and the pictures inside docx and pptx files                                        |

To use self-hosted NIM or any OpenAI-compatible endpoint, set
`<ROLE>_ENDPOINT`, `<ROLE>_API_KEY`, and `<ROLE>_MODEL`. Any field you leave
unset falls back to `DEFAULT_MODELS_<FIELD>`, so the simplest setup fills in
`DEFAULT_MODELS_*` and overrides only what differs; `*_API_KEY` also falls back
to the legacy `NVIDIA_API_KEY`. `PARSE` shares only the key, because a chat
model cannot read a page; its endpoint and model follow from the key's prefix
(`nvapi-` or `sk-`) unless you set them. Without a key, pdf uploads are refused
and pictures are skipped. The same happens when `DEFAULT_MODELS_ENDPOINT` is
another provider's: its key is not sent to NVIDIA, so set `PARSE_API_KEY` or your
own `PARSE_ENDPOINT`. Use models that support structured output, and keep the
embedding model the same for ingestion and queries.
[`.env.example`](./.env.example) documents every variable.

**Reading pdf files without Nemotron Parse.** A general model that takes images
can stand in. With an `sk-` key, leave `PARSE_ENDPOINT` unset, set
`PARSE_MODEL=nvidia/qwen/qwen3.6-35b-a3b`, and restart the backend and the
ingestion service. With your own server, set `PARSE_ENDPOINT` to its
OpenAI-compatible base URL. Any model without `parse` in its name is asked for
markdown instead of Parse's own format. It reads scans, tables and headings, but
unlike Nemotron Parse it is not built only for documents, and it can change or
leave out a word. To go back, remove `PARSE_MODEL`, remove `PARSE_ENDPOINT` too
if you set it for that model, and restart. Files that were already read stay as
they are until you upload them again with Replace.

When the page reader does not answer, a pdf is read from the text stored in it,
without its table layout and headings. The same goes for a single page on which
the reader finds nothing. A scanned page has no stored text, so that
document fails.

### Predictions

Set `KUMO_RFM_API_URL` (and `KUMO_RFM_API_KEY` if your endpoint requires
one) to point the agent at KumoRFM, then turn predictions on with the
`kumo_prediction_enabled` feature flag, which is off by default: set
`KUMO_PREDICTION_ENABLED=true` or a `configurations` row, which takes
precedence. The URL alone does not enable predictions.
KumoRFM runs at the endpoint you set, outside Auto Ontology: to answer, the
agent sends it the rows of the tables its search turned up, up to
`KUMO_MAX_TABLES` (20 by default). A prediction that exceeds its table,
memory, or time budget is refused rather than truncated. Review what that
sends, and complete your organization's data review, before you enable it.

## Quickstart

This runs Auto Ontology with Docker Compose against Wide World Importers,
Microsoft's sample sales database. You need Docker with Compose v2,
[uv](https://docs.astral.sh/uv/), and an NVIDIA API key (`nvapi-...`) from
[build.nvidia.com](https://build.nvidia.com).

1. Clone the repository and create `.env`:

   ```bash
   git clone https://github.com/NVIDIA/auto-ontology.git && cd auto-ontology
   cp .env.example .env
   ```

   Then set these values in `.env`:

   ```dotenv
   DEFAULT_MODELS_API_KEY=nvapi-...
   AUTH_SECRET=<a long random string, e.g. from openssl rand -base64 32>
   APP_URL=http://localhost:3000
   POSTGRES_PASSWORD=<a new password>
   CONNECTION_STRINGS=postgresql://postgres:<the same password>@postgres:5432/wideworldimporters
   AUTO_ONTOLOGY_ADMIN_PASSWORD=<a new password>
   PGADMIN_PASSWORD=<a new password>
   ```

   `.env.example` ships no passwords or `AUTH_SECRET`, so set all of the above
   before you start. Compose publishes the web app (3000) on every network
   interface; the backend (3001), ingestion service (3002), pgAdmin (5050), and
   Postgres are bound to `127.0.0.1`. On Linux, use Docker Engine 28.0 or later:
   older versions can let machines on the same network segment reach those
   ports.

   `.env.example` also sets an API key per model role: replace each
   `nvapi-your-api-key-here` with your key, or delete those lines so they fall
   back to `DEFAULT_MODELS_API_KEY`.

2. Start Postgres and load the sample database. The seed script lives in
   auto-ontology-eval; pass it the Postgres password you set:

   ```bash
   docker compose up -d --wait postgres
   git clone https://github.com/NVIDIA/auto-ontology-eval.git ../auto-ontology-eval
   (cd ../auto-ontology-eval && uv sync && cp .env.example .env && \
     POSTGRES_PASSWORD='<the same password>' \
     uv run python scripts/seed/seed_wwi.py --database-name wideworldimporters --drop)
   ```

3. Build and start the rest of the stack:

   ```bash
   docker compose up -d --build
   ```

4. Open <http://localhost:3000> and sign in with `AUTO_ONTOLOGY_ADMIN_EMAIL` and
   `AUTO_ONTOLOGY_ADMIN_PASSWORD` from `.env`. Go to **Settings → Configurations → Semantic
   Compilation** and turn it on. Ingestion runs at startup; compilation starts
   immediately and reports **Semantic compilation is ready** when it finishes.

5. Ask a question in **Chat**:

   > What was revenue for the USB food flash drive - sushi roll in Pennsylvania
   > in June 2015?

   The agent resolves *revenue*, *product*, and *state* to terms in the
   ontology, follows their relationships to the joins it needs, and runs the
   query. The answer comes back with its SQL and the steps that produced it,
   so you can check the result against the source:

   ```text
   Answer:  Revenue for USB food flash drive - sushi roll in Pennsylvania in
            June 2015 was $588.80, from 3 invoice lines.

   SQL:     SELECT SUM(il.extendedprice) AS revenue, COUNT(*) AS invoice_lines
            FROM sales.invoicelines il
            JOIN sales.invoices i             ON il.invoiceid = i.invoiceid
            JOIN warehouse.stockitems si      ON il.stockitemid = si.stockitemid
            JOIN sales.customers c            ON i.customerid = c.customerid
            JOIN application.cities ct        ON c.deliverycityid = ct.cityid
            JOIN application.stateprovinces sp ON ct.stateprovinceid = sp.stateprovinceid
            WHERE si.stockitemname = 'USB food flash drive - sushi roll'
              AND sp.stateprovincename = 'Pennsylvania'
              AND i.invoicedate >= '2015-06-01' AND i.invoicedate < '2015-07-01'

   Steps:   Resolved terms: Invoice Line (revenue), Stock Item, State Province, Invoice
            Joined: invoice line -> invoice -> customer -> city -> state province
            Validated the filter values against the data, then executed
   ```

6. Ask something the data can't answer. Wide World Importers has no
   advertising data, so a question about ad spend has nothing to resolve
   against. An agent connected through [MCP](#mcp-server) looks up the
   question's terms first and asks you to clarify:

   ```text
   You:    What was return on ad spend for the sushi roll flash drive in June 2015?
   Agent:  search_terms "ad spend" -> no term covers it
   Agent:  I can find revenue for that product, but this data has no
           advertising spend, so I can't compute return on ad spend. Do you
           want June 2015 revenue instead, or is ad spend tracked in another
           source I should connect?
   ```

If the UI loads without its left navigation after a restart, the browser is
holding a stale session cookie. Clear site data for `localhost:3000` and sign in
again. For other setup failures, see the
[setup skill's troubleshooting guide](./skills/nvidia-ontology-setup/references/troubleshooting.md).

## Examples

The [Agent Knowledge Foundation examples](https://github.com/NVIDIA/agent-knowledge-foundation-examples) show Auto Ontology working with other NVIDIA tools for optimization, retrieval, and prediction.

## Contributing

We welcome contributions: bug fixes, connectors, documentation, and examples.
Please read the
[Contributing Guidelines](https://github.com/NVIDIA/auto-ontology/blob/main/CONTRIBUTING.md)
before submitting pull requests.

To integrate an agent platform, application, or storage provider with
Auto Ontology,
[open an integration request](https://github.com/NVIDIA/auto-ontology/issues/new?template=integration.yml).

## Reference

| Topic                                   | Doc                                                  |
| --------------------------------------- | ---------------------------------------------------- |
| Services, ports, and Kubernetes deployment with Helm       | [DEPLOYMENT.md](./DEPLOYMENT.md)                     |
| Architecture and pipeline steps         | [docs/architecture.md](./docs/architecture.md)       |
| Connections, scoping, and Vault         | [docs/connections.md](./docs/connections.md)         |
| Authentication, SSO, and API tokens     | [docs/authentication.md](./docs/authentication.md)   |
| Conversation API                        | [docs/conversation-api.md](./docs/conversation-api.md) |
| MCP server                              | [docs/mcp.md](./docs/mcp.md)                         |
| REST API                                | [docs/openapi/auto-ontology-api.json](./docs/openapi/auto-ontology-api.json) |

## License

Auto Ontology is licensed under the [Apache License, Version 2.0](./LICENSE).
SPDX identifier: `Apache-2.0`.

Each NVIDIA-authored source file in this repository carries an SPDX header
of the form:

```text
SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
```

Third-party open-source components used by Auto Ontology are enumerated, with their
upstream licenses and project URLs, in
[`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md). Components added by the
container images are listed separately in
[`CONTAINER_THIRD_PARTY_NOTICES.md`](./CONTAINER_THIRD_PARTY_NOTICES.md).

## Notice and Disclaimer

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or
interacts with external materials. Those retrieved materials are not
distributed with this software and are governed solely by separate terms,
conditions and licenses. You are solely responsible for finding, reviewing and
complying with all applicable terms, conditions, and licenses, and for
verifying the security, integrity and suitability of any retrieved materials
for your specific use case. This software is provided "AS IS", without warranty
of any kind. The author makes no representations or warranties regarding any
retrieved materials, and assumes no liability for any losses, damages,
liabilities or legal consequences from your use or inability to use this
software or any retrieved materials. Use this software and the retrieved
materials at your own risk.

External materials Auto Ontology interacts with at run time:

- Model endpoints you configure, by default the NVIDIA API catalog
  (`integrate.api.nvidia.com`, `ai.api.nvidia.com`), under each provider's and
  model's terms.
- The KumoRFM service, only when `KUMO_RFM_API_URL` is set, under Kumo's terms.
- Your source databases, under your agreements for those systems.

## Security

Report security vulnerabilities as described in [SECURITY.md](./SECURITY.md).
