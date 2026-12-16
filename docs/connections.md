<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Connections and credential storage

Auto-Ontology reads source databases from two places: connections added in the
UI, and the `CONNECTION_STRINGS` environment variable. Use one per deployment,
because the two code paths order them differently:

- **Answering questions** uses UI-managed connections when any exist, and falls
  back to `CONNECTION_STRINGS`.
- **Ingestion** uses `CONNECTION_STRINGS` whenever it's set, and reads
  UI-managed connections only when it's empty.

## Connections added in the UI

Add connections under **Settings → Connections**, or through the API
(`POST /api/connections/test`, then `POST /api/connections`; permission
`connection:manage`).

Connections can be scoped with a schema allowlist plus `table_allow_regex` /
`table_deny_regex`, applied at catalog extraction where the connector supports
those filters. Deny wins, and names are unqualified and case-sensitive.

Where the credentials live depends on whether Vault is configured:

- **Without Vault.** The full connection object, password included, is
  serialized to JSON and stored unencrypted on the catalog's database row in
  Postgres.
- **With Vault.** Credentials are written to Vault, keyed by database name, and
  the catalog row stores none. The database name is the lookup key.

## `CONNECTION_STRINGS`

A comma- or newline-separated list of connection URLs supplied at deploy time
(`.env` for Docker Compose, `--set connectionStrings=...` for Helm). It carries
no schema or table filters. `GET /api/connections/source` reports whether it is set.

The URL scheme selects the connector:

| Engine        | Scheme                      | Add in the UI |
| ------------- | --------------------------- | :-----------: |
| PostgreSQL    | `postgresql://`, `postgres://` | yes        |
| MySQL         | `mysql://`                  | yes           |
| Microsoft SQL Server | `mssql://`, `sqlserver://`, `mssql+pyodbc://`, `sqlserver+pyodbc://` | yes |
| Oracle        | `oracle://`                 | yes           |
| Databricks    | `databricks://`             | yes           |
| Snowflake     | `snowflake://`              | yes           |
| ClickHouse    | `clickhouse://`             | yes           |
| Trino         | `trino://`                  | yes           |
| BigQuery      | `bigquery://`               | yes           |
| Apache Kyuubi | `kyuubi://`                 | yes           |
| HeavyDB       | `heavydb://`                | yes           |
| Microsoft Fabric | `fabric://`              | yes           |
| DuckDB        | `duckdb://`                 | no            |
| SQLite        | `sqlite://`                 | no            |

### Microsoft SQL Server

Microsoft SQL Server connections use SQL authentication through `pyodbc` and
Microsoft ODBC Driver 18 for SQL Server. UI-managed connections use `mssql://`.
For `CONNECTION_STRINGS`, `mssql://` and `sqlserver://` also accept the explicit
`+pyodbc` suffix and select the same driver.
The UI accepts the server, port (1433 by default), user, password, and database
separately. URL-based `CONNECTION_STRINGS` should percent-encode reserved
characters in credentials and database names. The connector uses SQL Server's
`tsql` dialect with `?` parameter markers.

#### Driver prerequisite

Install the Python dependency with `uv sync --extra mssql-odbc`. For containers,
build with `docker build --build-arg WITH_MSSQL_ODBC=true .`. For Compose, set
`WITH_MSSQL_ODBC=true` in `.env` before running `docker compose up -d --build`.

Install Microsoft ODBC Driver 18 separately in every API and ingestion runtime.
Follow Microsoft's
[driver installation guide](https://learn.microsoft.com/sql/connect/odbc/linux-mac/installing-the-microsoft-odbc-driver-for-the-sql-server).
Use Connection Test to check the API runtime, then verify ingestion to check the
driver and credentials in the ingestion runtime.

#### TLS and permissions

The connector requires encryption and validates the server certificate. Make
the issuing CA trusted in both runtimes and use a hostname covered by the
certificate. The connector requests read-only application intent. Grant the SQL
login read access only to the allowed objects in the configured database.

#### Editing a SQL Server connection

An existing UI-managed SQL Server connection is bound to its saved host and
port. You can rotate credentials in place. An update that omits a saved
`schemas` field preserves it; an API update can clear the stored value with
`"schemas": []`. The SQL Server connector applies a non-empty `schemas`
allowlist during catalog extraction (tables, views, columns, primary keys, and
foreign keys); an absent or empty list ingests all visible non-system schemas.

#### Replacing a SQL Server endpoint

The catalog is keyed by database name, and an ingest already running against
the old endpoint can write after cleanup. Reusing the name requires a
maintenance window and a full per-database reset.

> [!WARNING]
> Deleting the connection and running `POST /ingest/delete` removes the
> `catalog_database` row itself. In addition to the old catalog, scoped
> semantic data, and their embeddings, the reset permanently deletes all
> uploaded conversations under that database name (upload records, stored
> turns, conversation graphs, and conversation embeddings, including any turns
> ingested outside the API), along with database-scoped zone targets and
> curated database metadata. Auto-Ontology does not keep the original uploaded
> transcript files, and re-ingesting the replacement SQL Server cannot restore
> them.

Before starting, inspect `GET /api/conversation-uploads` (and the Postgres
`conversation` table if transcripts were ingested via CLI or scripts) and make
sure you have external copies of any transcripts you need to re-upload
afterward. Keep the database absent from `CONNECTION_STRINGS`, leave any
separately launched ingestion jobs for that database stopped, wait for any
in-flight conversation uploads for that name to finish, and pause or block
conversation uploads (`POST /api/conversation-uploads`) and model imports for
that name until the replacement connection is created.

1. Stop every ingestion-service instance and wait for all to exit. Keep the
   API service available only for the administrative calls below and delete
   the old connection with `DELETE /api/connections/{database_name}`. A `200`
   confirms removal of the connection record. The automatic cleanup request
   cannot run while the ingestion service is stopped.
2. Start the ingestion service with the old connection still deleted. When
   its `/health` endpoint reports ready, submit one
   `POST /ingest/delete?database_name={database_name}` directly to the ingestion
   service, with the database name URL-encoded. A `202` confirms acceptance of
   the request.
3. Confirm a fresh `delete_all_data: removed ... for database {database_name}`
   entry in the ingestion-service logs for that attempt. Check that the name
   is absent from both `GET /api/datasources/dbs` and
   `GET /api/conversation-uploads` (`GET /api/datasources/dbs` lists only
   databases with at least one schema, so a scope recreated by a conversation
   upload does not appear there). Then create the replacement connection with
   `POST /api/connections`. Creating a SQL Server connection returns `422` if
   a `catalog_database` row with the same name (ignoring case) still exists or
   was recreated in between, preventing the replacement from attaching to a
   stale or newly populated scope; delete any intervening upload (or repeat
   cleanup) before retrying. Re-upload any saved transcripts only after the
   replacement connection is created.
4. If the service is unavailable, cleanup fails, or its outcome is unknown,
   leave the connection deleted. Once the service can run again, stop all
   ingestion-service instances and wait for them to exit before repeating step
   2. A timed-out request can still have started a cleanup, and a second
   queued cleanup could delete the replacement's catalog.

### BigQuery

A BigQuery connection binds one project, and its datasets are the schemas.
There is no UI form for it yet. A connection saved through
`POST /api/connections` (`type: bigquery`) must carry a service-account JSON
key in `credentials_json`; the account needs **BigQuery Data Viewer** and
**BigQuery Job User** on the project. A `CONNECTION_STRINGS` URL can instead
point at a key file, or omit credentials and run as the pod's Application
Default Credentials:

```text
bigquery://my-project?location=US&credentials=<URL-safe base64 JSON key>
bigquery://my-project?schema=analytics&credentials_file=/secrets/sa.json
```

To query datasets that live in another project (public datasets such as
`bigquery-public-data`, say), give the connection a name in the path and list
its datasets. Jobs are billed to the host project, and `dataset.table` in
generated SQL resolves to the dataset's own project. Only a `CONNECTION_STRINGS`
URL can do this: a connection saved through the API has no `dataset=`
parameters and reads only its own project's datasets.

```text
bigquery://my-billing-project/austin?dataset=bigquery-public-data.austin_311&dataset=bigquery-public-data.austin_crime
```

Every query job is capped at 40 GiB billed (`maximum_bytes_billed=` overrides
it); a profiling query over the cap fails without being billed, and that column
is left unprofiled. Query history is read from `JOBS_BY_PROJECT` only when
`location` is set, and needs `bigquery.jobs.listAll`.

#### Rolling back to a release without BigQuery

A release without the BigQuery connector cannot load a `bigquery` connection,
and one connection it cannot load leaves it with none at all. Before
downgrading:

1. Delete every BigQuery connection saved through the API with
   `DELETE /api/connections/{database_name}`. This also removes the catalog
   ingested from it.
2. Remove any `bigquery://` entries from `CONNECTION_STRINGS`.

After upgrading again, recreate the connections and re-ingest them.

### Microsoft Fabric

The `fabric` connector reads a Fabric Warehouse or a Lakehouse SQL analytics
endpoint. Each connection names one warehouse or lakehouse. The connector runs
read-only `SELECT` and `WITH` queries. Use `TOP` or `OFFSET/FETCH` for row
limits. The connector rejects `LIMIT` before sending a query.

#### Driver prerequisite

Install the optional Python dependencies with `uv sync --extra fabric`.
For containers, build with `docker build --build-arg WITH_FABRIC=true .`.
For Compose, set `WITH_FABRIC=true` in `.env` before running
`docker compose up -d --build`.

These commands install `pyodbc` and `azure-identity`. Install Microsoft's
ODBC Driver 18 for SQL Server separately in every API and ingestion runtime.
The repository does not bundle or install the driver. Follow Microsoft's
[driver installation guide](https://learn.microsoft.com/sql/connect/odbc/linux-mac/installing-the-microsoft-odbc-driver-for-sql-server).

Connection Test checks the API runtime. Run an ingestion to verify the driver
and credentials in the ingestion runtime too.

#### Connection fields

In the UI, choose Microsoft Fabric. Enter the SQL endpoint host, warehouse or
lakehouse name, client ID, client secret, and tenant ID. Copy the host from the
item's SQL connection string setting. The port defaults to 1433. You can enter
a schema or select schemas after testing the connection.

```text
fabric://<client_id>:<client_secret>@<workspace>.datawarehouse.fabric.microsoft.com[:1433]/<warehouse_or_lakehouse>?tenant_id=<tenant_id>
```

URL-encode the client secret. Connections use TLS with `Encrypt=yes`.
The optional `driver` parameter defaults to `ODBC Driver 18 for SQL Server`.
The optional `login_timeout` parameter sets the login timeout in seconds.
Query timeouts cover lock waits and statement execution. Authentication and
connection setup have separate timeouts and can extend the call. The connector
deducts their elapsed time before submitting a query or retry.

A schema allowlist selects exact names first. If no exact name exists, it
matches without regard to case. Fabric can have distinct `Sales` and `sales`
schemas. The connector preserves the names returned by Fabric.

#### Authentication

Fabric accepts Microsoft Entra ID identities. Both modes use a service principal
with a client ID and secret.

- `auth=token` is the default. The connector obtains an Entra token through
  `azure-identity` and passes it to ODBC. This mode requires `tenant_id`.
  Leave Fetch Entra Token in Process checked in the UI.
- `auth=service_principal` lets the ODBC driver sign in with
  `Authentication=ActiveDirectoryServicePrincipal`. This mode does not require
  `tenant_id`. Uncheck Fetch Entra Token in Process to select it.

For structured API connections, `token_auth` defaults to `true`. Set it to
`false` to use driver sign-in.

#### Permissions

Give the service principal the Viewer workspace role, or share the warehouse or
lakehouse with it and grant ReadData access through the SQL endpoint. Grant
`SELECT` on any objects restricted by T-SQL permissions. A Fabric administrator
must enable service-principal access in the tenant settings.

Reading view SQL requires `VIEW DEFINITION` on the view or an enclosing scope.
Read access alone does not expose `sys.sql_modules.definition`. See Microsoft's
[definition permissions](https://learn.microsoft.com/sql/t-sql/functions/object-definition-transact-sql?view=fabric).
The connector returns view definitions, but catalog ingestion does not yet
retain that SQL.

#### Query history

Query-history ingestion is disabled by default. To enable it, check Ingest Query
History in the UI, set `"include_query_history": true` in the structured API
connection, or append `&include_query_history=true` to the URL.

The connector reads recent successful statements from
`queryinsights.exec_requests_history`. These can include other users' SQL and
sensitive literal values. The catalog stores this SQL and uses it in embeddings.
Schema and table filters do not restrict query history.

After changing this option, start an ingestion manually. An ingestion already
in progress keeps its original settings. Turning history off does not cancel
that ingestion or remove SQL and embeddings already stored.

Query Insights requires Contributor or higher. Under Viewer, ingestion logs
one warning and continues without history. Authentication and connection
failures still fail ingestion.

### Oracle

`oracle://user:password@host:1521/service_name`. The path is the **service
name** (not a SID), and it is the connection's database name. The connector
uses `python-oracledb` in thin mode, so no Oracle Instant Client is needed;
Oracle Database 12.1 or later is required.

Thin mode needs the account to have an 11g or 12c password verifier. An
account that only has the 10g one is refused with `DPY-3015`; resetting its
password on a database that allows the newer verifiers fixes that.

Add `?protocol=tcps` to connect over TLS, for example
`oracle://user:password@host:2484/service_name?protocol=tcps`. The server
certificate is always verified: it must chain to a trusted CA and name the
host. There is no option to skip verification, and a TLS connection that fails
it fails rather than falling back to plain TCP.

| Option | Meaning |
|---|---|
| `protocol` | `tcp` (the default) or `tcps`. |
| `ssl_ca` | Path to a PEM file of CAs to trust instead of the system store. |
| `ssl_ca_data` | The same CA as base64 PEM or DER bytes; what the connection form's upload sends. |
| `ssl_server_cert_dn` | Match the certificate subject against this DN instead of the host name. |

The `ssl_*` options need `protocol=tcps`, and an option the connector does not
recognise is an error, so a typo cannot leave a connection unencrypted.

`CONNECTION_STRINGS` splits entries at commas, so percent-encode the commas in a
DN, and its `=` signs with them:

```
oracle://user:password@host:2484/service_name?protocol=tcps&ssl_server_cert_dn=CN%3Ddb.example.com%2CO%3DExample
```
Autonomous Database works over one-way TLS with no CA option once its network
access list allows the host. Mutual TLS (a client wallet) is not supported yet.

Without a schema allowlist only the connecting user's own schema is ingested.
Pick other schemas in the UI to ingest them instead; the account needs `SELECT`
on their tables, and reads metadata from the `ALL_*` dictionary views, so no
DBA privileges are needed. Query history is not collected.

Connect with an account that has only `SELECT` grants. The agent sends only
`SELECT` and `WITH` queries, but a query can call any function the account can
execute, and a function declared `AUTONOMOUS_TRANSACTION` can write even from
inside a query. Only the account's grants rule that out.

#### Rolling back to a release without Oracle

A release without the Oracle connector cannot load an `oracle` connection, and
one connection it cannot load leaves it with none at all. Before downgrading:

1. Delete every Oracle connection saved through the API with
   `DELETE /api/connections/{database_name}`. This also removes the catalog
   ingested from it.
2. Remove any `oracle://` entries from `CONNECTION_STRINGS`.

After upgrading again, recreate the connections and re-ingest them.

## Vault

Vault is off by default. It turns on only when all four of these are set:

- `VAULT_ADDR`
- `VAULT_NAMESPACE`
- `VAULT_ROLE_ID`
- `VAULT_SECRET_ID`

`VAULT_AUTH_MOUNT` and `VAULT_KV_MOUNT` are optional overrides. A partial
configuration is ignored with a warning, and credentials fall back to plaintext
storage in Postgres.
