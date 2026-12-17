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

Each connection can be scoped with a schema allowlist plus
`table_allow_regex` / `table_deny_regex`, applied at catalog extraction. Deny
wins, and names are unqualified and case-sensitive.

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
| Oracle        | `oracle://`                 | yes           |
| Databricks    | `databricks://`             | yes           |
| Snowflake     | `snowflake://`              | yes           |
| ClickHouse    | `clickhouse://`             | yes           |
| Trino         | `trino://`                  | yes           |
| BigQuery      | `bigquery://`               | yes           |
| Amazon Athena | `athena://`                 | yes           |
| Apache Kyuubi | `kyuubi://`                 | yes           |
| HeavyDB       | `heavydb://`                | yes           |
| Microsoft Fabric | `fabric://`              | yes           |
| DuckDB        | `duckdb://`                 | no            |
| SQLite        | `sqlite://`                 | no            |

The registry lives in
[`auto_ontology/connectors/registry.py`](../auto_ontology/connectors/registry.py).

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

### Amazon Athena

An Athena connection binds one data catalog (`AwsDataCatalog` unless the URL
names another), and its Glue databases are the schemas. The host is the AWS
region.

In the UI, choose Amazon Athena. Enter the region, the data catalog, and an
access key ID with its secret access key; add the session token for temporary
credentials. The workgroup and the query result location are optional. You can
enter a schema or select schemas after testing the connection.

```text
athena://us-east-1/AwsDataCatalog?workgroup=ontology&schema=sales
athena://eu-west-1?output_location=s3://my-bucket/athena/&profile=analytics
```

| Parameter           | Meaning |
| ------------------- | ------- |
| `workgroup`         | Workgroup that runs the queries. Defaults to `primary`. |
| `output_location`   | `s3://` location for query results. Needed only when the workgroup stores results in your own bucket and does not set a location itself. Leave it out for a workgroup with Athena-managed query results. |
| `schema`            | Pin the connection to one Glue database. |
| `profile`           | Named AWS profile to take credentials from. |
| `history_workgroup` | Workgroup to read query history from. Repeat it for several. Defaults to `workgroup`. |
| `endpoint_url`      | Athena endpoint override, for a VPC interface endpoint. |
| `max_rows`          | Most rows read from one query's result. Defaults to 50000. |

**Credentials.** A `CONNECTION_STRINGS` URL normally carries none: the AWS
default credential chain supplies them, so the pod's IAM role (IRSA, an ECS
task role, an instance profile) is what Athena sees. A connection saved through
`POST /api/connections` (`type: athena`, with `region`, `database`, and
optionally `workgroup` and `output_location`) must carry an access key pair in
`user` and `password` (plus `session_token` for temporary credentials), because
a saved connection must not be able to borrow the pod's identity. Scope a saved connection with a `schemas` list, as for the other
engines; `schema=` is the `CONNECTION_STRINGS` form.

**Permissions.** The identity needs `athena:StartQueryExecution`,
`athena:GetQueryExecution`, `athena:GetQueryResults` and
`athena:StopQueryExecution` on the workgroup, read access to the Glue Data
Catalog and to the data in S3 (through IAM or Lake Formation). When the
workgroup stores results in your own S3 bucket, it also needs read and write
access to that location: Athena writes results there, and `GetQueryResults`
reads them back with the caller's own `s3:GetObject`. A workgroup with
Athena-managed query results needs no result bucket and no access to one.
Query history additionally needs
`athena:ListQueryExecutions` and `athena:BatchGetQueryExecution`; without them
history is skipped and ingestion continues.

**One connection per catalog name.** Generated SQL is routed to a connection by
its catalog name, as for the other engines, so two connections cannot share
one. Two AWS accounts or regions that both use the default `AwsDataCatalog`
therefore cannot both be connected under that name: register the second
account's Glue catalog in Athena as a data catalog with its own name, and
point the second connection at that. A saved connection whose catalog name is
already connected is rejected. Changing a saved connection's region re-ingests
it, because the same catalog name is a different catalog there. Changing its
access key does not, so do not use an edit to point a connection at another
account's catalog: delete it, wait until its catalog is gone from the UI, and
then create a new one. Deleting removes the ingested catalog in the background,
and a connection recreated under the same name before that finishes can lose
what it has just ingested.

**Cost.** Athena bills by bytes scanned and has no per-query cap a client can
set. Run the connection in a dedicated workgroup with a per-query data usage
limit; a query over the limit is cancelled and that column is left unprofiled.
The profiling sample (`SELECT ... LIMIT 1000`) is cheap, but the
`SELECT DISTINCT` probes read whole columns, so consider turning off
**Distinct Value Scanning** on large tables. A dedicated workgroup has no
analyst queries in its own history, which is what `history_workgroup` is for.
When the connection is limited to certain schemas, history keeps only queries
run with one of them (or none) as the current database; a query run from any
other database is left out even if it names an ingested table in full.

**Query history.** Ingestion reads the recent successful `SELECT` statements of
the connection's workgroup, or of the workgroups named with
`history_workgroup`, and stores their text. In a shared workgroup that is other
people's SQL, with the literal values they typed, and the schema and table
filters do not narrow it. To leave history out, run the connection in a
dedicated workgroup, or do not grant `athena:ListQueryExecutions`.

Athena cannot list a workgroup's executions by time, so each ingestion reads
the listing until it has 10,000 statements or has looked at 50,000 executions,
whichever comes first. In a workgroup with a long history that is about 2,000
API requests per workgroup. A dedicated workgroup keeps this short as well.

**Large results.** A query's result is read up to `max_rows` rows; a longer one
is cut there and a warning is logged. The limit is applied while reading, after
Athena has run and billed the query, so it bounds memory and time, not cost.
The statement timeout covers reading the result as well as running the query.
Metadata queries are not cut.

**Large catalogs.** Metadata is read from `information_schema`, which AWS
recommends filtering when the Glue Data Catalog holds many databases. Set
`schema=` on the URL, or `schemas` on a saved connection, rather than ingesting
the whole catalog.

#### Rolling back to a release without Athena

A release without the Athena connector cannot load an `athena` connection, and
one connection it cannot load leaves it with none at all. It also does not know
that `session_token` is a secret, so it would return a saved one from
`GET /api/connections`. Before downgrading:

1. Delete every Athena connection saved through the API with
   `DELETE /api/connections/{database_name}`. This also removes the catalog
   ingested from it.
2. Remove any `athena://` entries from `CONNECTION_STRINGS`.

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
