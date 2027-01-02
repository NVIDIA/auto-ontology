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
no table filters. Some connectors honor a schema scope in the URL during
ingestion: PostgreSQL and Redshift with `?schemas=schema1,schema2`, and
Snowflake, Trino, BigQuery and Athena with `?schema=...`.
`GET /api/connections/source` reports whether it is set.

The URL scheme selects the connector:

| Engine        | Scheme                      | Add in the UI |
| ------------- | --------------------------- | :-----------: |
| PostgreSQL    | `postgresql://`, `postgres://` | yes        |
| Amazon Redshift | `redshift://`             | yes           |
| MySQL         | `mysql://`                  | yes           |
| Microsoft SQL Server | `mssql://`, `sqlserver://`, `mssql+pyodbc://`, `sqlserver+pyodbc://` | yes |
| Oracle        | `oracle://`                 | yes           |
| Databricks    | `databricks://`             | yes           |
| Snowflake     | `snowflake://`              | yes           |
| ClickHouse    | `clickhouse://`             | yes           |
| Trino         | `trino://`                  | yes           |
| PrestoDB      | `presto://`                 | yes           |
| BigQuery      | `bigquery://`               | yes           |
| Amazon Athena | `athena://`                 | yes           |
| Apache Kyuubi | `kyuubi://`                 | yes           |
| HeavyDB       | `heavydb://`                | yes           |
| Microsoft Fabric | `fabric://`              | yes           |
| DuckDB        | `duckdb://`                 | no            |
| ODBC (any driver) | `odbc://`               | optional      |
| SQLite        | `sqlite://`                 | no            |

The registry lives in
[`auto_ontology/connectors/registry.py`](../auto_ontology/connectors/registry.py).

### Microsoft SQL Server

Microsoft SQL Server connections use SQL authentication through `pyodbc` and
Microsoft ODBC Driver 18 for SQL Server. UI-managed connections use `mssql://`.
For `CONNECTION_STRINGS`, `mssql://` and `sqlserver://` also accept the explicit
`+pyodbc` suffix and select the same driver.
The UI accepts the server, port (1433 by default), user, password, and database
separately. URL-based `CONNECTION_STRINGS` should percent-encode reserved
characters in credentials and database names. The connector uses SQL Server's
`tsql` dialect with `?` parameter markers.

Catalog extraction reuses a connection on the calling thread and closes it
when extraction ends. A failed statement discards the session. The next call
opens a new one without automatically replaying the failed SQL. Agent queries
use separate sessions. For three-part references, case may differ from `DB_NAME()`
when the server collation ignores case. Otherwise match the database name
exactly or use `schema.table`. For SQL Server column methods such as
`r.shape.STArea()`, qualify the base table (for example, `FROM dbo.regions AS r`)
and use the column spelling in the catalog. The agent needs an unambiguous
table and column to distinguish a method call from a cross-database function.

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

To change the host, port or user, enter the password again before testing
or saving. The database name and connector type stay fixed. Only point a
connection at the same logical database, since the catalog and conversation
uploads remain associated with its name. After a successful connection test,
choose **Next → Select Schemas** to restrict extraction to specific schemas.
Leave the selection empty to include all visible non-system schemas. On an API
update, omitting `schemas` preserves the saved selection. Send `"schemas": []`
to clear it.

The allowlist applies to tables, views, columns, primary keys and foreign keys.
A refresh that returns at least one table reconciles the catalog with the
selection. If no tables match, ingestion skips the catalog write and syncs
embeddings from the last stored catalog. Previously indexed tables can still
appear in search. Check the selection and the login's metadata visibility
before relying on a refresh to remove previously visible tables.

#### Rolling back to a release without SQL Server

A release without the SQL Server connector cannot build URLs for saved `mssql`
or `sqlserver` connections and cannot load `mssql://` or `sqlserver://` entries
from `CONNECTION_STRINGS`. On those older releases, a single unrecognized saved
connection causes the connector registry and semantic scheduler to discard the
entire saved connection list, stranding unrelated healthy sources as well.

Withdraw every SQL Server connection record and URL **before** older API or
ingestion images take over. A destructive catalog reset (`POST /ingest/delete`)
is **not** required to roll back application code.

1. **Inventory SQL Server artifacts** before rolling back:
   - List saved connections with `GET /api/connections` and note every entry
     whose `connection.type` is `mssql` or `sqlserver` (ignoring case).
   - Check `GET /api/connections/env` and every API and ingestion deployment
     manifest or `.env` file for `mssql://`, `sqlserver://`,
     `mssql+pyodbc://`, `sqlserver+pyodbc://`, `mssql+pymssql://`, or
     `sqlserver+pymssql://` entries in `CONNECTION_STRINGS`.
2. **Withdraw incompatible saved records without resetting the catalog**
   (recommended when you want to preserve discovered metadata, curated semantic
   state, and uploaded conversations):
   - **If Vault is configured**, delete the Vault secret for each SQL Server
     `database_name` (older releases read Vault before `catalog_database.connection`).
   - Clear the saved connection JSON on those rows in Postgres while keeping
     the `catalog_database` rows and their child tables intact:
     ```sql
     UPDATE catalog_database
     SET connection = NULL
     WHERE connection IS NOT NULL
       AND lower(connection->>'type') IN ('mssql', 'sqlserver');
     ```
   - Alternatively, if you prefer withdrawing through the API without deleting
     ingested data, stop every ingestion-service instance first, call
     `DELETE /api/connections/{database_name}` (which synchronously removes the
     Vault secret and clears `catalog_database.connection`, while the
     best-effort reset request cannot run), and do **not** run
     `POST /ingest/delete` afterward.
   - Remove every SQL Server URL from `CONNECTION_STRINGS` in both the API and
     ingestion runtime configurations.
   - *(Only if you intentionally want to drop the SQL Server catalog, semantic
     layer, and uploaded conversations, back up any uploaded transcripts first
     and call `DELETE /api/connections/{database_name}` while the ingestion
     service is running **instead of** the Vault-deletion and `UPDATE` steps
     above — calling `DELETE` after those steps already cleared the connection
     returns `404` and skips the reset. An HTTP `200` response confirms only
     that the Vault secret and connection record were removed; the
     ingested-data reset runs best-effort and asynchronously in the ingestion
     service, so `200` does not confirm the reset completed.)*
3. **Run the pre-downgrade verification checkpoint** before deploying older
   images:
   - Confirm `GET /api/connections` contains no `mssql` or `sqlserver` entries.
   - Confirm `GET /api/connections/env` and the target API/ingestion manifests
     contain no `mssql` or `sqlserver` URLs.
   - Confirm Postgres returns zero rows for:
     ```sql
     SELECT name
     FROM catalog_database
     WHERE connection IS NOT NULL
       AND lower(connection->>'type') IN ('mssql', 'sqlserver');
     ```
   - If Vault is configured, confirm no Vault secrets remain under the
     withdrawn SQL Server `database_name` keys.
   - If you chose the optional drop path in Step 2, confirm the ingested
     catalog, semantic layer, and uploaded conversations were actually removed
     before Step 4: verify each dropped SQL Server database no longer has a
     row in `catalog_database` (its cascade sweeps child catalog and uploaded
     conversation rows together with the semantic rows in one transaction) and
     check the ingestion-service logs for reset completion without errors (if
     rows remain, invoke `POST /ingest/delete` on the ingestion service with
     `database_name` as a query parameter and re-verify).
4. **Roll back application images** and verify that unrelated saved sources
   still load in `GET /api/connections`, chat, and scheduled ingestion.
5. After upgrading, restore the connection settings for the original database
   and verify the first refresh.

### PrestoDB

Each PrestoDB connection binds one catalog. Add multiple connections to ingest
multiple catalogs. In the UI, fill in the host, user, and catalog, then select the
schemas to ingest. You can also enter one schema directly. For deploy-time
configuration, use `?schema=<name>` to bind the session and ingest that schema.

```dotenv
CONNECTION_STRINGS=presto://analyst@presto.example.com:8080/hive?schema=analytics
```

The official PrestoDB Python client uses HTTP on port 8080 by default. For a
pasted endpoint without a port, `https://` defaults to 443 and `http://` to 80.
An explicit port overrides the endpoint's port. A password enables HTTP Basic
authentication and requires HTTPS. When no transport scheme is specified or
pasted, the connector uses HTTPS for a password or ports 443 and 8443.
Certificate verification is on by default. For a private CA, provide its PEM
bundle path on the Auto Ontology server as `ca_bundle` in the URL or **TLS CA
Bundle** in the UI. The PEM file must be readable by each Auto Ontology service
that opens the connection. A CA bundle requires HTTPS with certificate verification
enabled and takes precedence over `REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE`.
URL values containing reserved characters must be percent-encoded.

Auto Ontology reads tables, columns, and view definitions from the catalog's
`information_schema`. PrestoDB does not expose primary or foreign keys through
that interface, and `system.runtime.queries` is transient coordinator state.
The connector therefore does not ingest warehouse key metadata or query history.
Queries use the Presto SQL dialect. The client returns values such as
`DECIMAL`, `DATE`, and `TIMESTAMP` as strings. Capped queries set PrestoDB's
`query_max_run_time` for the query session. The connection test checks that
the configured user can set this property. If the coordinator denies it, ask
a PrestoDB administrator to grant the user that permission.

#### Rolling back to a release without PrestoDB

A single PrestoDB connection can prevent an older ingestion service from
loading other connections. Before downgrading:

1. Remove all `presto://` entries from `CONNECTION_STRINGS`.
2. Avoid downgrading while saved PrestoDB connections exist.

Deleting a saved connection can permanently remove user-authored semantic
definitions that re-ingestion cannot restore. Cleanup is asynchronous and
can also affect a replacement connection with the same database name.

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
region. In the UI, choose Amazon Athena and enter the region, the catalog and
an access key pair, plus the session token if the credentials are temporary.
The workgroup and the result location are optional.

```text
athena://us-east-1/AwsDataCatalog?workgroup=ontology&schema=sales
athena://eu-west-1?output_location=s3://my-bucket/athena/&profile=analytics
```

| Parameter               | Meaning |
| ----------------------- | ------- |
| `workgroup`             | Workgroup that runs the queries. Defaults to `primary`. |
| `output_location`       | `s3://` location for query results, when the workgroup does not set one. Leave it out for Athena-managed query results. |
| `schema`                | Pin the connection to one Glue database. |
| `profile`               | Named AWS profile to take credentials from. |
| `session_token`         | Session token for a temporary key pair in the URL. |
| `include_query_history` | `true` to ingest query history. Off by default. |
| `history_workgroup`     | Workgroup to read query history from. Repeatable. Defaults to `workgroup`. |
| `endpoint_url`          | Endpoint override for a VPC endpoint. Must be `https://`; `http://` is accepted only for `localhost`, `127.0.0.1` and `::1`. |
| `max_rows`              | Most rows read from one query's result. Defaults to 50000. |

`profile`, `history_workgroup`, `endpoint_url` and `max_rows` can only be set
in a `CONNECTION_STRINGS` URL. A connection saved through the API is scoped
with a `schemas` list; a `schema` field sent there is dropped.

A `CONNECTION_STRINGS` URL normally carries no credentials and runs as the
pod's IAM role. It can carry a key pair instead, as
`athena://<access key ID>:<secret access key>@us-east-1/...`; percent-encode
the secret and the session token. A connection saved in the UI or through
`POST /api/connections` (`type: athena`) must carry an access key pair, in
`user` and `password`, so that it cannot borrow the pod's identity. Editing its
region, workgroup, result location, query history setting or access key ID asks
for the credentials again, and changing the region re-ingests it.

The identity needs `athena:StartQueryExecution`, `athena:GetQueryExecution`,
`athena:GetQueryResults` and `athena:StopQueryExecution` on the workgroup, and
read access to the Glue Data Catalog and the data in S3. When results go to your
own bucket, it needs read and write access to the result location and
`s3:GetBucketLocation` on the bucket. A catalog other than `AwsDataCatalog`
needs `athena:GetDataCatalog` on its `datacatalog` resource, and a federated one
also `lambda:InvokeFunction` on its function. Encrypted data or results need
access to the KMS key, and Lake Formation tables `lakeformation:GetDataAccess`.

Each connection needs its own catalog name. To connect a second account or
region, register its Glue catalog in Athena under another name and point the
connection at that. When a connection is scoped to exactly one schema,
unqualified table names resolve to it; otherwise table names in SQL should be
qualified with their schema.

Athena bills by bytes scanned and a client cannot cap a query, so run the
connection in a dedicated workgroup with a per-query data usage limit, and
scope it to the schemas you need. A query stopped by that limit, or by a lack
of resources, is not treated as bad SQL: a foreign-key check that hits it is
listed as skipped, not counted as no match. A query result longer than
`max_rows` is cut there and a warning is logged; metadata queries are not cut.
Profiling reads the first rows of a table, not a random sample, because Athena
would scan, and bill for, the whole table to pick one. On a table loaded by
date, those rows can all come from one day.

Numbers, booleans, `date` and `timestamp` are converted in results. Other types
stay as Athena's text, such as `time`, `timestamp with time zone`, `varbinary`,
`array`, `map` and `row`; `CAST(... AS JSON)` makes the last three unambiguous.

With `include_query_history=true` (Ingest Query History in the UI), ingestion
reads successful `SELECT` statements that finished in the last 24 hours in the
connection's workgroup, or in those named by `history_workgroup`, and stores
their text. In a shared workgroup that is other people's SQL, with the values
they typed. Statements that ran in a database that is not ingested, read another
catalog, or name tables that cannot be worked out are left out. Reading history
needs `athena:ListQueryExecutions` and `athena:BatchGetQueryExecution`. Athena
cannot list it by time, so each ingestion reads a workgroup's executions in
batches of 50, two API calls each, until it has looked at 50,000 or kept 10,000.
After changing the history setting or the workgroup, start an ingestion
manually. Turning history off does not remove SQL already stored.

#### Rolling back to a release without Athena

A release without the Athena connector cannot load an `athena` connection, and
one connection it cannot load leaves it with none at all. Before downgrading:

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

### Amazon Redshift

`redshift://user:password@host:5439/database`, for a provisioned cluster or a
Serverless workgroup endpoint. Other query parameters go to libpq unchanged,
except `schemas=schema1,schema2`, the ingestion allowlist. Without `sslmode` the
connection uses `sslmode=require` (encrypted, certificate not checked). An
`sslmode` that allows plaintext (`disable`, `allow`, `prefer`) is refused, since
the password would travel unencrypted. Set
`?sslmode=verify-full&sslrootcert=system` to check the certificate and host name
against the system CA store, or pick the SSL mode in the connection form
(Require or Verify full; libpq accepts `sslrootcert=system` only with
`verify-full`). `verify-full` needs the cluster endpoint as the host: a private
IP or VPC endpoint fails the host-name check. psycopg's binary package brings its
own OpenSSL with an empty default CA store; the container image sets
`SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` for it, and outside the image
`SSL_CERT_FILE` must point at a CA bundle (for example the OS one) or every
`verify-full` connection fails with "certificate verify failed". The connector is the Postgres one
with Redshift's differences:

- SQL is generated and checked as the `redshift` dialect, and the agent gets
  Redshift-specific rules (no `FILTER`, `DISTINCT ON` or `STRING_AGG`; integer
  `AVG` and division truncate).
- Late-binding views (`WITH NO SCHEMA BINDING`) have no columns in
  `pg_attribute`; their columns are read from `svv_columns`. A view whose
  source is gone or unreadable is left out of the catalog.
- Query history comes from `sys_query_history`: successful `SELECT` statements
  run in the connected database in the last 24 hours, newest first, at most
  10,000. The user sees only its
  own queries unless it has the `sys:monitor` role or is a superuser.
- Primary and foreign keys are read as declared. Redshift does not enforce
  them, so they are only as accurate as the DDL.
- A statement cancelled by the query timeout reports "Query cancelled on user's
  request", the same words as a cancel by an administrator or a WLM query
  monitoring rule. It counts as the timeout only once the timeout has run out;
  an earlier cancel is reported as it is.

Connect with a user that has `USAGE` on the schemas and `SELECT` on the tables
to catalogue. In the UI, select schemas after testing the connection; leave the
selection empty to ingest every schema. External (Spectrum) schemas are not
catalogued, and the schema list leaves them out.

A Redshift connection previously added as `postgresql://` keeps working
through the Postgres connector, without the differences above.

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

### ODBC (any driver)

The `odbc` connector reads the target DBMS's own metadata through ODBC, so it works
with any DBMS that has an ODBC driver. A connection uses one of the connection-string
forms of the ODBC specification (see "Connection forms" below):

```
odbc://user:password@/?dsn=MyDSN[&catalog=<catalog>][&dialect=<name>]
odbc://user:password@/?filedsn=/path/to/source.dsn
odbc://user:password@/?driver=My+Driver&Server=db.example.com&Port=1111
```

| Parameter | Meaning |
|---|---|
| `dsn`, `filedsn` or `driver` | Exactly one is required. `filedsn` and `driver` must be approved by the deployment; see "Approving drivers and File DSNs". |
| `catalog` | The catalog (qualifier) this connection covers. If omitted, the driver's default (`SQL_DATABASE_NAME`). If the driver lists catalogs and that name is not one of them, its only catalog is used (SQLite: `main`; the driver reports the file's path), and with several the connection asks for `catalog=`. A `catalog` the driver does not list, or will not make the current one (`SQL_ATTR_CURRENT_CATALOG`), is refused: for the latter, use a DSN bound to it. Both are found when the connection is saved, which connects once. |
| `dialect` | A sqlglot dialect name, overriding the one inferred from the engine. An unknown name (e.g. `postgresql` for `postgres`) is refused when the connection is saved. |
| `metadata_database` | The connection's name for routing. The UI sets it from "Connection Name". |
| `login_timeout` | Whole seconds; default 30, 0 for no limit. |
| `readonly`, `autocommit` | `readonly=true` asks the driver for read-only access (advisory, see below); `autocommit` defaults to true. Both take `true`/`false`, `1`/`0`, `yes`/`no` or `on`/`off`; any other value, empty included, is refused, so a typo cannot flip the setting. With `autocommit=false`, a failed statement is rolled back, so it cannot leave the shared connection in an aborted transaction. |
| `decimal_mode` | How DECIMAL and NUMERIC values are read: `text` (default), `binary` or `locale`. See "Decimals are read as text". |
| anything else | Passed to the driver verbatim as an ODBC attribute (`Server`, `Port`, `Database`, ...). With a DSN or File DSN, only attributes the deployment allows; see "Approving drivers and File DSNs". |

Each parameter above may appear only once, and so may each driver attribute (ignoring
case): drivers differ on which of two values they take. In the connection form, the
"Attributes" field cannot set `dsn`, `filedsn`, `driver`, `catalog`, `dialect` or
`metadata_database`: those have their own fields, and a second value would change
what the connection is routed by. It can set `login_timeout`, `readonly`,
`autocommit` and `decimal_mode`, which have no field of their own. They are the
connector's settings, not ODBC attributes: they never reach the driver, so they
cannot override a DSN and `ODBC_DSN_ATTRIBUTES` does not apply to them.

The user name and password go in the URL's userinfo, never in the query string.
Only the userinfo is redacted from logs, so `PWD=` and `Password=` parameters are
refused; `UID=` and `User=` are refused too, since a second user name next to the
userinfo's would leave the driver to pick one.
Attribute names are checked too:

- A name holds letters, digits, `_`, `.`, `-` and inner spaces only. A `;`, `=`
  or brace would end the attribute and start another in the native connection
  string, so it is refused.
- Names that look like credentials (containing `pwd`, `passw`, `secret`, `token`,
  `apikey`, `accesskey`, `privatekey` or `credential`) are refused. Attributes are
  stored and returned in plain text to anyone who can read the connection; put
  driver-specific secrets in the DSN instead.
- `SAVEFILE` is refused: the driver manager would write a File DSN to that path.

#### Approving drivers and File DSNs

Both driver managers load whatever `Driver=` names, and unixODBC also accepts a
path to a shared library there. A File DSN can name any driver. So the deployment,
not whoever saves a connection, decides which of these are allowed:

| Setting | Effect |
|---|---|
| `ODBC_ALLOWED_DRIVERS` | Comma-separated driver names from `odbcinst.ini` (case ignored) that `driver=` may use. Unset: no DSN-less connections. A path to a driver library is refused unless it is listed here exactly. |
| `ODBC_FILEDSN_DIRS` | Directories (comma- or path-separator-separated) that may hold File DSNs. `filedsn=` must be an absolute path inside one of them. Unset: no File DSNs. |
| `ODBC_DSN_ATTRIBUTES` | Comma-separated attribute names (case ignored) that a `dsn=` or `filedsn=` connection may add to the DSN. Unset: none. |

A `dsn=` connection needs no approval of its own: the DSN is defined by the operator
in `odbc.ini`. But any attribute given with a DSN overrides the DSN's own value, and
the DSN may hold a user name and password: `dsn=Prod&Server=other.example` would send
Prod's password to `other.example`. Each driver names its host setting differently
(`Server`, `Host`, `Address`, `Servername`, ...), so no list of forbidden names would
be complete. Attributes on a DSN connection are therefore refused unless the operator
lists them in `ODBC_DSN_ATTRIBUTES`; list only ones that cannot redirect the
connection, such as Virtuoso's `WideAsUTF16`. `driver=` connections may set any
attribute: they carry their own endpoint and credentials. For the same reason, an edit
that changes the DSN, File DSN, driver or attributes does not reuse the stored
password: leave it blank and the save is refused until it is typed again.

The check runs when a connection is saved and again before every
connect, in the API and the ingestion runtime alike, so set these the same way in
both.

Install the optional dependency with `uv sync --extra odbc`. A driver manager
(unixODBC or iODBC) and the DBMS's ODBC driver are system packages, installed
separately in every API and ingestion runtime.

For containers, build with `docker build --build-arg WITH_ODBC=true .`, or for Compose
set `WITH_ODBC=true` in `.env` before `docker compose up -d --build`. That installs
pyodbc and unixODBC into the backend and ingestion images. It does not install any
DBMS's driver: add the driver package and its `odbcinst.ini` entry in an image built
on top, and mount the DSNs (`/etc/odbc.ini`, or `ODBCINI`) and File DSNs. Set
`ODBC_ALLOWED_DRIVERS`, `ODBC_FILEDSN_DIRS` and `ODBC_DSN_ATTRIBUTES` in `.env`; both
services read them at run time. Mount the same DSN definitions into both, too: each
resolves `dsn=` on its own, and a User DSN wins over a System DSN of the same name, so
differing files would put one source's catalog behind another source's queries.

#### Connection forms

pyodbc hands the connection string to the driver manager (`SQLDriverConnectW`) and
adds nothing of its own, so which forms work is decided by the driver manager and the
driver. The connector builds the keyword for each; here is what each form did, on
both driver managers, against OpenLink Virtuoso:

| Form | URL | unixODBC 2.3.14 | iODBC 3.52.16 |
|---|---|---|---|
| User DSN | `dsn=Name` | works | works |
| System DSN | `dsn=Name` | works with `&WideAsUTF16=Yes`\* | works with `&WideAsUTF16=Yes`\* |
| User and System DSN with one name | `dsn=Name` | the User DSN is used | the User DSN is used |
| File DSN | `filedsn=/path/x.dsn` | **fails** (`IM002`) | works |
| Direct, by driver name | `driver=Name&HOST=...` (also `Address=`, `SERVER=`) | works | works |
| Direct, by driver path | `driver=/path/driver.so&...` | works | fails |

The connector refuses a driver path unless `ODBC_ALLOWED_DRIVERS` lists it exactly (see
"Approving drivers and File DSNs"), and even a listed path works only where the driver
manager accepts paths: on iODBC above it fails. The rows record what the driver managers do.

\* Virtuoso-specific, measured on both driver managers: see "A System DSN can lose driver options" under Caveats.

Whether a DSN is a User or a System DSN is the driver manager's business (where it
searches, and in what order); the URL is the same. A File DSN holds a DSN's keywords
in a `.dsn` file instead of in `odbc.ini`. `DRIVER=` is, in the specification, the
driver's registered name; a path is an extension some driver managers accept.

**What is read, and how.** Tables, columns, primary keys and foreign keys come from
the ODBC catalog calls (`SQLTables`, `SQLColumns`, `SQLPrimaryKeys`,
`SQLForeignKeys`), not from `information_schema`. The engine's identity, quoting
and catalog usage come from `SQLGetInfo`. Catalog result sets use ODBC 2 or ODBC 3
column names depending on the driver and the call, so columns are read by position.

**Catalogs and schemas.** A connection covers one catalog and addresses objects as
`catalog.schema.table`; engines with several catalogs, such as Virtuoso
qualifiers, need one connection per catalog. Schema names repeat across catalogs
(on the Virtuoso instance tested, `DBA` appears in most of 38 catalogs), so the catalog is what tells
them apart. The schema picker lists the covered catalog's schemas, and the
`schemas` allowlist is case-insensitive. `INFORMATION_SCHEMA` is never ingested.

**The connector leaves driver-manager settings to the driver manager.** It passes
pyodbc no encodings, DSN overrides or wide-character options, so a DSN,
`odbc.ini` and `odbcinst.ini` behave as they do for any other ODBC client.

#### Using iODBC

Stock pyodbc builds link unixODBC. To use iODBC, build pyodbc from source against
`iODBC.framework`. pyodbc's macOS build asks `odbc_config` for flags, so a stand-in
that prints iODBC's does the job. This is how it was built and tested here, from a
local copy of the pyodbc 5.5.0 source (iODBC 3.52's headers predate ODBC 3.8, hence the
`-D`; pyodbc only uses that constant if a caller asks for `odbcversion = "3.8"`):

```sh
# a stand-in `odbc_config` in a directory placed first on PATH, printing two lines:
#   compile: -F/Library/Frameworks -I/Library/Frameworks/iODBC.framework/Headers -DSQL_OV_ODBC3_80=380UL
#   link:    -F/Library/Frameworks -framework iODBC
PATH=/path/to/stand-in-dir:$PATH uv pip install --no-binary pyodbc --no-deps --reinstall pyodbc==5.5.0
otool -L "$(python -c 'import pyodbc; print(pyodbc.__file__)')"   # expect iODBC.framework, not libodbc
python -c "import pyodbc; print(pyodbc.SQLWCHAR_SIZE)"          # 4 means iODBC's wchar_t
```

iODBC's `SQLWCHAR` is `wchar_t` (4 bytes on macOS) while pyodbc speaks UTF-16, so
**tell iODBC that its application speaks UTF-16**, either way:

- the environment variable `ODBC_APP_UNICODE_TYPE=utf16`, or
- `AppUnicodeType = utf16` in the `[ODBC]` section of `odbcinst.ini`.

Without it iODBC cannot read the DSN and its own error text is garbled. When the
connector sees that failure with a 4-byte `SQLWCHAR`, it raises
`ODBCConfigurationError` naming these two settings, and changes nothing itself. This
is a driver-manager-wide setting. It has no effect in a DSN section, in
`[Default]` or `[ODBC]` of `odbc.ini`, or in a driver's section of `odbcinst.ini`.
unixODBC needs nothing. The driver's own `WideAsUTF16` DSN option made no difference
in testing and is left to the DSN.

#### Testing with both driver managers

The connector is meant to behave identically on unixODBC and iODBC, and the live
tests are written so that nothing in them depends on which one is loaded. Run them
once per driver manager against any reachable DBMS:

```sh
export AUTO_ONTOLOGY_ODBC_TEST_URL='odbc://user:password@/?dsn=MyDSN'
export AUTO_ONTOLOGY_ODBC_TEST_SLOW_SQL='<a statement that runs for several seconds>'  # optional: timeout test
# Only if the URL adds attributes to the DSN (e.g. &WideAsUTF16=Yes): allow them
export ODBC_DSN_ATTRIBUTES=WideAsUTF16

# unixODBC (the default pyodbc build)
uv run pytest auto_ontology/connectors/tests/test_odbc_live.py

# iODBC (a pyodbc built against it, see above)
PYTHONPATH=/path/to/iodbc-pyodbc ODBC_APP_UNICODE_TYPE=utf16 \
  uv run pytest auto_ontology/connectors/tests/test_odbc_live.py
```

They cover the catalog calls, that every column belongs to an ingested table, that
keys reference ingested tables, non-ASCII text, that the connection stays usable after
repeated failed statements, decimal values and the statement timeout. Without the
URL the whole module is skipped as one test, and CI does not install the extra.

#### Caveats

- **What was tested.** All on macOS (arm64) with pyodbc 5.5.0:
  - **[OpenLink Virtuoso 8.3](https://virtuoso.openlinksw.com/)**, through its own
    ODBC driver, with unixODBC 2.3.14 and iODBC 3.52.16: the full live test suite. On both driver managers the same
    checks gave identical results across 38 catalogs: tables, columns, primary and
    foreign keys, view text, schemas, queries, decimals, timeouts.
  - **SQLite**, through the OpenLink SQLite driver: connection, catalog and
    qualified-name checks.
  - **[Informix 11](https://www.openlinksw.com/drivers/informix/odbc/),
    [Oracle 18](https://www.openlinksw.com/drivers/oracle/odbc/),
    [SQL Server 2017](https://www.openlinksw.com/drivers/sql-server/odbc/),
    [PostgreSQL 12](https://www.openlinksw.com/drivers/postgresql/odbc/) and
    [MySQL 8.0](https://www.openlinksw.com/drivers/mysql/odbc/)**,
    through OpenLink UDA Multi-Tier on iODBC: connection, catalog and
    qualified-name checks. SQL Server, PostgreSQL and MySQL were also exercised for
    dialect choice, statement timeouts and view text.

  The full live suite has only been run against Virtuoso. Other drivers, including
  each engine's own vendor driver, are untested.
- **Not run through the ingestion pipeline.** Verification was at the connector
  level. The full ingest (catalog extraction into Postgres plus embeddings) was not
  run with this connector.
- **Error codes differ by driver manager.** iODBC reports ODBC 2 SQLSTATEs (`S1T00`,
  `S1000`, `37000`) where unixODBC reports ODBC 3 (`HYT00`, `HY000`, `42000`). The
  connector accepts both spellings of a timeout; do not match on one.
- **A System DSN can lose driver options.** The Virtuoso Unicode driver refuses to
  connect "without option `wideAsUTF16=Y`". It found that option in a User DSN
  (the INI named by `ODBCINI`) and in the connection string, but not in a System DSN,
  on both driver managers. The unixODBC result was measured with the system INI
  relocated through `ODBCSYSINI`, and the iODBC one with the real
  `/Library/ODBC/odbc.ini`; an unmodified system INI holding a Unicode-driver DSN was
  not tried on unixODBC. Put the option in the URL instead:
  `...?dsn=Name&WideAsUTF16=Yes`, with `WideAsUTF16` listed in `ODBC_DSN_ATTRIBUTES`.
  This is a driver behaviour, not the connector's or
  pyodbc's, and the driver also requires the option when it is missing from a User DSN.
- **File DSNs do not work on unixODBC 2.3.14.** `filedsn=` failed with `IM002` for an
  absolute path, a bare name and a path without the `.dsn` suffix; naming the driver
  as well got past the lookup but the file's own keys were not applied. It works on
  iODBC. Where unixODBC is the driver manager, use a DSN or a direct connection. I did
  not establish why unixODBC rejects it.
- **The driver and `WideAsUTF16` must match the driver manager.** With Virtuoso, the
  Unicode driver with `WideAsUTF16 = Yes` is the pairing for unixODBC. The non-Unicode
  driver returns UTF-16 bytes in narrow columns when used through unixODBC (names
  such as `D\x00B\x00`), which breaks catalog and schema discovery. This is a DSN
  choice, not something the connector can correct.
- **Statement timeouts** use `SQL_ATTR_QUERY_TIMEOUT` in whole seconds, rounded up,
  and depend on the driver honouring it. A driver that refuses the attribute (the
  OpenLink UDA PostgreSQL agent answers `IM001`) has the statement cancelled with
  `SQLCancel` when the time is up instead, which stops it only where the driver honours
  the cancel: that agent does while results are fetched, but lets a statement that is
  still executing (`pg_sleep(20)` with a 5 s limit) run to the end. A lost connection
  while the timeout is being set is reported as one, not taken for a refusal.
- **Decimals are read as text.** pyodbc 5.4 reads DECIMAL and NUMERIC into a
  `SQL_NUMERIC_STRUCT`, and 5.5 keeps that as its default (`decimal_mode = 'binary'`). The Virtuoso ODBC
  driver 08.03.3321 fills that struct with its own internal numeric format, so every
  value came back as `Decimal('-0')`, with no error, on both unixODBC and iODBC. The
  connector therefore sets `decimal_mode` to `text`, which every driver supports and
  which is how pyodbc read decimals before 5.4; values then come back exact, including
  ones with more digits than a float holds. Bound `Decimal` parameters were not
  affected. Set `decimal_mode=binary` for a driver known to fill the struct correctly,
  or `locale` for one that formats numbers with grouping separators. `decimal_mode`
  arrived in pyodbc 5.5, so the `odbc` extra requires 5.5; on pyodbc 5.4, which can only
  read the struct, the connector refuses to connect rather than return wrong numbers.
- **Read-only is advisory.** `readonly=true` sets `SQL_ATTR_ACCESS_MODE`, which
  drivers may ignore, so the connector does not claim engine-enforced read-only
  (`supports_read_only` is false).
- **No query history.** ODBC has no such call, so `get_queries()` is always empty.
- **View text needs `information_schema.views`.** Without one, views are ingested
  with no definition. Where the engine has several catalogs, the catalog-qualified
  `information_schema` is read first. The lookup is given 30 seconds; past that, views
  are ingested without text (through the UDA PostgreSQL agent it ran for minutes). On
  SQL Server the definitions are empty unless the login has `VIEW DEFINITION`.
- **Foreign keys can depend on the current catalog.** Virtuoso's `SQLForeignKeys`
  finds nothing for a table outside the session's current catalog, so the connector
  sets `SQL_ATTR_CURRENT_CATALOG` when `catalog` differs from the driver's default.
  A driver that refuses the attribute could answer for its default catalog instead,
  so such a `catalog` is refused when the connection is saved; use a DSN bound to
  that catalog. Keys are fetched per table, which is slow on very large catalogs.
- **A schema in the allowlist that does not exist is ignored**, and ingests nothing.
  The UI's single-schema field is checked when you test the connection.
- **Linked tables whose source is down.** Metadata is listed (Virtuoso attached
  tables), but queries against them fail; profiling treats that as no profile.
- **The SQL dialect is inferred from the engine's name** and overridable with
  `dialect=`. Engines sqlglot has no dialect for are mapped onto the nearest one:
  Virtuoso is `tsql` (`TOP n`, not `LIMIT`), and an unrecognised engine defaults to
  `postgres`. For such engines the text-cast type is read from the driver
  (`SQLGetTypeInfo`) instead of assuming `TEXT`.
- **One connection per connector.** Statements are serialised by a lock because
  pyodbc connections are not thread-safe, so profiling that runs tables in parallel
  does not run in parallel here.
- **Turn ODBC tracing off.** Driver-manager tracing (for example unixODBC's
  `Trace = yes`) can write connection strings, including the password, to a log.
- **iODBC needs its driver manager configured, unixODBC does not.** The connector
  works on both, but it deliberately does not configure a driver manager. With an
  iODBC-linked pyodbc and no `AppUnicodeType`, connecting fails with the
  `ODBCConfigurationError` described above.

## Vault

Vault is off by default. It turns on only when all four of these are set:

- `VAULT_ADDR`
- `VAULT_NAMESPACE`
- `VAULT_ROLE_ID`
- `VAULT_SECRET_ID`

`VAULT_AUTH_MOUNT` and `VAULT_KV_MOUNT` are optional overrides. A partial
configuration is ignored with a warning, and credentials fall back to plaintext
storage in Postgres.
