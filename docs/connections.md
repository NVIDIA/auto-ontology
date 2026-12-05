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

### Microsoft Fabric

The `fabric` connector reads a Fabric **Warehouse** or the read-only **SQL
analytics endpoint** of a **Lakehouse**, one warehouse or lakehouse per
connection. It only runs `SELECT` / `WITH` queries.

#### Install

The connector is optional and needs two things the default install does not
include:

- the `fabric` Python extra (`pyodbc`, `azure-identity`): `uv sync --extra fabric`;
- Microsoft's **ODBC Driver 18 for SQL Server**, a system package
  (`msodbcsql18`, from Microsoft's apt/yum repository, installed with
  `ACCEPT_EULA=Y`). The driver is proprietary; see Microsoft's
  [install guide](https://learn.microsoft.com/sql/connect/odbc/linux-mac/installing-the-microsoft-odbc-driver-for-sql-server).

The backend image installs both only when built with the `WITH_FABRIC=true`
build arg; by default it contains neither. With a plain `docker build`, pass
it directly: `docker build --build-arg WITH_FABRIC=true .`. With Docker
Compose, set `WITH_FABRIC=true` in `.env` before `docker compose up -d
--build` — `docker-compose.yml` forwards it as a build arg to every service
that builds the backend image.

#### Connection string

Use the host from the warehouse's or lakehouse's *SQL connection string*
setting:

```text
fabric://<client_id>:<client_secret>@<workspace>.datawarehouse.fabric.microsoft.com[:1433]/<warehouse_or_lakehouse>[?tenant_id=<tenant_id>&auth=token]
```

URL-encode the client secret. The connection always uses TLS
(`Encrypt=yes`) on port 1433 unless another port is given. Optional query
parameters: `driver` (ODBC driver name, default `ODBC Driver 18 for SQL
Server`) and `login_timeout` (seconds). In the UI, pick **Microsoft Fabric**
and fill in the same fields; a schema can be named or picked from a list.

#### Authentication

Fabric accepts Microsoft Entra ID identities only, never SQL logins. Both
modes use a service principal (client ID and secret):

- **Driver sign-in** (default, `auth=service_principal`): the ODBC driver signs
  in itself with `Authentication=ActiveDirectoryServicePrincipal`. `tenant_id`
  is not needed.
- **In-process token** (`auth=token`; the *Fetch Entra Token in Process* box in
  the UI): the connector obtains the access token through `azure-identity` and
  hands it to the driver. Requires `tenant_id`.

**Use `auth=token` for service principals.** It is the more robust of the two,
although driver sign-in stays the default. With driver sign-in, the ODBC
driver runs the Entra sign-in itself, inside the connect call. That depends
on how the driver was built and what it can reach from the container. In one
container image it hung past its login timeout. With the same credentials,
`auth=token` connected in under a second. The token path gets its token over
plain HTTPS through `azure-identity`, which also caches and renews it. The
driver then only receives a ready token
(`SQL_COPT_SS_ACCESS_TOKEN`), so a sign-in failure surfaces as a clear
`azure-identity` error rather than a stalled connection.

#### Permissions

The service principal needs:

- the **Viewer** role (or higher) on the Fabric workspace, or the warehouse or
  lakehouse shared with it directly; and
- **read access through the SQL endpoint** (`ReadData`, "Read all data using
  SQL"), which the Viewer role includes, plus `SELECT` on any objects
  restricted by T-SQL permissions; and
- **`VIEW DEFINITION`**, to ingest view definitions. The Viewer role grants
  only `CONNECT` and `ReadData`, and T-SQL returns a NULL
  `sys.sql_modules.definition` without `VIEW DEFINITION`, so under Viewer
  alone views are ingested without their SQL text. Grant it in the warehouse
  or SQL analytics endpoint with `GRANT VIEW DEFINITION TO [<app name>]`, or
  on a schema with `GRANT VIEW DEFINITION ON SCHEMA::<schema> TO [<app name>]`.

A Fabric administrator must also allow service principals to use Fabric APIs
in the tenant settings. Write access is never needed.

Query history comes from Query Insights, which needs **Contributor** or
higher. Under Viewer, ingestion logs one warning and continues without query
history. A login, authentication, or connection failure still fails the
ingest.

A schema allowlist entry that exactly matches a schema name selects only that
schema. Fabric's default collation is case-sensitive, so `Sales` and `sales`
can be different schemas. An entry with no exact match falls back to a
case-insensitive match. Schema names are always returned in their original
case.

#### Rolling back to a release without Fabric

The same applies to Fabric. A release without the Fabric connector cannot
load a `fabric` connection, and one connection it cannot load leaves it with
none at all. Before downgrading:

1. Delete every Fabric connection saved in the UI or through the API with
   `DELETE /api/connections/{database_name}`. This also removes the catalog
   ingested from it.
2. Remove any `fabric://` entries from `CONNECTION_STRINGS`.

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
