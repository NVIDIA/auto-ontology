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
| Amazon Athena | `athena://`                 | no            |
| Apache Kyuubi | `kyuubi://`                 | yes           |
| HeavyDB       | `heavydb://`                | yes           |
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
region. There is no UI form for it yet.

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
already connected is rejected.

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

**Large catalogs.** Metadata is read from `information_schema`, which AWS
recommends filtering when the Glue Data Catalog holds many databases. Set
`schema=` on the URL, or `schemas` on a saved connection, rather than ingesting
the whole catalog.

## Vault

Vault is off by default. It turns on only when all four of these are set:

- `VAULT_ADDR`
- `VAULT_NAMESPACE`
- `VAULT_ROLE_ID`
- `VAULT_SECRET_ID`

`VAULT_AUTH_MOUNT` and `VAULT_KV_MOUNT` are optional overrides. A partial
configuration is ignored with a warning, and credentials fall back to plaintext
storage in Postgres.
