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
| DuckDB        | `duckdb://`                 | yes           |
| SQLite        | `sqlite://`                 | yes           |

The registry lives in
[`auto_ontology/connectors/registry.py`](../auto_ontology/connectors/registry.py).

### DuckDB and SQLite

In **Settings → Connections**, create a DuckDB or SQLite connection, select
**Upload database file** and choose a local file (up to 1 GiB). Use a standalone
snapshot. Close the writing application or export a backup first so that any
changes in the write-ahead log are included. After the upload completes, click
**Test Connection**, then **Create**. The database opens read-only. Each
connection needs a unique database name, derived from the filename.

Compose persists uploads in the `connection_uploads` volume. For Helm, set
`connectionUploads.existingClaim` to a shared ReadWriteMany PVC writable by
UID/GID 1000. Configure any ingress request-size and timeout limits for the
files you intend to upload. For standalone deployments, mount the same volume
at `$FILE_CONNECTIONS_DIR/.uploads` on the API (writable) and ingestion service
(read-only). When cancelling a new connection or removing a saved one, choose
whether to keep its uploaded files or delete them from the server. Keeping is
the default. The next **New Connection** dialog lists unused snapshots and
lets you select one, test it and save it again. Search by part of a filename
or filter by database type. Use **Sort by** to order the matches by filename,
file size or modification time in either direction. The default is newest first.
Changing the order preserves the search, type filter and checked files. The
summary shows a count and total size for both the matches and the checked
files. If nothing matches, **Clear filters** restores the list and keeps the
current sort order.
Reopening **New Connection** restores the last search, type filter and sort order
for your account in this browser. Each new dialog starts with all files unchecked.
**Reset** clears the search and checked files, selects all database types and saves
the newest-first sort order for the next time you open the dialog.
Choose **Reuse** beside a file to open its connector configuration. The current
filename and version identify the snapshot to test and save. Switching files
requires a new test. If you cancel, the cleanup choice covers files uploaded
in this dialog and the retained file currently chosen for the connection.

To clean up unused snapshots, check their boxes
individually or use **Select all** to select the matching files. Changing a
filter clears the checkboxes of files it hides. **Deselect all** clears
the selection. Choose **Delete selected files** to review the filenames, count
and total size before confirming. The result distinguishes files removed by
this request, files already gone, and files kept because a connection uses them.
Shared-directory sources are managed by
the operator. Identical files uploaded with the same name reuse a copy. Upload a new snapshot to refresh the data.

For files already on the server, select **Shared directory path** and enter
the relative path, for example `sales/orders.duckdb` or `customers.sqlite`.
Mount the source directory on both services at `/data/connections`, or set
`FILE_CONNECTIONS_DIR` in both services to use a different directory.
When bind-mounting this parent read-only, create an empty `.uploads` directory
inside it as the mount point for the separate upload volume.

The API accepts `type` and `file_path` in the connection object. A managed
DuckDB connection reads native database contents with external access disabled.
Deployments using `CONNECTION_STRINGS` can continue using their existing URLs.

### BigQuery

A BigQuery connection binds one project, and its datasets are the schemas.
In **Settings → Connections**, select **BigQuery**, enter the project ID and
service-account JSON key, and optionally set the dataset location. Test the
connection to list datasets, then select which to ingest or leave the selection
empty to ingest all of them. A connection saved through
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

## Vault

Vault is off by default. It turns on only when all four of these are set:

- `VAULT_ADDR`
- `VAULT_NAMESPACE`
- `VAULT_ROLE_ID`
- `VAULT_SECRET_ID`

`VAULT_AUTH_MOUNT` and `VAULT_KV_MOUNT` are optional overrides. A partial
configuration is ignored with a warning, and credentials fall back to plaintext
storage in Postgres.
