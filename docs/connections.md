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

The connector is optional. Install the `fabric` Python extra with
`uv sync --extra fabric`. For container builds, `WITH_FABRIC=true` installs
only the Python dependencies (`pyodbc`, `azure-identity`):
`docker build --build-arg WITH_FABRIC=true .`. With Compose, set
`WITH_FABRIC=true` in `.env` before `docker compose up -d --build`.

Microsoft's **ODBC Driver 18 for SQL Server** (`msodbcsql18`) must be installed
separately on top of the existing installation, including in both the backend
and ingestion container images. It is not bundled or installed by this
repository. Follow Microsoft's
[driver installation guide](https://learn.microsoft.com/sql/connect/odbc/linux-mac/installing-the-microsoft-odbc-driver-for-sql-server).

Provision these dependencies in **every API and ingestion runtime** before
adding Fabric connections. Saving a connection only validates its settings;
it does not check driver installation or ingestion readiness. The UI's
Connection Test runs in the API runtime only. Test connectivity there, then
run an ingestion and verify its successful completion and expected catalog
tables before using the connection for retrieval. An API test or successful
save alone is not evidence that the ingestion runtime can use Fabric.

#### Connection string

Use the host from the warehouse's or lakehouse's *SQL connection string*
setting:

```text
fabric://<client_id>:<client_secret>@<workspace>.datawarehouse.fabric.microsoft.com[:1433]/<warehouse_or_lakehouse>?tenant_id=<tenant_id>
```

URL-encode the client secret. The connection always uses TLS
(`Encrypt=yes`) on port 1433 unless another port is given. Optional query
parameters: `driver` (ODBC driver name, default `ODBC Driver 18 for SQL
Server`) and `login_timeout` (seconds). In the UI, pick **Microsoft Fabric**
and fill in the same fields; a schema can be named or picked from a list.

A saved Fabric connection's host and port cannot be changed, including in
Connection Test while editing. Equivalent pasted endpoint forms are accepted.
To move to another workspace endpoint, follow the removal and cleanup steps
below before registering the new destination with its own credentials. Do not
restore the old workspace's model onto a different source merely because its
warehouse has the same name.

#### Authentication

Fabric accepts Microsoft Entra ID identities only, never SQL logins. Both
modes use a service principal (client ID and secret):

- **In-process token** (default, `auth=token`; the *Fetch Entra Token in
  Process* box is checked by default in the UI): the connector obtains the
  access token through `azure-identity` and hands it to the driver. Requires
  `tenant_id`.
- **Driver sign-in** (explicit `auth=service_principal`, or uncheck the box in
  the UI): the ODBC driver signs in itself with
  `Authentication=ActiveDirectoryServicePrincipal`. `tenant_id` is not needed.

Token authentication avoids driver-managed Entra login, which has timed out
in reported container deployments even when the same service principal works
with `auth=token`. Token acquisition and errors are handled by `azure-identity`.

For connections created with an earlier version of this branch, supply
`tenant_id` or explicitly select driver sign-in. For a structured API
connection, `token_auth` now defaults to `true`; set it to `false` to retain
driver sign-in.

#### Permissions

The service principal needs:

- the **Viewer** role (or higher) on the Fabric workspace, or the warehouse or
  lakehouse shared with it directly; and
- **read access through the SQL endpoint** (`ReadData`, "Read all data using
  SQL"), which the Viewer role includes, plus `SELECT` on any objects
  restricted by T-SQL permissions.

A Fabric administrator must also allow service principals to use Fabric APIs
in the tenant settings. Write access is never needed.

To read view SQL through `get_views()`, grant `VIEW DEFINITION` on the relevant
views (or an enclosing scope). Read access alone does not guarantee visibility
of `sys.sql_modules.definition`; see Microsoft's
[definition permissions](https://learn.microsoft.com/sql/t-sql/functions/object-definition-transact-sql?view=fabric).
This lets the connector read the definition, but the current catalog ingestion
does not consume the `views` frame and therefore does not retain that SQL.

#### Query history (opt-in)

Query-history ingestion is **disabled by default**, even if the service
principal can read Query Insights. Enable it only after reviewing the data
scope: check **Ingest Query History** in the UI, set
`"include_query_history": true` in the structured API connection, or append
`&include_query_history=true` to the connection URL.

When enabled, recent successful statements are read from
`queryinsights.exec_requests_history`. They can include **other users' SQL
and sensitive literal values** and are stored in the catalog and used in
embeddings. Schema and table ingestion filters do not restrict this history.
Turning the option off applies to newly created connector instances. It does
**not cancel an ingestion pass already holding the old settings**: that pass
may still start collecting history after Off is saved. Saving Off and its
automatic re-ingest are not acknowledgments that older work has stopped.

To establish a cutoff with no further collection under the old settings:

1. Stop all ingestion service replicas and any standalone ingestion jobs;
   prevent supervisors or scheduled jobs from restarting them. Wait until all
   those processes have exited, including background and in-flight work.
2. Save **Ingest Query History = Off** (or remove the option from environment
   connection URLs) while ingestion remains stopped. Verify the saved setting.
   The API's best-effort ingestion trigger can log an unavailable-service error
   during this step; that is not evidence that the setting failed to save.
3. Start the ingestion workers again with the updated configuration. Fresh
   connectors now have history disabled. Apply the change to every deployment
   using this connection.

This procedure does not purge SQL or embeddings already ingested.

Query Insights needs **Contributor** or higher. With the option enabled under
Viewer, ingestion logs one warning and continues without history. A login,
authentication, or connection failure still fails the ingest.

A schema allowlist entry that exactly matches a schema name selects only that
schema. Fabric's default collation is case-sensitive, so `Sales` and `sales`
can be different schemas. An entry with no exact match falls back to a
case-insensitive match. Schema names are always returned in their original
case.

#### Rolling back to a release without Fabric

The same applies to Fabric. A release without the Fabric connector cannot
load a `fabric` connection, and one connection it cannot load leaves it with
none at all. Before downgrading:

1. Inventory the resolved catalog `database_name` of every removed **and
   retained** connection, including saved settings and environment URLs. The
   reset is scoped by this name, not by connector type or endpoint. For example,
   Fabric and PostgreSQL connections both named `sales_wh` share the reset's
   target; resetting it can delete data used by the retained connection. **Stop
   if any removed name is shared with a retained connection. Do not detach or
   reset that shared name.** First establish and verify a migration/preservation
   plan that separates the data identities and protects the retained data;
   simply renaming a connection setting does not migrate its existing catalog
   or semantic data. Continue only with names verified as exclusive to the
   removed connections.
2. Stop every ingestion service replica and standalone ingestion or
   semantic-compilation job, prevent
   automatic restarts and new work, and wait for all old processes to exit.
   An old pass can write prepared embeddings after a reset finishes; cleanup
   must not overlap those writers. **Before any deletion, back up or export the
   affected user-authored semantic data and verify the recovery plan.** A scoped
   reset deletes SQL attributes and custom analyses whose referenced tables
   belong only to the removed database, along with other scoped semantic data.
   Recreating the connection and re-ingesting does **not** restore these authored
   objects. [Settings → Import / Export](architecture.md) supports native
   Auto Ontology model export; verify it includes the SQL attributes and
   analyses you need. Rehearse the recovery sequence below on an isolated copy
   before proceeding, including any objects shared with retained databases.
   Use a tested store backup/restore procedure for data outside that export's
   scope. Keep the backup/export outside the stores being reset. **Do not
   proceed with deletion if required data cannot be recovered in the rehearsal.**
3. Keep the current Fabric-capable API running and delete every saved Fabric
   connection using the UI or `DELETE /api/connections/{database_name}`. Remove
   all `fabric://` entries from every deployment's `CONNECTION_STRINGS` as well.
   Saved Fabric deletion runs catalog and vector cleanup synchronously in the
   API runtime; ensure it uses the same catalog/vector-store configuration as
   ingestion. The registration remains visible and locked until cleanup
   completes, so a same-name connection cannot take its place during deletion.
   No background reset is queued. If deletion fails, keep writers stopped and
   retry: catalog changes roll back, but some vector deletions may already have
   completed. A client timeout is not completion; verify the outcome before
   retrying or reusing the name.
4. For environment-only registrations or data left by an older release's
   asynchronous deletion, keep all schedulers and old writers stopped and
   perform the scoped reset only for exclusive removed names, in a one-off
   maintenance process using the current release and the same catalog/vector-store
   configuration. The existing
   synchronous reset implementation is
   [`auto_ontology.dal.reset.delete_all_data`](../auto_ontology/dal/reset.py);
   pass the exact, non-empty `database_name` explicitly (omitting it targets
   every database). Wait for it to return successfully and verify the removed
   database's catalog, scoped semantic data, and vector rows are absent. If it
   fails, retry the scoped reset while writers remain stopped; repeating the
   Connections API DELETE after detachment does not requeue cleanup.
5. Only then start the older release. Do not recreate a removed name or resume
   any old worker during cleanup. A successful reset cannot prevent a still
   running retired writer from publishing later.

Choose the recovery path during the rehearsal **before deletion**. Native
import validates saved SQL using active connector dialects. Without a Fabric
registration it falls back to generic/PostgreSQL parsing, which rejects Fabric
SQL such as `SELECT TOP 5 amount FROM dbo.orders`. **If the export needs the
Fabric dialect, use a tested, version-compatible store-backup recovery path
instead of the native-import sequence below.** Preserve the catalog identities,
semantic data and required stores together; do not re-ingest first or register
a placeholder connection to bypass import validation. If no tested store
recovery is available, stop the downgrade before deleting anything.

For exports whose complete native import succeeds in the isolated rehearsal
without a Fabric registration, after upgrading again import **before recreating
the connection or re-ingesting**:

1. Keep ingestion and semantic-compilation writers stopped and Fabric
   registrations absent. Confirm the removed database name is still absent
   from the catalog. If it has already been recreated, stop: importing old IDs
   into a same-name database with new IDs fails with `natural_name_conflict`.
   Do not delete newer data or use replace mode to try to bypass that conflict.
2. In the Fabric-capable API, import the verified native Auto Ontology export
   through Settings → Import / Export with **Replace Existing Data off**
   (`replace=false`, merge mode) and **Regenerate Embeddings on**. Import creates missing
   catalog rows and binds the exported IDs via `imported_id`, restoring their
   semantic references together. It does not automatically bind unrelated
   same-name rows. If any identity conflicts occur (including shared objects
   changed during the downgrade), stop and reconcile them using the recovery
   plan rehearsed before deletion; do not resume ingestion.
3. Verify the imported catalog, required SQL attributes, custom analyses and
   their references, and successful embedding publication. Restore any data
   outside the export using the separately tested recovery procedure. Only
   then attach the original connection settings to the imported database name;
   connection creation updates that existing catalog row without changing its
   identity. Keep workers stopped until registration is complete.
4. Resume ingestion and verify that source metadata and authored semantics
   remain correct. Ingestion alone does not restore authored objects. A store
   backup is a separate recovery path: restore it with its tested,
   version-compatible procedure, not by overlaying it onto a re-ingested catalog.

## Vault

Vault is off by default. It turns on only when all four of these are set:

- `VAULT_ADDR`
- `VAULT_NAMESPACE`
- `VAULT_ROLE_ID`
- `VAULT_SECRET_ID`

`VAULT_AUTH_MOUNT` and `VAULT_KV_MOUNT` are optional overrides. A partial
configuration is ignored with a warning, and credentials fall back to plaintext
storage in Postgres.
