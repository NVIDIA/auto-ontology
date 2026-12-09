<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Connections and credential storage

Auto-Ontology reads source databases from two places: connections added in the
UI, and the `CONNECTION_STRINGS` environment variable. Use one per deployment,
because the query registry and tabular ingestion load saved Settings connections
first, while the semantic scheduler discovers database names from
`CONNECTION_STRINGS` first.

## Connections added in the UI

Add connections under **Settings → Connections**, or through the API
(`POST /api/connections/test`, then `POST /api/connections`; permission
`connection:manage`). When `CONNECTION_STRINGS` is configured, this page shows
read-only deployment entries and hides **New Connection**. To manage sources
in Settings, remove that variable from the deployment and restart its services.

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
| Apache Kyuubi | `kyuubi://`                 | yes           |
| HeavyDB       | `heavydb://`                | yes           |
| Microsoft Fabric | `fabric://`              | yes           |
| DuckDB        | `duckdb://`                 | yes           |
| SQLite        | `sqlite://`                 | yes           |

The registry lives in
[`auto_ontology/connectors/registry.py`](../auto_ontology/connectors/registry.py).

### DuckDB and SQLite

SQLite filenames may contain `#` or `?`. DuckDB accepts `#`. If the DuckDB
driver refuses a snapshot whose filename contains `?`, remove the question
mark from the filename before uploading it again.

In **Settings → Connections**, create a DuckDB or SQLite connection, select
**Upload database file** and choose a local file (up to 1 GiB). Use a standalone
snapshot. Close the writing application or export a backup first so that any
changes in the write-ahead log are included. After the upload completes, click
**Test Connection**, then **Create**. The database opens read-only. Each new connector verifies uploaded bytes
against the SHA-256 recorded at publication. Each
connection needs a unique database name, derived from the filename.

File connections store only their relative source path, source type, database identity and
table filters in the catalog, including on deployments that use Vault. A save
and its ingestion revision commit together. The connections API reports
`file_ingest_pending` until a worker finishes that revision. Re-saving a pending
configuration requests ingestion again; the regular scheduler also retries.
Repeated notifications, restarts and scheduled passes leave an already indexed
file revision available. For operator-managed files in the shared directory,
saving the connection or running the scheduled ingestion detects changed file
contents at the same path and indexes a new revision. Query workers check the
opened source against that revision before serving it. Use a standalone SQLite
file in the shared directory as well. Close the writer or export a backup while
changes are still in its write-ahead log.
A file saved in Settings becomes queryable once its revision is fully indexed. A file
revision stays pending if an embedding batch fails or writes fewer rows than
expected. Before publication, standing PII rules apply to the new catalog and
tagged samples are withheld, including from tabular embeddings. The worker applies
column rules for this database and their tag prerequisites until no new labels
are added. Attribute tagging, value-profile clearing and vector cleanup for
publication are scoped to columns of this database. Enabling automatic PII
detection also requires classification to finish. Scheduled passes classify
unprocessed columns on published files. If the tabular
index holds samples for an unprocessed or PII-tagged column, the worker marks
the file pending, clears its old index, and republishes after rebuilding it.
Files with no affected index entries remain available during metadata catch-up.
Saving while a worker is updating that database returns a retryable
conflict and preserves the current settings.

Settings deletes the version shown when the removal dialog opened. The
version identifies the catalog record, the file revision and the effective
source settings, including Vault-backed network endpoints. Changing the Oracle
server certificate DN or uploaded CA requires a fresh confirmation. Rotating a password
alone preserves the version. If the source changes or another connection reuses
its name, Settings refreshes the list and leaves both the current connection and
the uploaded file in place.
Direct API clients can use the signed list’s `removal_version` with
`DELETE /api/connections/{database_name}/versions/{version}`. A stale
confirmation returns HTTP 412.

Before detaching a connection, Settings verifies the signed permission it needs
to read the result later. Configure the same authentication secret on the
frontend and the API if this check fails. Direct API clients can request the
same check with `require_status_access=true`.

A Vault-backed removal first records the pending credential deletion in the
catalog. When Vault permits deletion but denies reads, Settings can detach a
connection identified by its catalog settings and still erase its named
credential. This fallback requires a signed management request because Vault
cannot confirm the effective connector type. When the only copy of the settings is in Vault, restore read
access before trying again. When a removal schedules Vault erasure, Settings
shows a notice and the response reports `credential_cleanup_pending: true`. The status stays pending
until the final cleanup releases the name, including when Vault confirmed the
first erase and a later attempt failed. Keep Vault deletion access enabled
until cleanup finishes.

After a successful removal, Settings closes the dialog. While the name remains
unused, sign in with permission to manage connections and open
`/api/connections/{database_name}/removal-status` on the Settings host,
substituting the URL-encoded connection name. This read-only GET returns
`data.credential_cleanup_pending`. Check again while it is `true`. A value
of `false` means the catalog has no outstanding Vault deletion for that name.
HTTP 409 means the name is active. Review the current connection before taking
any action.

If the deletion response is lost, select **Check removal status** in the open
dialog. The check reports whether the name is active. If the name is in use,
review the current connection before removing it. If it is free, the check
keeps the file. To delete it, select the displayed version again and confirm
**Delete retained file**.
Rotating credentials or changing the SSO setting
on an existing network connection remains available during ingestion.
Reusing a removed name finishes cleanup of its previous catalog, semantic
data and vectors before saving the replacement. On the updated release, a delayed
removal skips the new connection. Other replicas pick up the
replacement even if they could never open the previous file.
A transcript upload already admitted for that database can finish. New or replacement transcript uploads receive HTTP 409 while removal is pending. Retry them after cleanup completes.
Settings records the pending removal in the catalog. If cleanup is interrupted,
the ingestion scheduler retries on startup and on its next pass, including
when there are no connections left. The ingestion reset endpoint preserves active
managed file connections, including active file URLs in `CONNECTION_STRINGS`.
A busy cleanup request returns HTTP 409 and
releases its worker slot.

A semantic reset is a separate administrator operation. The web API requires
`semanticCompilation:manage` to reset one database or the entire semantic
layer, including managed file sources. It preserves the database files and their
saved connections. The internal services trust their network. When mounting
snapshots, keep the backend and ingestion ports private. For a single-host
Compose deployment, use host port mappings `127.0.0.1:3001:3001` and
`127.0.0.1:3002:3002` for these services. Containers reach both by service name.

The frontend, API and ingestion service must share a randomly generated `AUTH_SECRET`
of at least 32 bytes. Settings signs its authorized requests for managed files,
including connection listing. The public chat API also signs each authorized
ask. A query whose selected connectors include a managed snapshot requires
that chat grant, for both targeted and untargeted questions. For a persistent
chat, the gateway signs the user and conversation ID after checking write
permission. The backend verifies the grant before reading history, which can
include prior snapshot answers even when the new target is a network source.
To reconnect, the gateway checks conversation ownership and signs a fresh
watch grant. A private caller can still make a stateless request for an
explicitly selected network source under its existing rules.
Use authenticated TLS for the frontend-to-API connection when it crosses
hosts or an untrusted network. Set `PYTHON_API_URL` to an HTTPS endpoint
with a certificate the frontend trusts, or enforce mutual TLS between the
workloads using your service mesh. The default Compose and Helm service URLs
use HTTP and require a trusted private network.
The API signs each immediate ingestion notification
for the saved file revision. For managed file URLs in `CONNECTION_STRINGS`,
an on-demand notification is bound to the configured URL and database name.
The scheduler can ingest configured files directly. Helm generates a shared
`AUTH_SECRET` on first install. For Compose or standalone deployments, set it in
the shared environment before starting the services (for example, generate it
with `openssl rand -hex 32`).

Rotating `AUTH_SECRET` invalidates existing login sessions. With Helm’s bundled
Secret enabled, set `authSecret` to the new value on upgrade. An empty value
preserves the existing key. With `bundledSecret.enabled=false`, update
`AUTH_SECRET` in the external secret provider first and wait for it to update
the Kubernetes Secret referenced by the three workloads. Once the Secret has
the new value, restart the frontend, backend API and ingestion deployments
together so they read it at startup.
For Compose, update the shared environment and recreate all three services
with `docker compose up -d --no-deps --force-recreate auto-ontology-frontend auto-ontology ingestion-service`.
For standalone deployments, update each service’s environment and restart all
three together. Managed-file requests can fail while replicas use different
keys. Resume them once all replicas are running with the new key.

The backend reserves space before receiving each upload. Retained and attached
snapshots plus active upload reservations share a 10 GiB budget. To change it,
set `DATABASE_UPLOADS_MAX_BYTES` on each API replica sharing the volume. The
next upload reclaims interrupted staging directories once their writer has exited.
The backing volume can impose a lower limit.

Compose persists uploads in the `connection_uploads` volume. For Helm, set
`connectionUploads.existingClaim` to a shared ReadWriteMany PVC writable by
UID/GID 1000. Use a filesystem that supports hard links and coordinates
`flock(2)` on both files and directories across all API pods. ReadWriteMany
describes the access mode; check the storage driver and mount options for
cross-node lock support before sharing uploads between replicas.
Configure any ingress request-size and timeout limits for the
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
the operator. Identical files uploaded with the same name reuse one server copy.
Cleanup protects copies referenced by saved connections. An open draft does not
reserve a copy. Deleting a version, including retrying cleanup after another
draft uploads the same version again, can require that draft to re-upload it.
Choose **Keep files and exit** when another draft needs the snapshot.

For files already on the server, select **Shared directory path** and enter
the relative path, for example `sales/orders.duckdb` or `customers.sqlite`.
Mount the source directory on both services at `/data/connections`. For an
alternate absolute path in Compose, set `FILE_CONNECTIONS_DIR` in the project
environment used to render Compose. In Helm, set `connectionUploads.directory`.
Both deployments mount the upload volume at `.uploads` under the same root used
by the API and ingestion. For standalone deployments, set `FILE_CONNECTIONS_DIR`
on both services and mount the same storage there.
When bind-mounting this parent read-only, create an empty `.uploads` directory
inside it as the mount point for the separate upload volume.

The API accepts `type` and `file_path` in the connection object. A managed
DuckDB connection reads native database contents with external access disabled.
Deployments using `CONNECTION_STRINGS` can continue using their existing URLs.
A `duckdb+file:///` or `sqlite+file:///` URL configured directly in the
environment opens a read-only file under the shared directory. As with other
environment-provisioned sources, retrieval can open that file as soon as it is
configured, including before its first ingest and PII processing complete.
A saved Settings revision takes precedence over an environment source of the same
name. If the registry cannot verify revisions, managed file queries wait until
the catalog is available again.
To require completed indexing and PII processing before first query access,
save the file in Settings using **Shared directory path** or **Upload database file**.

#### Rolling upgrades with existing connections

1. Before the first API or ingestion replica changes version, pause connection
   changes for **all** database types, including creates, edits, credential
   rotations, removals and name reuse, through both Settings and API clients.
   Stop old writers from updating the connection secrets in Vault. Wait for
   in-flight settings requests, ingestion jobs and queued cleanups to finish.
   A legacy cleanup can erase a replacement's catalog and semantic data, or
   remove a pending removal record before credentials and vectors are cleared.
2. Apply the release migration and roll out the API, its query workers and
   ingestion. Keep the pause until all old replicas and their in-flight work
   have drained. Old readers can still use a Vault credential while its erasure
   is pending. If a new API reaches an old ingestion replica, the dedicated
   cleanup endpoint returns 404 and the catalog keeps the retry record.
   The database rejects a legacy upsert that would overwrite a pending removal,
   including a Vault-backed upsert with empty catalog settings. A legacy API
   can write to Vault before its catalog operation is refused. Cleanup repeats
   the named Vault deletion before retiring the catalog record. Keep Vault
   deletion available and all old writers quiesced through the whole rollout because
   a writer that runs after final cleanup can recreate the credential.
3. Confirm the upgraded services are ready and pending removals have finished
   before reusing names. If a legacy removal or reset ran during the overlap,
   keep the affected name unused. Check its credential directly in Vault, its
   catalog and semantic records, and its data and semantic vectors. A legacy
   worker can commit the catalog deletion and then fail during vector cleanup.
   A busy worker can also decline a legacy cleanup without recording a retry.
   In either case, the removal-status response alone cannot establish which
   stores were cleared. Finish any outstanding cleanup and verify each affected
   store before releasing the name. If the name has already been reused, review
   the replacement before taking any cleanup action.
   If an older catalog already contains replacement settings
   on a pending row, cleanup and new saves stop for that name. Back up the
   catalog and Vault, drain old writers, and reconcile the conflicting record
   and its derived data before restoring the intended connection. A Vault-only
   overwrite that predates the database guard can leave empty catalog settings
   and requires checking the Vault record as well. Deploy the updated frontend before starting managed-file
   chat so it can sign each request. Resume removals and start the managed-file
   workflow once these checks are complete.

#### Before downgrading a deployment with managed file connections

1. Back up the catalog, saved settings (including Vault if configured), and the shared file volume.
2. On the current version, remove each UI-managed DuckDB or SQLite connection in Settings. If Settings is read-only, record the original `CONNECTION_STRINGS` in your deployment configuration, temporarily unset it, and restart the services. A connection manager can also use the authenticated versioned DELETE described above. Keep the uploaded files when prompted and wait for catalog cleanup to finish.
3. Choose one source for the connections you are keeping. If any saved network connections remain, leave `CONNECTION_STRINGS` unset and configure any additional network sources in Settings. If no saved connections remain, restore the original `CONNECTION_STRINGS` after removing the managed `duckdb+file:///` and `sqlite+file:///` URLs. Apply the chosen configuration to both the API and ingestion, including any externally managed Secret, and restart both services.
4. Through the application's query interface, select each connection you intend to keep and read a known table. Verify the expected source and result for each one. An environment URL can appear in Settings even when saved connections take precedence for queries.
5. Run the Alembic downgrade with the newer release before starting older images. Repeat the read checks after the older services are ready.

Keep Vault configured with permission to delete the connection credential until
all pending removals finish. If a removal is waiting for Vault, restore access
and retry cleanup before decommissioning Vault or downgrading.
A downgrade stops with an error if connection cleanup is pending or active
managed file settings would lose their revision tracking. The API and ingestion startup schema checks also require
their application's revision. When returning to the upstream conversation description source revision `a9e4c7d2b815`,
run `alembic downgrade d50e546cf84f@93ba8e1ed7a0` after completing these
checks. This removes only the file-connection migration branch. Confirm that
`alembic current` reports `a9e4c7d2b815` before switching images. The downgrade preserves column attribute review bindings, conversation upload records, conversation description sources, SQL reviews, semantic foreign-key evidence, and zone owners and members. Retained files alone do not block a downgrade. After upgrading again, reuse the retained snapshots, restore their settings, and ingest them again.

### BigQuery

A BigQuery connection binds one project, and its datasets are the schemas.
In **Settings → Connections**, select **BigQuery**, enter the connection name,
billing project and fully qualified datasets, and select service-account JSON
or Application Default Credentials. ADC uses the backend workload identity.
The location is optional. Test the connection before saving it. The identity
needs permission to read the selected datasets and run jobs in the billing project.
An environment URL can use a key file or Application Default Credentials:

```text
bigquery://my-project?location=US&credentials=<URL-safe base64 JSON key>
bigquery://my-project?schema=analytics&credentials_file=/secrets/sa.json
```

To query datasets that live in another project (public datasets such as
`bigquery-public-data`, say), give the connection a name in the path and list
its datasets. Jobs are billed to the host project, and `dataset.table` in
generated SQL resolves to the dataset's own project. In Settings, enter each fully qualified dataset on a separate line.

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

Keep the original Vault address, namespace and KV mount available until credential
cleanup finishes. An unavailable mount leaves cleanup pending for retry. A
different valid mount can acknowledge deletion of an absent key, so retry on
the mount where the credential was saved.
