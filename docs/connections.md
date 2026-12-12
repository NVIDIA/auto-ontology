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
| Apache Kyuubi | `kyuubi://`                 | yes           |
| HeavyDB       | `heavydb://`                | yes           |
| Microsoft Fabric | `fabric://`              | yes           |
| DuckDB        | `duckdb://`                 | no            |
| ODBC (any driver) | `odbc://`               | optional      |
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
| `dsn`, `filedsn` or `driver` | Exactly one is required. See "Connection forms". |
| `catalog` | The catalog (qualifier) this connection covers; the driver's default if omitted. |
| `dialect` | A sqlglot dialect name, overriding the one inferred from the engine. |
| `metadata_database` | The connection's name for routing. The UI sets it from "Connection Name". |
| `login_timeout` | Seconds; default 30. |
| `readonly`, `autocommit` | `readonly=true` asks the driver for read-only access (advisory, see below); `autocommit` defaults to true. |
| anything else | Passed to the driver verbatim as an ODBC attribute (`Server`, `Port`, `Database`, ...). |

The password goes in the URL's userinfo, never in the query string: only the
userinfo is redacted from logs, so `PWD=` and `Password=` parameters are refused.

Install the optional dependency with `uv sync --extra odbc`. A driver manager
(unixODBC or iODBC) and the DBMS's ODBC driver are system packages, installed
separately in every API and ingestion runtime.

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

# unixODBC (the default pyodbc build)
uv run pytest auto_ontology/connectors/tests/test_odbc.py -k live

# iODBC (a pyodbc built against it, see above)
PYTHONPATH=/path/to/iodbc-pyodbc ODBC_APP_UNICODE_TYPE=utf16 \
  uv run pytest auto_ontology/connectors/tests/test_odbc.py -k live
```

They cover the catalog calls, that every column belongs to an ingested table, that
keys reference ingested tables, non-ASCII text, that the connection stays usable after
repeated failed statements, and the statement timeout. Without the URL they are
skipped, and CI does not install the extra.

#### Caveats

- **Tested against one DBMS.** The connector was verified against OpenLink Virtuoso
  8.3 through its ODBC driver on macOS (arm64), with unixODBC 2.3.14 and iODBC
  3.52.16, pyodbc 5.5.0. On both driver managers the same checks gave identical
  results across 38 catalogs: tables, columns, primary and foreign keys, view
  text, schemas, queries, timeouts. Other drivers are untested.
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
  `...?dsn=Name&WideAsUTF16=Yes`. This is a driver behaviour, not the connector's or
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
  and depend on the driver honouring it.
- **Read-only is advisory.** `readonly=true` sets `SQL_ATTR_ACCESS_MODE`, which
  drivers may ignore, so the connector does not claim engine-enforced read-only
  (`supports_read_only` is false).
- **No query history.** ODBC has no such call, so `get_queries()` is always empty.
- **View text needs `information_schema.views`.** Without one, views are ingested
  with no definition. Where the engine has several catalogs, the catalog-qualified
  `information_schema` is read first.
- **Foreign keys can depend on the current catalog.** Virtuoso's `SQLForeignKeys`
  finds nothing for a table outside the session's current catalog, so the connector
  sets `SQL_ATTR_CURRENT_CATALOG` when `catalog` differs from the driver's default.
  A driver that refuses the attribute may report no foreign keys outside its
  default catalog. Keys are fetched per table, which is slow on very large
  catalogs.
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

#### Interactive demo (iODBC)

The `demo/` folder beside this repository holds a local web app that drives the
connector end to end. It is a stdlib HTTP server bound to `127.0.0.1:8765`, with one
static page. Start it with `PORT=8765 ./demo/run_iodbc.sh`, which uses a pyodbc built
against iODBC and sets `ODBC_APP_UNICODE_TYPE=utf16` for the driver manager.

- **Connect** by User or System DSN, File DSN or a direct driver connection, with a
  qualifier (catalog) and schema picker. Defaults can be overridden in the page.
- **Browse, SQL, Ingest preview.** SQL is read-only (checked with sqlglot and a
  statement guard). The ingest preview runs `extract_tabular_db_data` through the
  connector.
- **Draft ontology** has two views. *1 · Ossie Ontology* is what Auto-Ontology stores
  (relational rows in its PostgreSQL database, exchanged as Ossie YAML). *2 · OWL
  Ontology* is **not** stored by Auto-Ontology: the demo generates it on demand, as an
  enhancement, by translating the Ossie ontology. If that fails it falls back to a
  sketch derived from the ODBC catalog and says so.
- The Ossie documents come from the real converter, run over a native document built
  from the ODBC catalog with placeholder terms. Tables whose primary key includes a
  foreign-key column (for example `Order_Details`) get no terms, because the converter
  recurses on them; the page says which.

#### Generate RDF Views (demo)

On the OWL view, *Generate RDF Views* runs the Virtuoso RDF Views pipeline against a
destination server chosen in the page (demo.openlinksw.com, vec.demo.openlinksw.com or
another host). The connection is SQL over ODBC with a user and password typed into the
page and held in memory for the session. The stored local credential is only used for
sources that resolve to localhost, and is never sent to the page.

1. **Prepare (no writes).** The server's own generators (`OAI.DBA.RDFVIEW_ONTOLOGY_FROM_TABLES`,
   `RDFVIEW_FROM_TABLES`, `RDFVIEW_GENERATE_DATA_RULES`) produce the ontology, the view
   script and the rewrite rules. The page shows the IRI patterns, collisions, what
   deploying would change, a modeling review, and each script exactly as it will run.
   IRIs use the server's own `URIQA DefaultHost`; the scheme stays as generated.
2. **Deploy (gated).** Disabled until both approvals are ticked and the destination
   host is typed; the server re-checks the plan id, host and approvals. Order: ontology
   graph, SKOS annotations, OWL concept ontology with alignment, view script, rewrite
   rules, audit, entity sample, dereference check. It stops at the first failure.
3. **Roll back** runs the drop script, clears the graph and removes the two virtual
   directories. It leaves the rewrite-rule lists and the SQL views the view script
   created in the source schema.

The generators need the HTTP layer's identity, so over plain ODBC the page sets it
with `connection_set('SPARQLUserId', ...)` from the typed SQL user. Results longer
than 2047 characters are read back as base64 chunks and long scripts are sent in
chunks, because of how the driver describes string results and long parameters.

What is not automated: discovery of and alignment to external vocabularies, OWL
characteristics beyond functional and key, and converting columns that name a thing
into object properties (the page lists candidates). SKOS labels are generated
mechanically. `RDFVIEW_SYNC_TO_PHYSICAL_STORE` is not called. Generated names such as
`Order_Details` or `has_customers` break UpperCamelCase/lowerCamelCase and are deployed
as generated; the concept ontology uses conforming names.

**Status of testing.** Prepare was run end to end against a local Virtuoso (14
`Demo.demo` tables, segment `odbcdemo`: no collisions; 15 quad maps, 19 IRI classes,
15 SQL views; 108 concept terms, 100 aligned). Deploy was then run from the page
against demo.openlinksw.com (through an SSH tunnel to the SQL port, as the user) on
2026-12-12, for the same 14 tables and segment `odbcdemo`. It **stopped part way**:
the ontology, SKOS annotations and concept ontology loaded (2,207 triples in
`http://demo.openlinksw.com/schemas/odbcdemo/`), and the view script ran far enough to
create the quad maps and IRI classes (the view graph `http://demo.openlinksw.com/odbcdemo#`
then returned 64,386 triples across 16 types) and the SQL view `Demo.demo.odbcdemo__Total`,
but the page reported `statement 20: 42S02 SQ025: The target name is a table` and
skipped the later steps. The cause was not established; the failing statement looks to be
`drop view "Demo"."demo"."odbcdemo__Total"`, which the generated script issues before
creating the view, and the server's script runner continued past it. The deploy code still
treats any failed statement as a stop, so it will report the same failure on a first run.
The rewrite rules were then applied separately, on top of that partial deploy, from the
generated rules script. Two faults in the generated rules were found and corrected (the
page now applies the same corrections, `fix_rules`):
- Rules that rewrite to `/sparql?query=` lose the query, because the server answers
  `/sparql` with a 301 to `/sparql/` that drops the query string; Turtle requests got a 406.
  `/sparql/?query=` works.
- The ontology rule described from `.../schemas/<segment>#`, but the ontology is loaded
  into `.../schemas/<segment>/`, so ontology terms described as empty.
After the corrected rules, entity IRIs (customers, orders, products) and an ontology term
returned 200 for `text/turtle` and `application/rdf+xml` directly, and for `text/html` by a
303 to the describe page. That check was done with curl, not through the page's own
dereference step, which has not been run against this server. Roll back has not been run
against a live server. The page's Prepare was not run against this server before the
deploy; read-only checks through isql were (host `demo.openlinksw.com`, no SSL port, 14 tables,
no collisions, 14 classes and 19 IRI classes from the generators). Through a tunnel,
enter `localhost` and the tunnel port as host and port; the minted IRIs use the server's
`DefaultHost`, and the host to type for the deploy confirmation is that name.

#### Usage examples: from ODBC tables to a Linked Data deployment

These follow the run made against demo.openlinksw.com on 2026-12-12 (14 `Demo.demo`
tables, IRI path segment `odbcdemo`). Read "Status of testing" above first: that deploy
stopped part way, and the rewrite rules were applied separately.

**1. Connect the source and look at the ontology.**

```bash
PORT=8765 ./demo/run_iodbc.sh        # then open http://localhost:8765/
```

Choose a DSN (or a File DSN or a direct driver connection), load the catalogs, pick the
qualifier (`Demo`) and connect. *Draft ontology* → *2 · OWL Ontology* shows the OWL
generated from the Ossie ontology; *Generate RDF Views* opens the deployment panel.

**2. Prepare against the destination (writes nothing).** Reaching a server only through
an SSH tunnel to its SQL port:

```bash
ssh -N -L 21118:localhost:21118 demo.openlinksw.com
```

In the panel set host `localhost`, port `21118`, catalog `Demo`, an IRI path segment
(`odbcdemo`), your SQL user, type the password, tick the tables and press *Prepare*.
Check the IRI table, the collision list and "What deploying will change" before going on.
The same checks can be made read-only with `isql localhost:21118 <user>` (server
identity, `SELECT cfg_item_value(virtuoso_ini_path(), 'URIQA', 'DefaultHost')`, that the
tables exist, that no `/odbcdemo` virtual directory, rewrite rule, quad map or graph
exists).

**3. Deploy.** Tick both approvals, type the destination host (the server's
`DefaultHost`, not `localhost`) and press *Deploy*. Review each step's result; the deploy
stops at the first failed step. If it does, inspect what was applied before retrying or
rolling back (see Status of testing).

**4. Explore the generated graph with SPARQL.** Types in the view graph with a sample
entity and a count each (HTML results; the CSV form is below):

http://demo.openlinksw.com/sparql/?default-graph-uri=&query=SELECT%20%3Ftype%20%28SAMPLE%28%3Fentity%29%20AS%20%3FsampleEntity%29%20%28COUNT%28%3Fentity%29%20AS%20%3FentityCount%29%0AFROM%20%3Chttp%3A%2F%2Fdemo.openlinksw.com%2Fodbcdemo%23%3E%0AWHERE%20%7B%20%3Fentity%20a%20%3Ftype%20%7D%0AGROUP%20BY%20%3Ftype%0AORDER%20BY%20DESC%28%3FentityCount%29&format=text%2Fhtml&timeout=30000

CSV: http://demo.openlinksw.com/sparql/?default-graph-uri=&query=SELECT%20%3Ftype%20%28SAMPLE%28%3Fentity%29%20AS%20%3FsampleEntity%29%20%28COUNT%28%3Fentity%29%20AS%20%3FentityCount%29%0AFROM%20%3Chttp%3A%2F%2Fdemo.openlinksw.com%2Fodbcdemo%23%3E%0AWHERE%20%7B%20%3Fentity%20a%20%3Ftype%20%7D%0AGROUP%20BY%20%3Ftype%0AORDER%20BY%20DESC%28%3FentityCount%29&format=text%2Fcsv&timeout=30000

```sparql
SELECT ?type (SAMPLE(?entity) AS ?sampleEntity) (COUNT(?entity) AS ?entityCount)
FROM <http://demo.openlinksw.com/odbcdemo#>
WHERE { ?entity a ?type }
GROUP BY ?type
ORDER BY DESC(?entityCount)
```

Build the URL for another server or graph by URL-encoding the query into
`http(s)://<host>/sparql/?query=...&format=text%2Fhtml`. Use `/sparql/` with the trailing
slash: `/sparql` is answered with a 301 to `/sparql/` that drops the query string.

**5. Dereference the IRIs.** Entity and ontology IRIs are served through the rewrite rules
by content negotiation (use the IRI without its `#this` fragment, as a client does):

```bash
curl -s -L -H "Accept: text/turtle" \
  http://demo.openlinksw.com/odbcdemo/customers/CustomerID/ALFKI
curl -s -L -H "Accept: application/rdf+xml" \
  http://demo.openlinksw.com/odbcdemo/orders/OrderID/10643
curl -s -L -H "Accept: text/turtle" \
  http://demo.openlinksw.com/schemas/odbcdemo/Customers
```

`text/html` is redirected (303) to the server's describe page. On 2026-12-12 these
returned 200 for Turtle and RDF/XML after the rule corrections described above.

**6. Roll back** removes the quad maps and IRI classes, clears the ontology graph and
removes the two virtual directories. It leaves the rewrite-rule lists, and the SQL views
the view script created in the source schema (`Demo.demo.odbcdemo__Total`). Rollback has not
been run against a live server.

## Vault

Vault is off by default. It turns on only when all four of these are set:

- `VAULT_ADDR`
- `VAULT_NAMESPACE`
- `VAULT_ROLE_ID`
- `VAULT_SECRET_ID`

`VAULT_AUTH_MOUNT` and `VAULT_KV_MOUNT` are optional overrides. A partial
configuration is ignored with a warning, and credentials fall back to plaintext
storage in Postgres.
