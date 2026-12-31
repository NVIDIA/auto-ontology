<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ODBC connector implementation guide

For maintainers. This explains how the `odbc://` connector in
`auto_ontology/connectors/odbc.py` is built and why. For using it (connection forms,
driver managers, caveats, examples) see the ODBC section of
[`connections.md`](./connections.md).

## 1. What it is, and the design decision behind it

One class, `ODBCDatabase(SQLDatabase)`, serves any DBMS that has an ODBC driver. Nothing
in it is specific to a backend. What the connected engine is, how it quotes and
qualifies names, and what its catalog supports are read from the driver at connect time
(`SQLGetInfo`) and through the ODBC catalog functions (`SQLTables`, `SQLColumns`,
`SQLPrimaryKeys`, `SQLForeignKeys`). The connector does not query `information_schema`
for structure.

That is the point of ODBC: the metadata calls let the connector work out the target
engine's behaviour deductively, so there is no per-backend subclass. The one place it
still asks the engine's own SQL is view definitions (section 6), because ODBC has no
catalog call for them.

It binds to `pyodbc`, the Python ODBC module, imported lazily (`_import_pyodbc`). A
deployment without the `odbc` extra still loads every other connector, and a missing
`pyodbc` raises an error that names the extra.

## 2. Files touched

| Change | File |
|---|---|
| Connector | `auto_ontology/connectors/odbc.py` |
| Register `"odbc": ODBCDatabase`; add to the tuple of connectors that take a `schemas` allowlist | `auto_ontology/connectors/registry.py` |
| Build an `odbc://` URL from a connection form | `auto_ontology/connectors/connection_string_factory.py` (the `odbc` branch) |
| Required-field validation for the type | `auto_ontology/server/connections/service.py` (`_validate_required_fields`, alongside `fabric`; `_check_odbc_connects` connects once on save; `_with_stored_secrets` reuses the stored password only for the same `_odbc_target`) |
| Optional dependency | `pyproject.toml` (`odbc = ["pyodbc>=5.5.0"]`, added with `uv add`; 5.5 is the first with `Connection.decimal_mode`, see `_set_decimal_mode`) |
| Tests | `auto_ontology/connectors/tests/test_odbc.py` (offline), `test_odbc_live.py` (live) |
| Frontend type, fields, icon, schema picker | `frontend/…/enums/connection.ts`, `types/connection.ts`, `common/icons/svg/odbc.svg`, `Icon.tsx`, `ConnectionTypeStep.tsx`, `ConnectionModal.tsx` |
| User docs | `docs/connections.md` |

The base contract is `SQLDatabase` in `connectors/base.py`: `execute`, `get_tables`,
`get_columns`, `get_queries`, `get_views`, `get_pks`, `get_fks`, `dialect`,
`database_name`, `close`.

## 3. Connection URL

```
odbc://[user[:password]@]/?dsn=<DSN>
odbc://[user[:password]@]/?filedsn=</path/to/file.dsn>
odbc://[user[:password]@]/?driver=<Driver Name>&Server=host&Port=1111
```

These are the three connection-string forms of the ODBC specification: a User or System
DSN (which scope it comes from is the driver manager's business), a File DSN and a direct
DSN-less connection. `_parse_connection_string` enforces:

- **Exactly one** of `dsn`, `filedsn`, `driver`. `check_connection_policy` applies the
  deployment's settings to the parsed URL: `check_native_selector` refuses a `driver`
  not listed in `ODBC_ALLOWED_DRIVERS` and a `filedsn` outside `ODBC_FILEDSN_DIRS`,
  and `check_dsn_attributes` refuses attributes on a DSN connection that are not in
  `ODBC_DSN_ATTRIBUTES`, since they override the DSN's own settings and could send its
  stored credentials to another host. It runs in `__init__` before `pyodbc.connect`,
  and at save time (`validate_connection_string`) from the connections service.
- **Reserved parameters** (`_RESERVED_PARAMS`) are the connector's own: the three form
  selectors above, `catalog`, `dialect`, `metadata_database`, `login_timeout`, `readonly`,
  `autocommit` and `decimal_mode`. Each may appear once: a repeat is refused rather than resolved,
  so a free-form attribute cannot override the routing name. Every other
  query parameter is passed to the driver verbatim as an ODBC attribute, so per-driver
  keywords (`Server`, `Host`, `Address`, `Database`, …) need no support in the connector.
- **No password in the query string.** `PWD` and `Password` are refused
  (`_FORBIDDEN_PARAMS`). Only the URL's userinfo is redacted from logs, so that is the
  only place a password may travel. The factory repeats the rule for the form's
  `attributes`, and also refuses there the reserved parameters the form sets from
  its own fields (`FORM_OWNED_PARAMS`).
- **Attribute names** are checked by `validate_attribute_name`, in the factory and the
  parser: a keyword grammar (no `;`, `=` or braces, which would start another
  attribute after URL decoding), no credential-like names (attributes are stored in
  plain text), and no `SAVEFILE`.
- **Quoting.** `_odbc_value` brace-quotes a value only when it needs it (it is empty, contains `;`,
  `{` or `}`, or has edge whitespace; some drivers, Virtuoso's included, reject braces on
  attributes they parse by hand), so plain values stay readable in the connection string.

`connection_string_factory.py` accepts `attributes` either as `KEY=VALUE` lines (the form's
textarea) or as an object, and maps the form's `database` to `metadata_database`.

## 4. Connect: reading the engine from the driver

`__init__` does the work in this order:

1. Parse the URL and import `pyodbc`.
2. `pyodbc.connect(...)` with the built connection string and `autocommit`, `readonly`
   and `login_timeout` from the URL. A `pyodbc.Error` passes through `_iodbc_hint`
   (section 8). Then `conn.decimal_mode` is set (default `DEFAULT_DECIMAL_MODE`,
   `text`): pyodbc's own default, `binary`, silently reads every Virtuoso decimal as
   `-0`. A pyodbc without the attribute (< 5.4) already reads text. On Informix, once the
   engine is known, `_use_locale_decimals_if_exact` may change it to `locale` for `MONEY`.
3. Everything from here on runs in `_setup`; if it raises, the connection is closed
   before the error propagates. Read `SQL_DBMS_NAME`, `SQL_DBMS_VER`, `SQL_IDENTIFIER_QUOTE_CHAR` and
   `SQL_CATALOG_NAME_SEPARATOR` and `SQL_CATALOG_LOCATION` with `SQLGetInfo`.
4. Choose the dialect: the `dialect=` override, else `_dialect_for(dbms_name)` (section 5).
5. Work out the catalog this connection covers (section 7), and switch the session to it.
6. Read `SQL_CATALOG_USAGE`; if bit `SQL_CU_DML_STATEMENTS` is set, names in DML may carry a
   catalog, and `qualify()` will add it.
7. Set `database_name` to `metadata_database`, else the catalog, else the DSN, else `odbc`.

`database_name` is how Auto-Ontology routes SQL to a connection, so two connections to the
same server but different catalogs get different names.

## 5. SQL dialect and the text-cast type

`_dialect_for` maps the engine name onto a sqlglot dialect and defaults to `postgres`.
Engines sqlglot has no dialect for are mapped onto the nearest one. SQL Server is matched
both as `Microsoft SQL Server` and as `MS SQL Server`, the OpenLink UDA agent's name for it.
Virtuoso is `tsql`
(`TOP n`, no `LIMIT`). For the default dialect, and for names in `_APPROXIMATE_DIALECT_DBMS`
(`virtuoso`), the connector does not assume the cast type is `TEXT`: `_varchar_type_name`
asks the driver (`SQLGetTypeInfo`) for its own VARCHAR type name and uses that as
`text_cast_type`. On Virtuoso `CAST(x AS TEXT)` fails, which is why this exists.

A user can always override with `dialect=`.

## 6. Introspection

Each method calls an ODBC catalog function through `_catalog_rows`, which opens a cursor
under the lock. `pyodbc` does not expose `SQLGetFunctions`, so "not supported" is
detected by calling the function: a "not supported" SQLSTATE (`_UNSUPPORTED_SQLSTATES`:
`IM001`, `HYC00`, `HY096` and their ODBC 2 spellings) yields no rows, and any other
error is raised. A failed read must not look like an empty source, or ingestion would
clear the keys it already knows. Only the `SQL_ALL_CATALOGS` lookup in `get_schemas`
passes `probe=True`, because its failure only skips the catalog-name check.

Result sets mix ODBC 2 names (`table_qualifier`, `table_owner`) and ODBC 3 names
(`table_cat`, `table_schem`) depending on driver and function, so **columns are read by
position**, which the standard fixes. The position comments in the code (`0 cat, 1 schem,
2 table, …`) are the contract; keep them when editing.

- **Identifiers** go through `_text`, which removes only trailing blanks: some drivers
  (Informix's) return names from padded `CHAR` columns. Leading whitespace is kept, so
  two names that differ by it stay distinct. Type names go through `_label`, which strips both.
- **Engines without schemas** (`SQL_SCHEMA_USAGE` 0, `TABLE_SCHEM` NULL, as on MySQL)
  show their tables under the catalog's name. That name is display only: `_table_rows`
  also returns the physical schema (`None`), which is what `SQLPrimaryKeys` and
  `SQLForeignKeys` receive, and `qualify` writes `catalog.table`, not
  `catalog.catalog.table`.
- **Pattern arguments are escaped.** In ODBC 3 `SQLTables`' catalog argument is a search
  pattern, so `_` and `%` in a catalog name are wildcards (`stores_demo` would also match
  `storesXdemo`). `_list_tables` escapes them with `SQL_SEARCH_PATTERN_ESCAPE` (`_pattern`).
  If the escaped name finds nothing, as with a driver that takes the argument literally the
  ODBC 2 way, it is tried again unescaped; `_in_scope` drops other catalogs' rows either way.
  Ordinary arguments, the catalog for `SQLColumns`, `SQLPrimaryKeys` and `SQLForeignKeys`,
  are passed literally (`_catalog_args`).
- **One `SQLTables` call per pass.** `get_tables` reads the table list and starts an
  introspection pass; `get_columns`, `get_views`, `get_pks` and `get_fks` reuse it
  (`_tables_listing`) instead of calling `SQLTables` again. `get_schemas` also reads it
  afresh, and a listing older than `_TABLES_LISTING_TTL_S` (60 s) is read again, so a
  long-lived connection never answers from an old list.
- **Foreign keys** are kept only when both ends are in the covered catalog; a key into
  another catalog could otherwise attach to a same-named local table. They are read
  only with the covered catalog current: see the catalog rules below.
- **`SQLGetInfo`** values a driver does not support fall back to a default and are logged
  at debug level with their info key; errors other than driver errors are raised.

| Method | ODBC call | Notes |
|---|---|---|
| `get_tables` | `SQLTables` | Drops `SYSTEM TABLE`, `SYSTEM VIEW`, `SYNONYM` and `information_schema`; type mapped by `_table_type` (view, materialized view, base table). |
| `get_columns` | `SQLColumns` | `is_nullable` is a boolean from `NULLABLE`, or `None` when the driver says unknown. Drops columns of objects the table filter removed, so there are no orphan columns. |
| `get_pks` | `SQLPrimaryKeys` | One call per base table. |
| `get_fks` | `SQLForeignKeys` | One call per base table (foreign side). |
| `get_views` | `information_schema.views` | See below. |
| `get_queries` | none | ODBC has no query history; always empty. |

**Per-table keys are slow on very large catalogs**, because `SQLForeignKeys` needs a table
name on most drivers. It is correct and bounded, not fast.

**Views.** ODBC has no call for view definitions. The connector selects from
`information_schema.views`, catalog-qualified (`"CAT".information_schema.views`) where the
engine has several catalogs. Without such a view, views are ingested with no definition.
The lookup runs with `timeout_s=_VIEW_TEXT_TIMEOUT_S` (30 s): view text is optional, so a
`StatementTimeout` leaves the views without text instead of holding up ingestion. Lost
connections (SQLSTATE class 08, `HYT01`) are still raised.

`unsampled_column_types` lists long-object types (`LONG VARCHAR`, `CLOB`, `BLOB`, …) that
profiling must not read in full.

## 7. Catalogs, schemas and the allowlist

A connection covers **one catalog**, the way the Trino and Kyuubi connections do. Objects
are addressed `catalog.schema.table`. Where an engine holds several catalogs (Virtuoso
qualifiers), add one connection per catalog.

- Without `catalog=`, `_default_catalog` checks the bound catalog (`SQL_DATABASE_NAME`)
  against `SQLTables(catalog='%')`. If the name is listed, or the driver lists nothing or
  the listing fails, the bound name is the catalog. If one other catalog is listed, that
  one is: the SQLite driver reports the database file's path while listing only `main`,
  and filtering by the path found no tables. If several are listed and none is the bound
  name, the connection is refused and asks for `catalog=`. The same applies when the
  driver reports no database name at all. A connection never runs
  unscoped when the driver has a catalog: unscoped calls may span catalogs, and rows
  from two catalogs with the same `schema.table` would merge.
- A `catalog=` given in the URL takes the driver's own spelling from its catalog list
  (`_listed_spelling`): an exact match wins, then a single match ignoring case, since
  quoted names are case-sensitive on most engines; a name matching several catalogs
  that differ only by case is refused, and so is one the list does not have (Virtuoso
  switches to any name without complaint). If the driver refuses to make it the current
  catalog, the connection is refused, whether or not DML takes catalog names: catalog
  functions may then answer for the bound catalog (Virtuoso's `SQLForeignKeys` returns
  nothing outside the current one, which ingestion would read as "no keys" and clear
  the stored ones). A catalog the connector chose itself is not refused: it is the only
  one listed and names the bound database (SQLite's `main`). The connections service
  connects once on save (`_check_odbc_connects`), so these refusals show in the form.
- Every catalog call is scoped to the covered catalog (`_catalog_args`), because an
  unscoped `SQLTables` returns only the bound catalog and would hide the rest of a
  multi-catalog engine without saying so.
- `_in_scope` keeps rows of the covered catalog, plus rows from drivers that have none.
  Catalog names are compared ignoring case (`_same_catalog`), unless the driver lists
  catalogs that differ only by case: that engine tells them apart, so names, the scope
  check and the decision to switch catalogs all compare exactly.
- `_switch_catalog` sets `SQL_ATTR_CURRENT_CATALOG` (attribute 109) when `catalog=` differs
  from the driver's default. Virtuoso's `SQLForeignKeys` resolves relative to the
  session's current catalog and returns nothing for another one, even when asked for it by
  name; the attribute also makes bare names resolve there. If the driver refuses it for a
  `catalog=` given in the URL, `_setup` refuses the connection; a catalog the connector
  chose itself (the only one listed, as SQLite's `main`) names the bound database and is
  kept.
- `get_schemas` lists the covered catalog's schemas for the picker and the connection test,
  and validates the catalog: a mistyped `catalog=` fails there, naming the real ones,
  instead of ingesting nothing.
- The `schemas` allowlist is matched case-insensitively (`_schema_ok`). A schema in the
  allowlist that does not exist is ignored and ingests nothing.
- With an allowlist, `SQLTables` and `SQLColumns` are called once per allowlisted schema
  (`_allowlisted_schema_names`, `_list_tables_in`, `_column_rows`), not for the whole
  catalog. The driver's spelling of each name comes from `SQL_ALL_SCHEMAS`; the names are
  escaped as patterns, with the literal name tried again when the escaped one finds
  nothing. The catalog is listed whole and filtered afterwards, as before, whenever listing
  by schema could miss something, because ingestion removes what a listing leaves out: an
  engine without schemas, an allowlisted name the driver does not list as a schema, or one
  that is also a catalog's name (tables without a schema are shown under it). The schema picker (`get_schemas`)
  always lists the whole catalog; scoped and whole listings are cached apart.
- `ingest_scope_terms` returns `["catalog=X"]` only when a catalog is set, so changing the
  catalog re-ingests. Going from a named catalog to none still changes the terms.

`qualify(schema, table)` quotes each part with the driver's own quote character and adds
the catalog when `SQL_CATALOG_USAGE` allows it in DML, whether or not the table has a schema.
Without it a bare name would resolve in the session's current catalog and profile the wrong
tables. Where the catalog goes is the driver's: `SQL_CATALOG_NAME_SEPARATOR` and
`SQL_CATALOG_LOCATION` give `"catalog"."schema"."table"` on most engines,
`"catalog":"schema"."table"` on Informix and `"schema"."table"@"catalog"` where the catalog
is an Oracle database link (`_with_catalog`, also used for the catalog-qualified
`information_schema.views`).

The schema is written only where `SQL_SCHEMA_USAGE` allows it in DML (or reports nothing),
and never for a table listed without one: the catalog's name shown in its place is a
stand-in, tracked per table by its exact listed names (`_is_standin`), since a catalog can
hold both schema-less
tables and a real schema of the same name. If one table name appears both ways, the two
would share one shown identity, so ingestion refuses the listing and names the table; the
schema picker still lists it. A blank `SQL_IDENTIFIER_QUOTE_CHAR` means the
driver has no quoted identifiers: names go bare, and one that needs quoting is refused
(`_quote_name`); a failed lookup still falls back to `"`.

## 8. Driver managers: what the connector does not do

The connector passes **no encodings, DSN overrides or wide-character options** to pyodbc.
Driver-manager settings belong to the driver manager. A DSN, `odbc.ini` and `odbcinst.ini`
behave as they do for any other ODBC client, and unixODBC and iODBC must both work.

The one case that needs care is iODBC. Its `SQLWCHAR` is 4 bytes, and pyodbc defaults to
UTF-16, so unless iODBC is told its application's wide-character type, the DSN is unreadable
and errors come back as garbled text. The fix is configuration, in the driver manager:

```
ODBC_APP_UNICODE_TYPE=utf16            # environment variable, or
AppUnicodeType = utf16                  # in the [ODBC] section of odbcinst.ini
```

The setting has no effect in a DSN section or in `odbc.ini`.

The connector only diagnoses. `_iodbc_hint` fires when `pyodbc.SQLWCHAR_SIZE == 4` and the
connect error's SQLSTATE starts with `IM`; it then raises `ODBCConfigurationError` with the
instruction above. Nothing is changed on the user's behalf. An earlier version overrode the
encoding in the connector and fell back to `USE <catalog>`; both were removed because they
hid a misconfigured driver manager and diverged from how iODBC and unixODBC differ. Do not
reintroduce a provider-level override.

Other things that differ between the two managers:

- **SQLSTATEs.** iODBC reports ODBC 2 states (`S1T00`, `S1000`, `37000`); unixODBC reports
  ODBC 3 (`HYT00`, `HY000`, `42000`). `_TIMEOUT_SQLSTATES` holds both timeout spellings.
  Never match on one.
- **File DSNs** work on iODBC but failed with `IM002` on unixODBC 2.3.14, in the tests made.
  The cause was not established.
- **A direct connection by driver path** worked on unixODBC and failed on iODBC; by driver
  name it works on both.

The recipe for building a pyodbc linked against iODBC is in `docs/connections.md`, "Using iODBC".

## 9. Execution and concurrency

- **One connection, one lock.** pyodbc connections are not thread-safe (DB API threadsafety
  1) and profiling runs tables in parallel, so a re-entrant lock serialises every statement
  and catalog call. The cost is that profiling does not run in parallel through this
  connector.
- **Timeouts.** `execute(..., timeout_s=)` sets `Connection.timeout`, which pyodbc applies as
  `SQL_ATTR_QUERY_TIMEOUT`. It takes whole seconds, rounded up (`max(1, ceil(timeout_s))`),
  and the previous value is restored in a `finally`. A SQLSTATE in `_TIMEOUT_SQLSTATES`
  becomes `StatementTimeout`. This depends on the driver honouring the attribute. A driver
  that refuses it, when it is set or when a cursor is created with it, is remembered
  (`_query_timeout_attr`) and its statements are cancelled
  from a `threading.Timer` with `SQLCancel` (`_cancel`); whatever SQLSTATE the cancelled
  call reports (`HY008`, or `HY010` from the UDA PostgreSQL agent), it becomes
  `StatementTimeout`, unless it is a lost connection (class `08`, `HYT01`), which is raised
  as such. A lost connection while the attribute is set (class `08`, `HYT01`) is raised,
  not taken for a refusal. A running cancel finishes before the rollback of a failed statement and
  before the cursor is closed (`_stop_timer`: `timer.cancel()`, then `timer.join()`).
  The cancel works only where the driver honours it: the UDA
  PostgreSQL agent stops a statement while its rows are fetched (which bounds the view
  lookup) but not while it executes, so a long `pg_sleep` overruns and returns normally.
- **Read-only is advisory.** `readonly=true` sets `SQL_ATTR_ACCESS_MODE`, which drivers may
  ignore. The class therefore leaves `supports_read_only = False` rather than promise an
  engine-enforced refusal of writes.
- **Results.** `_frame` builds the DataFrame from `cursor.description`; large integers stay
  exact; a statement with no result set returns an empty frame.

## 10. Frontend

`ConnectionType.ODBC` with the fields `dsn`, `filedsn`, `driver`, `attributes`, `catalog`,
`schema`, `user`, `password` and `dialect`. Exactly one of `dsn`, `filedsn` and `driver` is
required (`CONNECTION_EITHER_FIELDS`); the backend validates the same rule. ODBC is in
`SCHEMA_SELECTION_TYPES`, so the wizard shows the schema picker, backed by `get_schemas`.
The icon is `common/icons/svg/odbc.svg`, registered as `IconName.Odbc` in `Icon.tsx` and
mapped in `ConnectionTypeStep.tsx`.

## 11. Tests

- **Offline**, `auto_ontology/connectors/tests/test_odbc.py`. A fake `pyodbc`
  (`FakeConnection`, `FakeCursor`, `FakeError`) covers URL parsing and quoting, password refusal and redaction, the factory, dialect inference,
  metadata and catalog scoping, key and view handling, timeouts, `qualify`, the schema
  allowlist, the iODBC hint, and the three DSN forms. These run in CI with no driver.
- **Live, opt in**, `auto_ontology/connectors/tests/test_odbc_live.py`. Set
  `AUTO_ONTOLOGY_ODBC_TEST_URL` to a reachable `odbc://` URL to run the tests that
  connect, round-trip non-ASCII text and decimals, check that every column belongs to an
  ingested table, and recover after a failed statement. `AUTO_ONTOLOGY_ODBC_TEST_SLOW_SQL`
  adds a statement that runs for several seconds, to test timeouts, and
  `AUTO_ONTOLOGY_ODBC_TEST_SCHEMAS` a schema allowlist. The live tests are written to pass
  on either driver manager and on every engine tested: `_ENGINE_SQL` gives Oracle and
  Informix the `FROM` clause and string cast they need, and the decimal tests skip on
  SQLite. Without the URL the module skips as a whole, so
  it counts as one skip in CI's "Fail if the fixture-backed tests silently skipped" check,
  which allows one per live connector.

To test both managers, run the live tests once with each pyodbc build (the default unixODBC
one and an iODBC-linked one, with `ODBC_APP_UNICODE_TYPE=utf16`), as described in
`docs/connections.md`, "Testing with both driver managers".

## 12. Adding support for another driver

1. Try it: `odbc://?dsn=<name>` against it with `AUTO_ONTOLOGY_ODBC_TEST_URL` set. Most
   drivers need nothing.
2. If the dialect is wrong, pass `dialect=` first. Only if the engine is common, add its
   name to `_dialect_for` (and to `_APPROXIMATE_DIALECT_DBMS` if sqlglot has no matching
   dialect).
3. If a catalog call returns nothing, check the driver's own catalog behaviour before
   special-casing: `_catalog_rows` treats only the "not supported" SQLSTATEs as no
   rows. If a driver reports "not supported" under another state, add that state to
   `_UNSUPPORTED_SQLSTATES` rather than swallowing errors.
4. If foreign keys disappear outside the default catalog, the driver probably resolves
   relative to the current catalog; `_switch_catalog` covers that when the driver accepts
   attribute 109, and `_setup` refuses an explicit catalog when it does not.
5. Add a fake-driver test for the quirk. Do not add backend-specific branches to the live
   tests.

## 13. Known limits

- Verified on macOS (arm64) with pyodbc 5.5.0. The live tests passed against
  [OpenLink Virtuoso 8.3](https://virtuoso.openlinksw.com/) on unixODBC 2.3.14 and iODBC 3.52.16, with identical
  results across 38 catalogs, and on iODBC against SQLite (OpenLink SQLite driver 10.0;
  decimal tests skipped) and, through OpenLink UDA Multi-Tier,
  [Informix](https://www.openlinksw.com/drivers/informix/odbc/), [Oracle](https://www.openlinksw.com/drivers/oracle/odbc/),
  [SQL Server](https://www.openlinksw.com/drivers/sql-server/odbc/) and [PostgreSQL](https://www.openlinksw.com/drivers/postgresql/odbc/).
  [MySQL](https://www.openlinksw.com/drivers/mysql/odbc/) through UDA passed all but the key test: the driver's
  `SQLPrimaryKeys` fails for a table with a space in its name. Other drivers are untested.
  These are the databases we had available for testing, not the limits of driver
  support. OpenLink's ODBC drivers are upward compatible across the databases they
  support; for Oracle, that means 7.x through the latest release.
- Through UDA, the non-Unicode Generic driver truncates bound strings to one character;
  use the Unicode one, with `WideAsUTF16 = Yes` on iODBC. Oracle's whole-database
  `SQLTables`, which the schema picker needs, timed out (`08S01`) through UDA; a schema
  allowlist avoids it.
- The full ingestion into Postgres, with embeddings, was never run with this connector. The
  connector-level extraction (`extract_tabular_db_data`) was.
- A System DSN lost the Virtuoso Unicode driver's `WideAsUTF16` option in the tests made;
  put it in the URL (`&WideAsUTF16=Yes`) and list `WideAsUTF16` in `ODBC_DSN_ATTRIBUTES`,
  which a DSN connection needs before it may add an attribute. A User DSN and the
  connection string kept it.
- Linked tables whose source is down list their metadata and fail when queried; profiling
  treats that as no profile.
- Turn driver-manager tracing off: it can write connection strings, including the password,
  to a log.
