# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic ODBC connector, driven by the driver's own metadata.

Any DBMS with an ODBC driver can be ingested and queried through this one
class. Nothing in it is specific to a backend: what the connected engine is,
how it quotes and qualifies names, and what its catalog supports are all read
from the driver at connect time (``SQLGetInfo``) and through the ODBC catalog
functions (``SQLTables``, ``SQLColumns``, ``SQLPrimaryKeys``,
``SQLForeignKeys``), not from ``information_schema`` SQL.

Connection URL::

    odbc://[user[:password]@]?dsn=<DSN>[&dialect=<name>][&metadata_database=<name>]
    odbc://[user[:password]@]?filedsn=</path/to/file.dsn>
    odbc://[user[:password]@]?driver=<Driver Name>&Server=host&Port=1111

These are the connection-string forms of the ODBC specification: a User or System
DSN (``DSN=``, which scope it comes from is the driver manager's business), a File
DSN (``FILEDSN=``) and a direct, DSN-less connection (``DRIVER=``).

* Exactly one of ``dsn``, ``filedsn`` or ``driver`` is required. ``driver`` and
  ``filedsn`` must be approved by the deployment (``ODBC_ALLOWED_DRIVERS``,
  ``ODBC_FILEDSN_DIRS``; see :func:`check_native_selector`). Every other query
  parameter that is not reserved below is passed to the driver verbatim as an
  ODBC attribute, so per-driver keywords (``Server``, ``Host``, ``Address``,
  ``Database`` ...) need no support here. Attribute names are checked
  (:func:`validate_attribute_name`); a reserved parameter may appear only once.
* ``user`` and ``password`` go in the URL's userinfo and become ``UID`` / ``PWD``.
  A ``PWD`` or ``Password`` query parameter is refused: only userinfo is
  redacted from logs.
* ``catalog`` selects the qualifier (catalog) this connection covers; it
  defaults to the one the DSN or driver binds. A connection covers one catalog,
  the way a Trino or Kyuubi connection does: its objects are addressed as
  ``catalog.schema.table`` and it is routed by :attr:`database_name`. Where the
  engine holds several catalogs (Virtuoso qualifiers), add one connection each.
* ``dialect`` overrides the sqlglot dialect that is otherwise inferred from
  ``SQL_DBMS_NAME``. ``metadata_database`` overrides :attr:`database_name`.
  ``login_timeout`` is a whole number of seconds, 0 for no limit. ``readonly=true`` asks the driver for
  ``SQL_ATTR_ACCESS_MODE=READ_ONLY`` -- advisory, since drivers may ignore it.
* ``decimal_mode`` (``text``, ``binary`` or ``locale``) is pyodbc's
  ``Connection.decimal_mode``: how DECIMAL and NUMERIC values are read. The
  default here is ``text``, not pyodbc's ``binary``; see ``DEFAULT_DECIMAL_MODE``.
  On Informix, whose MONEY values carry a currency symbol, it is ``locale`` when
  that reads a known amount back exactly; see ``_DECIMAL_CHECK_SQL``.

Driver-manager settings are the driver manager's, not this connector's: it passes
no encodings, DSN overrides or wide-character options to pyodbc, so a DSN, an
``odbc.ini`` and an ``odbcinst.ini`` behave as they do for any other ODBC client.
That includes iODBC, which must be told its application's wide-character type
(``AppUnicodeType = utf16`` in the ``[ODBC]`` section of ``odbcinst.ini``, or the
``ODBC_APP_UNICODE_TYPE=utf16`` environment variable) when pyodbc is built
against it; see ``docs/connections.md``.

The ``odbc`` extra installs ``pyodbc``; a driver manager (unixODBC or iODBC)
and the DBMS's ODBC driver are system packages. ``pyodbc`` is imported lazily,
so a deployment without the extra still loads every other connector.

Driver quirks this connector absorbs
------------------------------------
* Catalog result sets mix ODBC 2 names (``table_qualifier``, ``table_owner``) and
  ODBC 3 names (``table_cat``, ``table_schem``) depending on the driver and the
  function, so columns are read by position, which the standard fixes.
* ``pyodbc`` does not expose ``SQLGetFunctions``, so catalog support is probed by
  calling the function: a "not supported" SQLSTATE (``IM001``, ``HYC00``,
  ``HY096``) yields no rows, and any other error is raised as a failed read.
* Primary and foreign keys are fetched per table, because ``SQLForeignKeys``
  needs a table name on most drivers.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from decimal import Decimal
from typing import Any, Mapping, Optional
from urllib.parse import parse_qsl, unquote, urlparse

import pandas as pd
from sqlglot.dialects.dialect import Dialect

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

logger = logging.getLogger(__name__)

DEFAULT_LOGIN_TIMEOUT_S = 30

# How DECIMAL and NUMERIC values are read (pyodbc >= 5.5, ``decimal_mode``).
# pyodbc's default, ``binary``, has the driver fill a SQL_NUMERIC_STRUCT, and a
# driver that fills it wrongly turns every value into a wrong number without an
# error: the Virtuoso ODBC driver 08.03.3321 writes its own internal numeric
# format there, which pyodbc reads as Decimal('-0') (verified on unixODBC and
# iODBC). Converting DECIMAL to text is a conversion every driver must support,
# and is how pyodbc read decimals before 5.4, so it is the default here.
# pyodbc 5.4 reads them only the binary way, with no decimal_mode to change
# it, so the connector refuses to run on 5.4 (see _setup).
DEFAULT_DECIMAL_MODE = "text"
_DECIMAL_MODES = frozenset({"text", "binary", "locale"})

# SQL_DBMS_NAME substring (lower case) -> a query for _DECIMAL_CHECK_VALUE as
# each type the driver may return with a currency symbol. Informix's MONEY is
# reported as SQL_DECIMAL but arrives as '$250.00', which ``text`` refuses.
# ``locale`` drops the symbol, and with it any separator it does not expect:
# where the server writes '250,00' it would return 25000. So it is used only
# after reading a known value back exactly (see _use_locale_decimals_if_exact).
_DECIMAL_CHECK_SQL: dict[str, str] = {
    "informix": (
        "SELECT CAST(-1234567.5 AS MONEY(12,2)), CAST(-1234567.5 AS DECIMAL(12,2)) "
        "FROM systables WHERE tabid = 1"
    ),
}
_DECIMAL_CHECK_VALUE = Decimal("-1234567.5")

# Dialect used when the DBMS name is not recognised and no ``dialect=`` is
# given. It must be a sqlglot dialect name: ``test_registry_dialects`` reads it
# off the class. Postgres syntax (``LIMIT``, ``||``, ``CAST(x AS VARCHAR)``,
# double-quoted identifiers) is the closest common denominator.
_DEFAULT_DIALECT = "postgres"

# SQL_DBMS_NAME substring (lower case) -> sqlglot dialect. First match wins, so
# more specific names come first. Engines sqlglot has no dialect for are mapped
# onto the nearest one, the way HeavyDBDatabase reports "postgres".
_DBMS_DIALECTS: tuple[tuple[str, str], ...] = (
    ("microsoft sql server", "tsql"),
    # How the OpenLink UDA SQL Server agent names it (SQL_DBMS_NAME).
    ("ms sql server", "tsql"),
    ("adaptive server", "tsql"),
    ("azure synapse", "tsql"),
    ("postgres", "postgres"),
    ("redshift", "redshift"),
    ("mysql", "mysql"),
    ("mariadb", "mysql"),
    ("oracle", "oracle"),
    ("sqlite", "sqlite"),
    ("snowflake", "snowflake"),
    ("duckdb", "duckdb"),
    ("clickhouse", "clickhouse"),
    ("bigquery", "bigquery"),
    ("databricks", "databricks"),
    ("spark", "spark"),
    ("hive", "hive"),
    ("trino", "trino"),
    ("presto", "presto"),
    ("teradata", "teradata"),
    ("exasol", "exasol"),
    ("singlestore", "singlestore"),
    ("starrocks", "starrocks"),
    ("doris", "doris"),
    ("dremio", "dremio"),
    # No sqlglot dialect exists. Virtuoso SQL limits rows with ``TOP n`` and
    # rejects ``LIMIT`` / ``FETCH FIRST`` (verified against Virtuoso 8.3), which
    # is T-SQL's form, not Postgres's.
    ("virtuoso", "tsql"),
)

# DBMS names mapped onto a neighbouring dialect rather than their own. For these
# the dialect's spelling of TEXT may not exist, so the text-cast type is read
# from the driver (``SQLGetTypeInfo(SQL_VARCHAR)``) instead.
_APPROXIMATE_DIALECT_DBMS = ("virtuoso",)

# SQLSTATEs for a statement stopped by SQL_ATTR_QUERY_TIMEOUT: HYT00 in ODBC 3,
# S1T00 in ODBC 2 drivers.
_TIMEOUT_SQLSTATES = frozenset({"HYT00", "S1T00"})

# SQLSTATEs that mean "this catalog function or option is not supported", in
# ODBC 3 and ODBC 2 spellings. Only these make a catalog call yield no rows;
# any other error is a failed read and is raised, so ingestion never mistakes
# it for a source that reported no keys.
_UNSUPPORTED_SQLSTATES = frozenset({"IM001", "HYC00", "HY096", "S1C00", "S1096"})

# SQLSTATEs that mean the connection itself failed or the statement timed out,
# as opposed to the statement being wrong for this engine. An optional query
# (such as the view-text lookup) skips the latter but never these.
_CONNECTION_SQLSTATE_CLASSES = ("08",)
_TIMEOUT_OR_LINK_SQLSTATES = frozenset({"HYT00", "HYT01", "S1T00"})


def _is_link_lost(error: BaseException) -> bool:
    """Whether *error* says the connection itself failed (class 08, or HYT01)."""
    state = _sqlstate(error) or ""
    return state.startswith(_CONNECTION_SQLSTATE_CLASSES) or state == "HYT01"


def _is_connection_failure(error: BaseException) -> bool:
    state = _sqlstate(error) or ""
    return state.startswith(_CONNECTION_SQLSTATE_CLASSES) or (
        state in _TIMEOUT_OR_LINK_SQLSTATES
    )


# ODBC's SQL_NULLABLE codes.
_SQL_NO_NULLS = 0
_SQL_NULLABLE = 1

# SQLGetInfo keys, by number, for values pyodbc has no named constant for.
_SQL_SEARCH_PATTERN_ESCAPE = 14
_SQL_DATABASE_NAME = 16
_SQL_DBMS_NAME = 17
_SQL_DBMS_VER = 18
_SQL_IDENTIFIER_QUOTE_CHAR = 29
_SQL_CATALOG_NAME_SEPARATOR = 41
_SQL_SCHEMA_USAGE = 91
_SQL_CATALOG_USAGE = 92
_SQL_CATALOG_LOCATION = 114
# How long one SQLTables listing is reused; see ODBCDatabase._tables_listing.
_TABLES_LISTING_TTL_S = 60.0
# The longest the optional view-text lookup may run; past it, views have no
# text. On some engines information_schema.views is very slow (minutes, through
# the UDA PostgreSQL agent), and it must not hold up ingestion.
_VIEW_TEXT_TIMEOUT_S = 30.0
_SQL_CL_END = 2  # the catalog follows the name, as in Oracle's table@dblink

# ODBC's standard connection attribute for the session's current catalog.
_SQL_ATTR_CURRENT_CATALOG = 109

# SQL_CATALOG_USAGE bit: a catalog name may prefix a table in DML statements.
_SQL_CU_DML_STATEMENTS = 0x1
# SQL_SCHEMA_USAGE bit: schema names may appear in DML.
_SQL_SU_DML_STATEMENTS = 0x1
# A name that needs no quoting: what a driver without quoted identifiers takes.
_BARE_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_$#@]*")
_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off"})

# The SQL-standard metadata schema: present in many engines, never worth ingesting.
_SYSTEM_SCHEMAS = frozenset({"information_schema"})

_RESERVED_PARAMS = frozenset(
    {
        "dsn",
        "filedsn",
        "driver",
        "catalog",
        "dialect",
        "metadata_database",
        "login_timeout",
        "readonly",
        "autocommit",
        "decimal_mode",
    }
)
# Credentials belong in the URL's userinfo. The password is refused in the
# query so it is redacted from logs; the user name so that it is given once:
# a UID= attribute next to the userinfo's user would send two UID keywords,
# and the driver would pick one, perhaps not the user the form shows.
_FORBIDDEN_PARAMS = frozenset({"pwd", "password", "uid", "user"})

# Reserved parameters the connection form sets from its own fields. Given again
# as free-form attributes they would compete with those fields (a second
# ``metadata_database`` would change the name the connection is routed by), so
# the form refuses them there.
FORM_OWNED_PARAMS = frozenset(
    {"dsn", "filedsn", "driver", "catalog", "dialect", "metadata_database"}
)

# An ODBC attribute keyword: letters, digits, ``_``, ``.``, ``-`` and inner
# spaces. Anything else (``;``, ``=``, braces) could end the attribute and start
# another once the URL is decoded, so it is refused rather than escaped: the
# connection-string grammar has no quoting for keywords.
_ATTRIBUTE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.\- ]*")

# Keywords that carry a secret. Only ``password`` (in the URL's userinfo) is
# stored as one and redacted, so driver-specific secrets are refused as plain
# attributes instead of being returned to anyone who can read the connection.
_SECRET_ATTRIBUTE = re.compile(
    r"pwd|passw|secret|token|api_?key|access_?key|private_?key|credential",
    re.IGNORECASE,
)

# Keywords the driver manager acts on itself, outside the driver: ``SAVEFILE``
# writes a File DSN to a path of the caller's choosing.
_DRIVER_MANAGER_PARAMS = frozenset({"savefile"})

# Deployment settings that approve native selectors. A DSN is resolved from the
# driver manager's own odbc.ini and is always allowed; ``driver=`` and
# ``filedsn=`` name native code or a file on the host, so the deployment must
# list what it allows.
ALLOWED_DRIVERS_ENV = "ODBC_ALLOWED_DRIVERS"
FILEDSN_DIRS_ENV = "ODBC_FILEDSN_DIRS"
# Attributes a ``dsn=`` or ``filedsn=`` connection may add on top of the DSN.
# Any attribute given with a DSN overrides the DSN's own value, so ``Server=``
# or ``Host=`` would send the DSN's stored credentials to another host. Every
# driver names its endpoint keywords differently, so this is an allow-list
# the operator fills in (e.g. ``WideAsUTF16``), not a list of forbidden names.
DSN_ATTRIBUTES_ENV = "ODBC_DSN_ATTRIBUTES"

_TABLE_COLUMNS = ["table_schema", "table_name", "table_type"]
_COLUMN_COLUMNS = [
    "table_schema",
    "table_name",
    "column_name",
    "data_type",
    "is_nullable",
    "ordinal_position",
]
_VIEW_COLUMNS = ["table_schema", "table_name", "view_definition"]
_PK_COLUMNS = ["table_schema", "table_name", "column_name", "ordinal_position"]
_FK_COLUMNS = [
    "table_schema",
    "table_name",
    "column_name",
    "referenced_schema",
    "referenced_table",
    "referenced_column",
    "constraint_name",
]


def _import_pyodbc() -> Any:
    try:
        import pyodbc
    except ImportError as exc:
        raise ImportError(
            "The ODBC connector needs pyodbc and an ODBC driver manager with the "
            "target DBMS's driver installed: install the optional dependencies "
            "with `uv sync --extra odbc`, plus unixODBC or iODBC from your "
            "system package manager"
        ) from exc
    return pyodbc


class ODBCConfigurationError(RuntimeError):
    """The driver manager is not set up for this pyodbc; the message says how."""


_IODBC_HINT = (
    "ODBC connection failed (SQLSTATE {state}). This pyodbc was built with a "
    "4-byte SQLWCHAR, as when linked against iODBC, which speaks UTF-16 to "
    "applications only if told to. If the DSN or driver named in the connection "
    "is installed, set ODBC_APP_UNICODE_TYPE=utf16 in the environment, or "
    "AppUnicodeType = utf16 in the [ODBC] section of odbcinst.ini. See "
    "docs/connections.md, 'Using iODBC'."
)


def _iodbc_hint(pyodbc: Any, error: BaseException) -> str | None:
    """A configuration hint when *error* looks like iODBC misread a UTF-16 string.

    Diagnostic only: nothing about the driver manager is changed. With a 4-byte
    ``SQLWCHAR`` and no application unicode type set, iODBC reads the connection
    string wrongly and fails with an ``IM0xx`` state (and unreadable text), which
    would otherwise reach the user as noise.
    """
    state = _sqlstate(error) or ""
    if getattr(pyodbc, "SQLWCHAR_SIZE", 2) == 4 and state.startswith("IM"):
        return _IODBC_HINT.format(state=state)
    return None


def _odbc_value(value: str) -> str:
    """Brace-quote an ODBC attribute value only when it needs it.

    Values with ``;``, braces or edge whitespace would end the attribute early,
    so they are quoted with ``}`` doubled. Plain values are left bare: some
    drivers (Virtuoso's included) reject braces on attributes they parse by
    hand.
    """
    if value == "" or any(c in value for c in ";{}") or value != value.strip():
        return "{" + value.replace("}", "}}") + "}"
    return value


def validate_attribute_name(name: str) -> None:
    """Refuse an attribute keyword that is malformed, secret-bearing or unsafe.

    Raises ValueError. Used both when a connection is saved and when its URL is
    parsed, so a hand-written ``odbc://`` URL is held to the same rules.
    """
    if name != name.strip() or not _ATTRIBUTE_NAME.fullmatch(name):
        raise ValueError(
            f"ODBC attribute name {name!r} is not valid: use letters, digits, "
            "'_', '.', '-' and inner spaces only"
        )
    if name.lower() in _DRIVER_MANAGER_PARAMS:
        raise ValueError(f"ODBC attribute {name!r} is not allowed")
    if _SECRET_ATTRIBUTE.search(name):
        raise ValueError(
            f"ODBC attribute {name!r} looks like a credential. Attributes are "
            "stored and returned in plain text; put the password in 'password' "
            "and configure other secrets in the DSN"
        )


def _env_list(name: str, separators: str = ",") -> list[str]:
    raw = os.environ.get(name, "")
    for separator in separators[1:]:
        raw = raw.replace(separator, separators[0])
    return [item.strip() for item in raw.split(separators[0]) if item.strip()]


def check_native_selector(settings: Mapping[str, Any]) -> None:
    """Refuse a ``driver=`` or ``filedsn=`` the deployment has not approved.

    Both driver managers accept a filesystem path as ``Driver=`` and load it as
    a shared library, and a File DSN can name any driver, so these selectors
    are approved by deployment settings, not by whoever saves a connection:

    * ``driver=`` must be a driver *name* listed in ``ODBC_ALLOWED_DRIVERS``
      (comma-separated, compared ignoring case), never a path;
    * ``filedsn=`` must be an absolute path inside a directory listed in
      ``ODBC_FILEDSN_DIRS`` (separated by ``,`` or the OS path separator).

    ``dsn=`` is always allowed: the DSN is defined by the operator in odbc.ini.
    Raises ValueError.
    """
    driver = str(settings.get("driver") or "").strip()
    filedsn = str(settings.get("filedsn") or "").strip()
    if driver:
        listed = _env_list(ALLOWED_DRIVERS_ENV)
        is_path = any(c in driver for c in "/\\") or driver.lower().endswith(
            (".so", ".dylib", ".dll")
        )
        # The operator's list is checked first: whatever it names, path or
        # not, is the deployment's decision. Case is ignored only for driver
        # names: on a case-sensitive filesystem a path differing in case is
        # another file, so a path must match a listed entry exactly.
        if driver in listed or (
            not is_path and driver.casefold() in {n.casefold() for n in listed}
        ):
            pass
        elif is_path:
            raise ValueError(
                "ODBC 'driver' must be a driver name from odbcinst.ini, not a path"
            )
        else:
            raise ValueError(
                f"ODBC driver {driver!r} is not approved for DSN-less connections. "
                f"The deployment lists approved drivers in {ALLOWED_DRIVERS_ENV}; "
                "otherwise use a DSN"
            )
    if filedsn:
        roots = [
            os.path.realpath(d) for d in _env_list(FILEDSN_DIRS_ENV, "," + os.pathsep)
        ]
        if not os.path.isabs(filedsn):
            raise ValueError("ODBC 'filedsn' must be an absolute path")
        target = os.path.realpath(filedsn)
        if not any(_is_within(root, target) for root in roots):
            raise ValueError(
                f"ODBC File DSN {filedsn!r} is outside the directories approved "
                f"in {FILEDSN_DIRS_ENV}; otherwise use a DSN"
            )


def _is_within(root: str, target: str) -> bool:
    """Whether *target* is *root* or below it; False when they cannot be compared.

    ``os.path.commonpath`` raises ValueError for paths on different drives or
    for a mix of absolute and relative paths; neither is inside the root.
    """
    try:
        return os.path.commonpath([root, target]) == root
    except ValueError:
        return False


def check_dsn_attributes(settings: Mapping[str, Any]) -> None:
    """Refuse attributes on a DSN connection that the deployment has not allowed.

    A ``dsn=`` or ``filedsn=`` connection uses the DSN's settings, credentials
    included, and any attribute given alongside overrides the DSN's own value:
    ``Server=`` would send the DSN's stored password to another host. So such a
    connection may only add the attributes listed in ``ODBC_DSN_ATTRIBUTES``
    (comma-separated, case ignored); with it unset, none. ``driver=``
    connections are not limited: they carry their own endpoint and credentials.
    Raises ValueError.
    """
    if not (settings.get("dsn") or settings.get("filedsn")):
        return
    allowed = {name.casefold() for name in _env_list(DSN_ATTRIBUTES_ENV)}
    refused = [
        name
        for name, _ in settings.get("attributes") or []
        if name.casefold() not in allowed
    ]
    if refused:
        raise ValueError(
            "ODBC attribute(s) "
            + ", ".join(repr(name) for name in refused)
            + " would override the DSN's own settings, which may send its stored "
            f"credentials elsewhere. The deployment lists attributes a DSN may be "
            f"given in {DSN_ATTRIBUTES_ENV}"
        )


def check_connection_policy(settings: Mapping[str, Any]) -> None:
    """Every deployment-controlled check on parsed settings; raises ValueError."""
    check_native_selector(settings)
    check_dsn_attributes(settings)


def validate_connection_string(connection_string: str) -> None:
    """Parse an ``odbc://`` URL and apply the deployment's policy to it.

    Used when a connection is saved, so a refused connection never reaches the
    catalog; the connector applies the same checks again before connecting.
    """
    check_connection_policy(_parse_connection_string(connection_string))


def _flag(reserved: Mapping[str, str], name: str, *, default: bool) -> bool:
    """A true/false setting; its default when absent, ValueError when empty or misspelled.

    ``autocommit=flase`` must not quietly turn autocommit on, so a value that is
    not one of the recognised spellings is refused rather than read as false.
    """
    if name not in reserved:
        return default
    raw = reserved[name].strip()
    if not raw:
        # Given but empty (``autocommit=``): not the same as leaving it out.
        raise ValueError(f"ODBC {name} must be true or false, not empty")
    word = raw.lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    raise ValueError(
        f"ODBC {name} must be true or false (also 1/0, yes/no, on/off), not {raw!r}"
    )


def _parse_connection_string(connection_string: str) -> dict[str, Any]:
    """Split an ``odbc://`` URL into settings. Raises ValueError when unusable."""
    parsed = urlparse(connection_string)
    if parsed.scheme.split("+", 1)[0].lower() != "odbc":
        raise ValueError(f"Not an odbc:// connection string: {parsed.scheme!r}")

    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    reserved: dict[str, str] = {}
    attributes: list[tuple[str, str]] = []
    for name, value in pairs:
        lowered = name.lower()
        if lowered in _FORBIDDEN_PARAMS:
            raise ValueError(
                f"Put the ODBC {name} in the URL's userinfo (odbc://user:password@...), "
                "not the query string"
            )
        if lowered in _RESERVED_PARAMS:
            # One value each: keeping the first of two would let a free-form
            # attribute override a field the form sets, such as the name the
            # connection is routed by.
            if lowered in reserved:
                raise ValueError(f"ODBC parameter {name!r} is given more than once")
            reserved[lowered] = value
        else:
            validate_attribute_name(name)
            # Drivers differ on which of two values they take (Microsoft's
            # use the first): a repeated Server= is ambiguous, and an edit that
            # reorders the two could retarget a connection unnoticed.
            if any(seen.lower() == lowered for seen, _ in attributes):
                raise ValueError(f"ODBC attribute {name!r} is given more than once")
            attributes.append((name, value))

    dsn = reserved.get("dsn", "").strip()
    filedsn = reserved.get("filedsn", "").strip()
    driver = reserved.get("driver", "").strip()
    named = sum(1 for value in (dsn, filedsn, driver) if value)
    if named == 0:
        raise ValueError("An odbc:// connection needs one of dsn=, filedsn= or driver=")
    if named > 1:
        raise ValueError(
            "Give only one of dsn=, filedsn= or driver= for an odbc:// connection"
        )

    raw_timeout = reserved.get("login_timeout", "").strip()
    try:
        login_timeout = int(raw_timeout) if raw_timeout else DEFAULT_LOGIN_TIMEOUT_S
    except ValueError:
        login_timeout = -1
    if login_timeout < 0:
        raise ValueError(
            f"ODBC login_timeout must be a non-negative whole number of seconds, "
            f"not {raw_timeout!r} (0 means no limit)"
        )
    dialect = reserved.get("dialect", "").strip().lower()
    if dialect:
        # Refused here rather than when text-to-SQL first parses with it: a
        # typo such as "postgresql" would otherwise pass the connection test.
        try:
            Dialect.get_or_raise(dialect)
        except ValueError as exc:
            raise ValueError(f"ODBC dialect: {exc}") from None
    # Empty when not given: the connector then chooses (see _setup).
    decimal_mode = reserved.get("decimal_mode", "").strip().lower()
    if decimal_mode and decimal_mode not in _DECIMAL_MODES:
        raise ValueError(
            f"ODBC decimal_mode {decimal_mode!r} is not one of "
            + ", ".join(sorted(_DECIMAL_MODES))
        )
    return {
        "dsn": dsn,
        "filedsn": filedsn,
        "driver": driver,
        "catalog": reserved.get("catalog", "").strip(),
        "user": unquote(parsed.username) if parsed.username else "",
        "password": unquote(parsed.password) if parsed.password else "",
        "attributes": attributes,
        "dialect": dialect,
        "metadata_database": reserved.get("metadata_database", "").strip(),
        "login_timeout": login_timeout,
        "readonly": _flag(reserved, "readonly", default=False),
        "autocommit": _flag(reserved, "autocommit", default=True),
        "decimal_mode": decimal_mode,
    }


def _odbc_connection_string(settings: dict[str, Any]) -> str:
    """Build the driver connection string; credentials only on the driver path."""
    parts = []
    if settings["dsn"]:
        parts.append(f"DSN={_odbc_value(settings['dsn'])}")
    elif settings["filedsn"]:
        parts.append(f"FILEDSN={_odbc_value(settings['filedsn'])}")
    else:
        parts.append(f"Driver={_odbc_value(settings['driver'])}")
    for name, value in settings["attributes"]:
        parts.append(f"{name}={_odbc_value(value)}")
    if settings["user"]:
        parts.append(f"UID={_odbc_value(settings['user'])}")
    if settings["password"]:
        parts.append(f"PWD={_odbc_value(settings['password'])}")
    return ";".join(parts)


def _sqlstate(error: BaseException) -> str | None:
    """pyodbc puts the SQLSTATE first in ``args``."""
    args = getattr(error, "args", ())
    return args[0] if args and isinstance(args[0], str) else None


def _dialect_for(dbms_name: str) -> str:
    lowered = dbms_name.lower()
    for needle, dialect in _DBMS_DIALECTS:
        if needle in lowered:
            return dialect
    return _DEFAULT_DIALECT


def _nullable(code: Any) -> bool | None:
    """Map ``SQL_NULLABLE`` / ``SQL_NO_NULLS`` / ``SQL_NULLABLE_UNKNOWN`` to a bool."""
    if code is None:
        return None
    if code == _SQL_NO_NULLS:
        return False
    if code == _SQL_NULLABLE:
        return True
    return None


def _text(value: Any) -> Any:
    """A catalog identifier as the engine names it, less CHAR padding.

    Some drivers (Informix's among them) return owner and table names from
    fixed-width ``CHAR`` catalog columns, padded with trailing blanks; left
    in, a key's table would not match its table row. Only trailing spaces,
    the padding character, are removed: names that differ by leading
    whitespace, or by trailing tabs or other characters, stay distinct.
    """
    return value.rstrip(" ") if isinstance(value, str) else value


def _label(value: Any) -> Any:
    """A free-text label such as a type name: surrounding blanks removed."""
    return value.strip() if isinstance(value, str) else value


def _frame(description: Any, rows: list[Any]) -> pd.DataFrame:
    """Build a DataFrame from a cursor result without losing integer precision.

    pandas turns an integer column holding a NULL into float64, which rounds ids
    above 2**53 and shows the NULL as NaN, so those columns stay ``object``.
    """
    if not description:
        return pd.DataFrame()
    columns = [column[0] for column in description]
    data = [tuple(row) for row in rows]
    frame = pd.DataFrame(data, columns=columns)
    for position, column in enumerate(description):
        if column[1] is int and frame.dtypes.iloc[position] == "float64":
            frame.isetitem(
                position,
                pd.Series([row[position] for row in data], dtype=object),
            )
    return frame


class ODBCDatabase(SQLDatabase):
    """Concrete :class:`SQLDatabase` backed by ``pyodbc``.

    Parameters
    ----------
    connection_string:
        An ``odbc://`` URL; see the module docstring.
    """

    supports_statement_timeout = True
    # SQL_ATTR_ACCESS_MODE is advisory: many drivers accept and ignore it, so
    # an engine-level refusal of writes cannot be promised.
    supports_read_only = False
    # Long-object types a driver would read in full while profiling samples
    # rows. Names are the DBMS-reported TYPE_NAME, upper case, without length.
    unsampled_column_types = frozenset(
        {
            "LONG VARCHAR",
            "LONG NVARCHAR",
            "LONG VARBINARY",
            "CLOB",
            "NCLOB",
            "BLOB",
        }
    )

    def __init__(
        self, connection_string: str, schemas: list[str] | None = None
    ) -> None:
        settings = _parse_connection_string(connection_string)
        # Before anything native runs: this is the path every consumer takes
        # (the connection test, the chat workers and ingestion alike).
        check_connection_policy(settings)
        pyodbc = _import_pyodbc()
        self._pyodbc = pyodbc
        self._settings = settings
        # pyodbc connections are not thread-safe (DB API threadsafety 1), and
        # profiling runs tables in parallel, so one lock serialises statements.
        self._lock = threading.RLock()
        try:
            self.conn = pyodbc.connect(
                _odbc_connection_string(settings),
                autocommit=settings["autocommit"],
                readonly=settings["readonly"],
                timeout=settings["login_timeout"],
            )
        except pyodbc.Error as exc:
            hint = _iodbc_hint(pyodbc, exc)
            if hint is None:
                raise
            raise ODBCConfigurationError(hint) from exc
        # Anything below can still fail; the connection must not outlive it.
        try:
            self._setup(settings, schemas)
        except BaseException:
            try:
                self.conn.close()
            except Exception:  # noqa: BLE001 - the setup error is the one to raise
                logger.debug("ODBC close after a failed setup also failed")
            raise

    def _setup(self, settings: dict[str, Any], schemas: list[str] | None) -> None:
        """Read what the driver reports and fix this connection's scope."""
        self._set_decimal_mode(settings["decimal_mode"] or DEFAULT_DECIMAL_MODE)
        # Whether the driver takes SQL_ATTR_QUERY_TIMEOUT; found out on the
        # first timed statement (see execute).
        self._query_timeout_attr = True
        self._dbms_name = str(self._getinfo(_SQL_DBMS_NAME) or "")
        self._dbms_version = str(self._getinfo(_SQL_DBMS_VER) or "")
        if not settings["decimal_mode"]:
            self._use_locale_decimals_if_exact()
        # None: the lookup failed, so the standard double quote. A blank is the
        # driver saying it has no quoted identifiers (see _quote_name).
        quote = self._getinfo(_SQL_IDENTIFIER_QUOTE_CHAR)
        self._quote = '"' if quote is None else str(quote).strip()
        self._catalog_separator = str(self._getinfo(_SQL_CATALOG_NAME_SEPARATOR) or ".")
        self._catalog_at_end = self._getinfo(_SQL_CATALOG_LOCATION) == _SQL_CL_END
        # Escapes '_' and '%' in pattern arguments to catalog functions; empty
        # when the driver has none (see _pattern).
        self._search_escape = str(self._getinfo(_SQL_SEARCH_PATTERN_ESCAPE) or "")
        self._dialect = settings["dialect"] or _dialect_for(self._dbms_name)
        if not settings["dialect"] and (
            self._dialect == _DEFAULT_DIALECT
            or any(n in self._dbms_name.lower() for n in _APPROXIMATE_DIALECT_DBMS)
        ):
            self.text_cast_type = self._varchar_type_name() or self.text_cast_type
        # The catalog this connection covers: the one asked for, else the one the
        # DSN or driver binds. Every catalog call below is scoped to it, because
        # an unscoped SQLTables returns only the bound catalog's objects and
        # would silently hide the rest of a multi-catalog engine.
        self._bound_catalog = str(self._getinfo(_SQL_DATABASE_NAME) or "")
        # The driver's catalogs, read once here (_listed_spelling and
        # _default_catalog use them). Names that differ only by case mean the
        # engine tells them apart, so catalogs are then compared exactly.
        self._listed_catalogs = list(dict.fromkeys(self._catalog_names()))
        self._catalog_case_sensitive = len(
            {name.casefold() for name in self._listed_catalogs}
        ) < len(self._listed_catalogs)
        self._catalog = (
            self._listed_spelling(settings["catalog"])
            if settings["catalog"]
            else self._default_catalog()
        )
        usage = self._getinfo(_SQL_CATALOG_USAGE)
        self._catalog_in_names = bool(
            self._catalog and isinstance(usage, int) and usage & _SQL_CU_DML_STATEMENTS
        )
        if self._catalog and not self._same_catalog(self._catalog, self._bound_catalog):
            if not self._switch_catalog() and settings["catalog"]:
                # Catalog functions may then answer for the bound catalog, not
                # this one: Virtuoso's SQLForeignKeys returns nothing for a table
                # outside the current catalog, and ingestion would take that as
                # "no keys" and clear the stored ones. Without catalog names in
                # DML, bare names would resolve in the bound catalog too.
                raise ValueError(
                    f"The ODBC driver cannot work in catalog {self._catalog!r}: it "
                    "refuses to make it the current catalog. Use a DSN bound to "
                    "that catalog instead"
                )
        # Engines without schemas (MySQL, for one) report SQL_SCHEMA_USAGE 0
        # and a NULL TABLE_SCHEM. Their tables are shown under the catalog's
        # name, which is a display value only: it is never sent back as a
        # schema (see _table_rows and qualify). Unknown usage means schemas.
        schema_usage = self._getinfo(_SQL_SCHEMA_USAGE)
        self._has_schemas = not (isinstance(schema_usage, int) and schema_usage == 0)
        # Whether schema.table may be written in statements: the DML bit, or
        # unknown usage (assume the standard form).
        self._schema_in_names = not isinstance(schema_usage, int) or bool(
            schema_usage & _SQL_SU_DML_STATEMENTS
        )
        # (shown schema, table), exactly as listed, of tables with a NULL
        # TABLE_SCHEM: their shown schema is the catalog's name, not a schema.
        self._standin_tables: set[tuple[str, str]] = set()
        # scoped -> (when listed, rows) of the last SQLTables call for that
        # scope (the allowlisted schemas, or everything); see _tables_listing.
        self._tables_cache: dict[bool, tuple[float, list[Any]]] = {}
        self._schema_filter = (
            {name.strip().casefold() for name in schemas if name.strip()} or None
            if schemas
            else None
        )
        # A catalog picked from the driver's list (SQLite's "main") names
        # nothing in particular, so it gives way to the DSN's name.
        named_catalog = (
            self._catalog
            if settings["catalog"] or self._catalog == self._bound_catalog
            else ""
        )
        self._database_name = (
            settings["metadata_database"]
            or named_catalog
            or settings["dsn"]
            or self._catalog
            or "odbc"
        )
        logger.debug(
            "ODBC connected (dbms=%r %s, dialect=%s, database=%r).",
            self._dbms_name,
            self._dbms_version,
            self._dialect,
            self._database_name,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def dialect(self) -> str:
        """The sqlglot dialect: the ``dialect=`` override, else inferred from the DBMS.

        Read off the class by ``test_registry_dialects`` without an instance, so
        it falls back to the default when there is no connection.
        """
        return getattr(self, "_dialect", _DEFAULT_DIALECT)

    @property
    def database_name(self) -> str:
        return self._database_name

    @property
    def dbms_name(self) -> str:
        """``SQL_DBMS_NAME`` as the driver reports it (e.g. ``OpenLink Virtuoso``)."""
        return self._dbms_name

    def _set_decimal_mode(self, mode: str) -> None:
        """Apply ``decimal_mode``; refuse a pyodbc that can only read binary.

        pyodbc 5.5 added ``Connection.decimal_mode``. 5.4 reads every DECIMAL
        and NUMERIC through ``SQL_NUMERIC_STRUCT`` with no way to change it,
        which on drivers that fill the struct wrongly (Virtuoso 08.03.3321)
        returns wrong numbers without an error, so it is refused. Before 5.4
        pyodbc read decimals as text, which is this connector's default.
        """
        if hasattr(self.conn, "decimal_mode"):
            self.conn.decimal_mode = mode
            return
        version = str(getattr(self._pyodbc, "version", ""))
        numbers = tuple(int(p) for p in re.findall(r"\d+", version)[:2])
        if numbers >= (5, 4) or mode != DEFAULT_DECIMAL_MODE:
            raise ODBCConfigurationError(
                f"pyodbc {version or '(unknown version)'} cannot read DECIMAL and "
                f"NUMERIC values as {mode!r}. Install pyodbc 5.5 or later, as the "
                "connector's 'odbc' extra requires"
            )

    def _use_locale_decimals_if_exact(self) -> None:
        """Read decimals as ``locale`` on an engine that needs it, if it is safe.

        Only for the engines in ``_DECIMAL_CHECK_SQL``, and only when a known
        value comes back exactly. Otherwise ``text`` stays: it raises on a value
        with a currency symbol, which is better than a wrong amount.
        """
        name = self._dbms_name.lower()
        sql = next((q for n, q in _DECIMAL_CHECK_SQL.items() if n in name), None)
        if sql is None or not hasattr(self.conn, "decimal_mode"):
            return
        self.conn.decimal_mode = "locale"
        exact = False
        with self._lock:
            cursor = self.conn.cursor()
            try:
                row = cursor.execute(sql).fetchone()
                exact = row is not None and all(v == _DECIMAL_CHECK_VALUE for v in row)
            except (self._pyodbc.Error, ArithmeticError) as exc:
                logger.debug("ODBC decimal check failed (%s)", type(exc).__name__)
                self._end_failed_transaction()
            finally:
                cursor.close()
        if not exact:
            self.conn.decimal_mode = DEFAULT_DECIMAL_MODE
            logger.warning(
                "ODBC: %s does not return money amounts in a format that can be "
                "read safely, so queries on MONEY columns will fail",
                self._dbms_name.strip(),
            )

    def _listed_spelling(self, catalog: str) -> str:
        """*catalog* as the driver spells it in its catalog list, if listed.

        The name is matched against the list ignoring case, but quoted in SQL as
        given, and quoted names are case-sensitive on most engines: ``demo``
        must become the listed ``Demo``. An exact match wins: a driver may list
        catalogs that differ only by case, and ``demo`` must not land on ``Demo``
        when ``demo`` exists. Several matches and no exact one are refused
        (ValueError) rather than guessed, and so is a name the list does not
        have: some drivers (Virtuoso's) switch to any name without complaint.
        A driver that lists nothing keeps the name as typed.
        """
        listed = self._listed_catalogs
        if catalog in listed:
            return catalog
        matches = [name for name in listed if name.casefold() == catalog.casefold()]
        if len(matches) > 1:
            raise ValueError(
                f"ODBC catalog {catalog!r} matches several catalogs that differ only "
                "by case ("
                + ", ".join(sorted(matches))
                + "). Give its exact spelling in catalog="
            )
        if not matches and listed:
            raise ValueError(
                f"Catalog {catalog!r} was not found. Available: "
                + ", ".join(sorted(listed, key=str.casefold))
            )
        return matches[0] if matches else catalog

    def _default_catalog(self) -> str:
        """The catalog to cover when ``catalog=`` is not given.

        Normally the bound one (``SQL_DATABASE_NAME``). But that is not always
        a catalog name: the SQLite driver reports the database file's path
        while listing only ``main``, and filtering catalog calls by the path
        finds no tables at all; other drivers report no name. So the driver's
        catalog list decides:

        * nothing is listed (the driver has no catalogs, or cannot say): the
          bound name, as given, or none;
        * the bound name is listed: the bound name;
        * one other catalog is listed: that one, the only catalog there is;
        * several are listed, none of them the bound name: refused, since
          guessing would ingest the wrong catalog, or several merged into one.

        A connection always covers one named catalog when the driver has any:
        unscoped calls could return rows from several catalogs, and names
        qualified without one would resolve against whichever is current.
        Raises ValueError.
        """
        bound = self._bound_catalog
        listed = self._listed_catalogs
        if not listed:
            return bound
        if bound and any(self._same_catalog(bound, name) for name in listed):
            return bound
        if len(listed) == 1:
            logger.debug(
                "ODBC SQL_DATABASE_NAME %r is not a listed catalog; covering %r, "
                "the only one listed",
                bound,
                listed[0],
            )
            return listed[0]
        reported = (
            f"reports {bound!r} as its database, which is not one of its catalogs"
            if bound
            else "reports no current database"
        )
        raise ValueError(
            f"The ODBC driver {reported} ("
            + ", ".join(sorted(listed, key=str.casefold))
            + "). Name the catalog this connection covers with catalog=."
        )

    def _switch_catalog(self) -> bool:
        """Make the covered catalog the session's current one; whether it took.

        Some drivers resolve catalog functions relative to the current catalog:
        Virtuoso's ``SQLForeignKeys`` returns nothing for a table outside it, even
        when asked for that table by catalog name. The standard attribute also
        makes bare names resolve there. A refusal is logged and returned, and
        :meth:`_setup` then refuses a catalog given with ``catalog=``; one it
        chose itself (the only catalog listed, as SQLite's ``main``) names the
        bound database. A catalog that does not exist is reported by
        :meth:`get_schemas`.
        """
        try:
            self.conn.set_attr(_SQL_ATTR_CURRENT_CATALOG, self._catalog)
            return True
        # TypeError: a pyodbc before 5.4 takes only integer attribute values.
        # The ``odbc`` extra requires 5.5, but a deployment may pin its own.
        except (self._pyodbc.Error, TypeError) as exc:
            logger.debug(
                "ODBC driver refused current catalog %r (%s)",
                self._catalog,
                _sqlstate(exc),
            )
            return False

    def _getinfo(self, key: int) -> Any:
        try:
            return self.conn.getinfo(key)
        except self._pyodbc.Error as exc:
            # An unsupported info type is not fatal: the caller falls back to a
            # default, and the log says which value was not read and why.
            logger.debug(
                "ODBC SQLGetInfo(%d) unavailable (%s); using the default",
                key,
                _sqlstate(exc),
            )
            return None

    def _varchar_type_name(self) -> str | None:
        """The engine's own name for VARCHAR, from ``SQLGetTypeInfo``."""
        with self._lock:
            cursor = self.conn.cursor()
            try:
                cursor.getTypeInfo(self._pyodbc.SQL_VARCHAR)
                row = cursor.fetchone()
            except self._pyodbc.Error:
                return None
            finally:
                cursor.close()
        return str(row[0]).upper() if row and row[0] else None

    @classmethod
    def ingest_scope_terms(
        cls, connection: Mapping[str, Any], schemas: list[str]
    ) -> list[str]:
        """The catalog decides what is ingested, so changing it re-ingests.

        No term without a ``catalog``: the driver's default catalog is then the
        scope, and going from one to none still changes the terms.
        """
        catalog = str(connection.get("catalog") or "").strip()
        return [f"catalog={catalog}"] if catalog else []

    def _quote_name(self, name: str) -> str:
        """*name* quoted with the driver's quote character.

        A driver that reports a blank ``SQL_IDENTIFIER_QUOTE_CHAR`` has no quoted
        identifiers: names go bare, and one that would need quoting is refused
        rather than sent in a form the driver cannot parse.
        """
        q = self._quote
        if not q:
            if _BARE_IDENTIFIER.fullmatch(name):
                return name
            raise ValueError(
                f"ODBC name {name!r} needs quoting, which this driver does not support"
            )
        return f"{q}{name.replace(q, q + q)}{q}"

    def qualify(self, schema: Optional[str], table: str) -> str:
        """Quote with the driver's own identifier quote character.

        Where the engine allows a catalog in DML (``SQL_CATALOG_USAGE``), the
        covered catalog is added, whether or not the table has a schema: a bare
        name would resolve against the session's current catalog, so a
        connection to any other catalog would profile the wrong tables. How it
        is added is the driver's: ``SQL_CATALOG_NAME_SEPARATOR`` and
        ``SQL_CATALOG_LOCATION`` give ``catalog.schema.table`` on most engines,
        ``catalog:schema.table`` on Informix and ``schema.table@catalog`` where
        the catalog is an Oracle database link.
        """
        if not schema or not self._schema_in_names or self._is_standin(schema, table):
            # No schema, or none allowed in statements: the catalog name shown
            # in its place is not one.
            parts = [table]
        else:
            parts = [schema, table]
        name = ".".join(self._quote_name(part) for part in parts)
        return self._with_catalog(name) if self._catalog_in_names else name

    def _with_catalog(self, name: str) -> str:
        """*name* (quoted) qualified by the covered catalog, as the driver says."""
        catalog = self._quote_name(self._catalog)
        separator = self._catalog_separator
        if self._catalog_at_end:
            return f"{name}{separator}{catalog}"
        return f"{catalog}{separator}{name}"

    def _is_standin(self, schema: str, table: str) -> bool:
        """Whether *schema* is the catalog's name shown for *table*, which has none.

        Decided per table, and by the exact names listed: a catalog can hold both
        tables without a schema and a real schema of the same name, and on an
        engine that tells case apart ``Tax`` and ``tax`` are different tables. The
        clash check in :meth:`_table_rows` uses the same identity.
        """
        if (schema, table) in self._standin_tables:
            return True
        return (
            not self._has_schemas
            and bool(self._catalog)
            and schema.casefold() == self._catalog.casefold()
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(
        self,
        sql: str,
        parameters: Optional[list] = None,
        *,
        timeout_s: float | None = None,
    ) -> pd.DataFrame:
        """Execute a statement and return a DataFrame.

        Parameters
        ----------
        sql:
            SQL to execute.
        parameters:
            Optional positional parameters (``?`` markers).
        timeout_s:
            Stop the statement after this many seconds and raise
            :class:`StatementTimeout`. Applied as ``SQL_ATTR_QUERY_TIMEOUT``,
            whole seconds, rounded up. A driver that refuses that attribute
            (the OpenLink UDA PostgreSQL agent answers ``IM001``) gets the
            statement cancelled (``SQLCancel``) from a timer instead.
        """
        logger.debug("ODBC executing (→ DataFrame): %s", sql[:200])
        with self._lock:
            started = time.monotonic()
            previous = self.conn.timeout
            cursor = None
            attr_set = False
            timer: threading.Timer | None = None
            cancelled = threading.Event()
            try:
                # Inside the try: pyodbc applies the timeout when it creates
                # the cursor, and a driver that rejects it makes cursor()
                # raise; the finally must still restore the previous value.
                if timeout_s is not None and self._query_timeout_attr:
                    try:
                        self.conn.timeout = max(1, math.ceil(timeout_s))
                        attr_set = True
                    except self._pyodbc.Error as exc:
                        # A lost link is not a refused attribute: report it,
                        # rather than time this and later statements by cancel.
                        if _is_link_lost(exc):
                            raise
                        self._refuse_query_timeout(exc)
                try:
                    cursor = self.conn.cursor()
                except self._pyodbc.Error as exc:
                    # pyodbc applies the timeout to each new cursor, so a driver
                    # may accept the connection attribute and refuse it only
                    # here: undo it and fall back, as for a refused setter.
                    if not attr_set or _sqlstate(exc) not in _UNSUPPORTED_SQLSTATES:
                        raise
                    self.conn.timeout = previous
                    attr_set = False
                    self._refuse_query_timeout(exc)
                    cursor = self.conn.cursor()
                if timeout_s is not None and not attr_set:
                    timer = threading.Timer(
                        timeout_s, self._cancel, args=(cursor, cancelled)
                    )
                    timer.daemon = True
                    timer.start()
                if parameters:
                    cursor.execute(sql, parameters)
                else:
                    cursor.execute(sql)
                if cursor.description is None:
                    return pd.DataFrame()
                return _frame(cursor.description, cursor.fetchall())
            except self._pyodbc.Error as exc:
                # SQLCancel may still be running on the timer's thread; the
                # rollback must not overlap it.
                self._stop_timer(timer)
                self._end_failed_transaction()
                state = _sqlstate(exc) or ""
                # A lost connection is reported as one, even after the timer
                # fired. Otherwise a cancelled statement fails with whatever the
                # driver reports for it (HY008, or HY010 from the UDA agent), so
                # the timer's own record decides, not only the SQLSTATE.
                lost = _is_link_lost(exc)
                if (
                    timeout_s is not None
                    and not lost
                    and (cancelled.is_set() or state in _TIMEOUT_SQLSTATES)
                ):
                    raise StatementTimeout.since(timeout_s, started) from exc
                raise
            finally:
                # A timer already inside SQLCancel must finish before the
                # cursor is closed under it.
                self._stop_timer(timer)
                # Restored first: if close() raised, later statements on this
                # shared connection would otherwise inherit the short limit.
                try:
                    if attr_set:
                        self.conn.timeout = previous
                finally:
                    if cursor is not None:
                        cursor.close()

    def _refuse_query_timeout(self, exc: BaseException) -> None:
        """Note that the driver refuses SQL_ATTR_QUERY_TIMEOUT; time out by cancel."""
        self._query_timeout_attr = False
        logger.debug(
            "ODBC driver refused SQL_ATTR_QUERY_TIMEOUT (%s); timing statements "
            "out with SQLCancel instead",
            _sqlstate(exc),
        )

    @staticmethod
    def _stop_timer(timer: threading.Timer | None) -> None:
        """Disarm *timer*, and wait for a ``SQLCancel`` it has already begun."""
        if timer is not None:
            timer.cancel()
            timer.join()

    def _cancel(self, cursor: Any, cancelled: threading.Event) -> None:
        """The timer's end of a statement timeout: ``SQLCancel`` on *cursor*."""
        cancelled.set()
        try:
            cursor.cancel()
        except self._pyodbc.Error as exc:  # finished meanwhile, or no SQLCancel
            logger.debug("ODBC SQLCancel failed (%s)", _sqlstate(exc))

    # ------------------------------------------------------------------
    # Schema introspection, through the ODBC catalog functions
    # ------------------------------------------------------------------

    def _end_failed_transaction(self) -> None:
        """Roll back after a failed statement when autocommit is off.

        On strict engines (PostgreSQL, for one) a failed statement aborts the
        open transaction, and every later statement on this shared connection
        would fail with it until a rollback. The connector only reads, so
        nothing is lost. A rollback that fails too (the connection is gone) is
        left to the original error.
        """
        if self._settings["autocommit"]:
            return
        try:
            self.conn.rollback()
        except self._pyodbc.Error as exc:
            logger.debug(
                "ODBC rollback after a failed statement failed (%s)", _sqlstate(exc)
            )

    def _same_catalog(self, a: str, b: str) -> bool:
        """Whether two catalog names are one catalog on this engine.

        Case is ignored, as drivers may report a name in a different case than
        they list it, unless the driver lists catalogs that differ only by case:
        that engine tells them apart, so the names must match exactly.
        """
        if self._catalog_case_sensitive:
            return a == b
        return a.casefold() == b.casefold()

    def _in_scope(self, catalog: Any) -> bool:
        """Keep rows of the covered catalog, plus rows of drivers with no catalogs."""
        return (
            not catalog
            or not self._catalog
            or self._same_catalog(str(catalog), self._catalog)
        )

    def _pattern(self, value: str) -> str:
        """*value* as a search-pattern argument that matches only itself.

        ``_`` and ``%`` are wildcards in pattern arguments (``SQLTables``'
        catalog, schema and table; ``SQLColumns``' schema, table and column), so
        a catalog named ``stores_demo`` would also match ``storesXdemo``. They are
        escaped with ``SQL_SEARCH_PATTERN_ESCAPE``, the escape itself first. A
        driver without one gets the value as is; rows are filtered by name
        afterwards (``_in_scope``), so nothing outside the catalog is kept.
        Never used for ordinary arguments (``SQLColumns``' catalog,
        ``SQLPrimaryKeys``, ``SQLForeignKeys``), which take a name literally.
        """
        escape = self._search_escape
        if not escape:
            return value
        return (
            value.replace(escape, escape + escape)
            .replace("_", escape + "_")
            .replace("%", escape + "%")
        )

    def _catalog_args(self) -> dict[str, Any]:
        """The covered catalog as an ordinary (literal) argument.

        For ``SQLColumns`` and ``SQLPrimaryKeys``, whose catalog argument is not
        a pattern. ``SQLTables`` takes a pattern: see :meth:`_list_tables`.
        """
        return {"catalog": self._catalog} if self._catalog else {}

    def _schema_ok(self, schema: str) -> bool:
        """Whether *schema* is ingested: not a metadata schema, and allowlisted."""
        folded = schema.casefold()
        if folded in _SYSTEM_SCHEMAS:
            return False
        return self._schema_filter is None or folded in self._schema_filter

    @staticmethod
    def _table_type(raw: Any) -> str:
        lowered = str(raw or "").strip().lower()
        if "materialized" in lowered:
            return TableTypes.MATERIALIZED_VIEW
        if "view" in lowered:
            return TableTypes.VIEW
        return TableTypes.BASE_TABLE

    def _catalog_rows(
        self, function: str, *, probe: bool = False, **kwargs: Any
    ) -> list[Any]:
        """Run an ODBC catalog function.

        A function the driver does not support (an ``_UNSUPPORTED_SQLSTATES``
        error) yields no rows; any other error is raised, because an empty
        result would tell ingestion the source has no tables or keys and it
        would clear what it already knows. ``probe=True`` is for optional
        lookups whose failure only skips a check.
        """
        with self._lock:
            cursor = self.conn.cursor()
            try:
                return list(getattr(cursor, function)(**kwargs).fetchall())
            except self._pyodbc.Error as exc:
                self._end_failed_transaction()
                state = _sqlstate(exc)
                # A probe may fail quietly, but never because the connection
                # did: an empty answer would read as "no catalogs to check".
                if _is_connection_failure(exc) or (
                    not probe and state not in _UNSUPPORTED_SQLSTATES
                ):
                    raise
                logger.debug("ODBC %s unavailable (%s)", function, state)
                return []
            finally:
                cursor.close()

    def _tables_listing(
        self, *, refresh: bool = False, scoped: bool = True
    ) -> list[Any]:
        """The covered catalog's ``SQLTables`` rows, reused within one pass.

        Ingestion reads tables, columns, views and keys in turn, and each needs
        the table list: one ``SQLTables`` call serves them all. ``refresh``
        (what :meth:`get_tables` and :meth:`get_schemas` ask for) starts a new
        pass; a listing older than ``_TABLES_LISTING_TTL_S`` is read again
        anyway, so a long-lived connection never answers from an old one.

        ``scoped`` lists only the allowlisted schemas when there is an
        allowlist (see :meth:`_allowlisted_schema_names`); the schema picker
        asks for everything with ``scoped=False``. Each scope is cached apart.
        """
        with self._lock:
            cached = self._tables_cache.get(scoped)
            now = time.monotonic()
            if (
                not refresh
                and cached is not None
                and now - cached[0] < _TABLES_LISTING_TTL_S
            ):
                return cached[1]
            names = self._allowlisted_schema_names() if scoped else None
            if names is None:
                rows = self._list_tables()
            else:
                rows = [row for name in names for row in self._list_tables(name)]
            self._tables_cache[scoped] = (now, rows)
            return rows

    def _allowlisted_schema_names(self) -> list[str] | None:
        """The schemas to list, as the driver spells them, or None for all.

        With a schema allowlist, tables and columns are listed one allowlisted
        schema at a time rather than for the whole catalog and filtered
        afterwards. On an engine with a large dictionary the difference is
        large: through OpenLink UDA, Oracle's ``SQLTables`` for one schema
        took 0.2 s and for every schema did not finish in minutes.

        The allowlist is matched ignoring case, so the driver's own spelling is
        read from ``SQLTables(catalog="", schema="%", table="")``
        (``SQL_ALL_SCHEMAS``).

        None means list everything and filter afterwards. Ingestion removes what
        a listing leaves out, so one schema at a time is used only when it finds
        all that the full listing would. It is not used when:

        * there is no allowlist, or the engine has no schemas;
        * an allowlisted name is not among the schemas the driver lists: the list
          may be incomplete, or the name may be the one shown for tables without
          a schema, which is their catalog's;
        * an allowlisted name is a catalog's: tables without a schema are shown
          under it, and :meth:`_table_rows` must see them beside a real schema of
          that name to refuse the clash.
        """
        if not self._schema_filter or not self._has_schemas:
            return None
        rows = self._catalog_rows(
            "tables", probe=True, catalog="", schema="%", table=""
        )
        listed = {str(_text(row[1])) for row in rows if len(row) > 1 and _text(row[1])}
        names = sorted(n for n in listed if n.casefold() in self._schema_filter)
        if {n.casefold() for n in names} != self._schema_filter:
            return None
        catalogs = [self._catalog] if self._catalog else self._catalog_names()
        if any(c.casefold() in self._schema_filter for c in catalogs):
            return None
        return names

    def _list_tables(self, schema: str | None = None) -> list[Any]:
        """``SQLTables`` for the covered catalog, whose name is a pattern there.

        In ODBC 3 ``SQLTables``' catalog argument is a search pattern, so the
        name is escaped (:meth:`_pattern`). A driver that still takes it
        literally, as ODBC 2 did, would match nothing with the escaped name, so
        a name the escape changed is tried again as given when that finds no
        rows: ``_in_scope`` drops any other catalog's rows it may then match.
        """
        if schema is not None:
            return self._list_tables_in(schema)
        if not self._catalog:
            return self._catalog_rows("tables")
        escaped = self._pattern(self._catalog)
        rows = self._catalog_rows("tables", catalog=escaped)
        # Retried when nothing returned is the covered catalog's: a literal
        # driver may have matched another catalog spelt like the escaped name.
        if escaped != self._catalog and not any(self._in_scope(r[0]) for r in rows):
            logger.debug(
                "ODBC SQLTables found nothing for escaped catalog %r; "
                "trying it unescaped",
                escaped,
            )
            rows = self._catalog_rows("tables", catalog=self._catalog)
        return rows

    def _list_tables_in(self, schema: str) -> list[Any]:
        """``SQLTables`` for one schema of the covered catalog.

        Both are pattern arguments, so both are escaped; a driver that takes
        them literally is asked again with the names as given, as for the
        catalog alone (:meth:`_list_tables`).
        """
        catalog = {"catalog": self._pattern(self._catalog)} if self._catalog else {}
        escaped = self._pattern(schema)
        rows = self._catalog_rows("tables", schema=escaped, **catalog)
        literal = {"catalog": self._catalog} if self._catalog else {}
        if (catalog != literal or escaped != schema) and not any(
            self._in_scope(r[0]) and _text(r[1]) == schema for r in rows
        ):
            rows = self._catalog_rows("tables", schema=schema, **literal)
        return [r for r in rows if _text(r[1]) == schema]

    def _table_rows(
        self, *, allowlisted: bool = True, refresh: bool = False
    ) -> list[tuple[str, str, str, str | None]]:
        """(schema, table, type, physical schema) for every table and view.

        ``schema`` is the name shown in the catalog: the table's schema, or the
        catalog's name for a table with none. ``physical schema`` is what the
        driver reported, ``None`` for no schema, and is what is passed back to
        the driver; the stand-in name never is.

        With ``allowlisted=False`` the ``schemas`` allowlist is not applied, which
        is how :meth:`get_schemas` lists what could be chosen. ``refresh`` reads
        ``SQLTables`` again rather than reuse this pass's listing.
        """
        rows = []
        standins: set[tuple[str, str]] = set()
        # Shown (schema, table) of tables with and without a real schema: a
        # table listed with none and one in a schema named like its catalog
        # would otherwise share one identity.
        shown_real: set[tuple[str, str]] = set()
        shown_standin: set[tuple[str, str]] = set()
        for row in self._tables_listing(refresh=refresh, scoped=allowlisted):
            catalog, schema, name, raw_type = row[0], row[1], row[2], row[3]
            if not self._in_scope(catalog):
                continue
            if str(raw_type or "").upper() in (
                "SYSTEM TABLE",
                "SYSTEM VIEW",
                "SYNONYM",
            ):
                continue
            physical = _text(schema) or None
            schema_name = physical or _text(catalog) or ""
            if physical is None and schema_name:
                standins.add((schema_name, str(_text(name))))
            keep = (
                self._schema_ok(schema_name)
                if allowlisted
                else schema_name.casefold() not in _SYSTEM_SCHEMAS
            )
            if keep:
                rows.append((schema_name, _text(name), raw_type, physical))
                shown = shown_standin if physical is None else shown_real
                shown.add((schema_name, str(_text(name))))
        # Only what is ingested: the schema picker (allowlisted=False) lists
        # schema names and must still work, so the clash can be left out.
        clash = sorted(shown_real & shown_standin) if allowlisted else []
        if clash:
            schema_name, table = clash[0]
            raise ValueError(
                f"ODBC catalog {schema_name!r} lists {table!r} both without a schema "
                f"and in a schema named {schema_name!r}; the two cannot be told "
                "apart. Rename one of them, or leave the schema out with the schema "
                "allowlist, which skips both"
            )
        # Replaced, not added to: a table no longer listed leaves no trace.
        self._standin_tables = standins
        return sorted(rows, key=lambda r: (r[0], r[1]))

    def _catalog_names(self) -> list[str]:
        """Every catalog the driver offers (``SQL_ALL_CATALOGS``); empty if none."""
        return [
            str(row[0])
            for row in self._catalog_rows(
                "tables", probe=True, catalog="%", schema="", table=""
            )
            if row[0]
        ]

    def get_schemas(self) -> list[str]:
        """The covered catalog's schemas, for the schema picker and the connection test.

        Also confirms the catalog exists, so a mistyped ``catalog=`` fails here,
        while the operator is still looking at the form, instead of ingesting
        nothing. Metadata schemas such as ``INFORMATION_SCHEMA`` are left out.
        """
        if self._settings["catalog"]:
            known = self._catalog_names()
            if known and self._catalog.casefold() not in {c.casefold() for c in known}:
                raise ValueError(
                    f"Catalog {self._catalog!r} was not found. Available: "
                    + ", ".join(sorted(known, key=str.casefold))
                )
        return sorted(
            {
                schema
                for schema, _, _, _ in self._table_rows(allowlisted=False, refresh=True)
            },
            key=str.casefold,
        )

    def get_tables(self) -> pd.DataFrame:
        """Tables and views from ``SQLTables``."""
        rows = [
            (schema, name, self._table_type(raw))
            for schema, name, raw, _ in self._table_rows(refresh=True)
        ]
        return pd.DataFrame(rows, columns=_TABLE_COLUMNS)

    def get_columns(self) -> pd.DataFrame:
        """Columns from ``SQLColumns``, mapped by position.

        ``is_nullable`` is a boolean from ``NULLABLE`` (1 / 0), or ``None`` when
        the driver says unknown, which the catalog stores as NULL.
        """
        # SQLColumns also lists the columns of objects SQLTables is filtered of
        # (system tables, metadata schemas), and a column without a table row
        # has nowhere to attach, so only ingested tables' columns are kept.
        ingested = {(schema, name) for schema, name, _, _ in self._table_rows()}
        out = []
        for row in self._column_rows():
            # 0 cat, 1 schem, 2 table, 3 column, 5 type_name, 10 nullable, 16 ordinal
            if not self._in_scope(row[0]):
                continue
            if (_text(row[1]) or _text(row[0]) or "", _text(row[2])) not in ingested:
                continue
            type_name = row[5] if len(row) > 5 else None
            ordinal = row[16] if len(row) > 16 else None
            nullable = _nullable(row[10]) if len(row) > 10 else None
            out.append(
                (
                    _text(row[1]) or _text(row[0]) or "",
                    _text(row[2]),
                    _text(row[3]),
                    _label(type_name),
                    nullable,
                    ordinal,
                )
            )
        frame = pd.DataFrame(out, columns=_COLUMN_COLUMNS)
        if frame.empty:
            return frame
        # Table-by-table, then column order; the driver need not return sorted.
        frame["is_nullable"] = frame["is_nullable"].astype(object)
        return frame.sort_values(
            ["table_schema", "table_name", "ordinal_position"], kind="stable"
        ).reset_index(drop=True)

    def _column_rows(self) -> list[Any]:
        """``SQLColumns`` rows: per allowlisted schema when there is an allowlist.

        As for tables (:meth:`_allowlisted_schema_names`). The schema argument
        is a pattern and is escaped, with the literal name tried again when the
        escaped one finds nothing.
        """
        names = self._allowlisted_schema_names()
        if names is None:
            return self._catalog_rows("columns", **self._catalog_args())
        rows: list[Any] = []
        for name in names:
            escaped = self._pattern(name)
            found = self._catalog_rows(
                "columns", schema=escaped, **self._catalog_args()
            )
            if escaped != name and not any(_text(r[1]) == name for r in found):
                found = self._catalog_rows(
                    "columns", schema=name, **self._catalog_args()
                )
            rows.extend(r for r in found if _text(r[1]) == name)
        return rows

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """ODBC has no query-history call; always empty."""
        return pd.DataFrame(columns=["end_time", "query_text"])

    def get_views(self) -> pd.DataFrame:
        """Views from ``SQLTables``, with a definition when ``information_schema`` has one.

        ODBC has no catalog function for view text. Where the engine offers the
        SQL-standard ``information_schema.views`` it is read; otherwise every
        ``view_definition`` is ``None``.
        """
        # (shown schema, name, physical schema): information_schema reports the
        # physical schema, which for a table with none is not the stand-in name.
        views = [
            (schema, name, physical)
            for schema, name, raw, physical in self._table_rows()
            if self._table_type(raw) in (TableTypes.VIEW, TableTypes.MATERIALIZED_VIEW)
        ]
        definitions: dict[tuple[str, str], Any] = {}
        # A catalog-qualified information_schema covers that catalog; the bare
        # one covers only the session's current catalog on engines such as
        # Virtuoso, so it is the fallback and is filtered by table_catalog.
        queries = []
        if self._catalog_in_names:
            queries.append(
                "SELECT table_schema, table_name, view_definition FROM "
                + self._with_catalog("information_schema.views")
            )
        queries.append(
            "SELECT table_schema, table_name, view_definition, table_catalog "
            "FROM information_schema.views"
        )
        for query in queries:
            try:
                found = self.execute(query, timeout_s=_VIEW_TEXT_TIMEOUT_S)
            except StatementTimeout:
                # View text is optional, and a slower form will not be faster:
                # the views are kept, without text.
                logger.info(
                    "ODBC view text lookup took over %ss; views have no text",
                    _VIEW_TEXT_TIMEOUT_S,
                )
                break
            except self._pyodbc.Error as exc:
                # A lost connection or a timeout is not "no view text here".
                if _is_connection_failure(exc):
                    raise
                # Anything else means this engine has no such view (drivers
                # report that as 42S02, 37000 or a generic HY000), so the next
                # form is tried; the log says which form failed and why.
                logger.debug(
                    "ODBC view text unavailable from %r (%s)", query, _sqlstate(exc)
                )
                continue
            for row in found.itertuples(index=False, name=None):
                if len(row) > 3 and not self._in_scope(row[3]):
                    continue
                definitions[(_text(row[0]) or "", _text(row[1]))] = row[2]
            break
        else:
            logger.debug("information_schema.views unavailable; views have no text")

        def definition(shown: str, name: str, physical: str | None) -> Any:
            # Engines without schemas differ in what information_schema calls
            # one: MySQL reports the database (the stand-in shown here), others
            # NULL or ''. Try the physical schema, then the shown one.
            found = definitions.get((physical or "", name))
            return found if found is not None else definitions.get((shown, name))

        return pd.DataFrame(
            [(s, n, definition(s, n, p)) for s, n, p in views], columns=_VIEW_COLUMNS
        )

    def _base_tables(self) -> list[tuple[str, str, str | None]]:
        """(schema, table, physical schema) for base tables; see _table_rows."""
        return [
            (schema, name, physical)
            for schema, name, raw, physical in self._table_rows()
            if self._table_type(raw) == TableTypes.BASE_TABLE
        ]

    def get_pks(self) -> pd.DataFrame:
        """Primary keys from ``SQLPrimaryKeys``, one call per base table."""
        out = []
        for schema, name, physical in self._base_tables():
            for row in self._catalog_rows(
                "primaryKeys",
                table=name,
                schema=physical,
                **self._catalog_args(),
            ):
                # 0 cat, 1 schem, 2 table, 3 column, 4 key_seq
                if self._in_scope(row[0]):
                    out.append((schema, name, _text(row[3]), row[4]))
        return pd.DataFrame(out, columns=_PK_COLUMNS)

    def get_fks(self) -> pd.DataFrame:
        """Foreign keys from ``SQLForeignKeys``, one call per base table."""
        out = []
        for schema, name, physical in self._base_tables():
            for row in self._catalog_rows(
                "foreignKeys",
                foreignTable=name,
                foreignSchema=physical,
                **({"foreignCatalog": self._catalog} if self._catalog else {}),
            ):
                # 0-3 pk cat/schem/table/column, 4-7 fk cat/schem/table/column,
                # 11 the foreign key's name (NULL where the driver has none).
                # Both ends must be in the covered catalog: a key into another
                # catalog names a table this connection does not ingest, and
                # matched by schema and table alone it could attach to a
                # same-named local table.
                if not self._in_scope(row[4]) or not self._in_scope(row[0]):
                    continue
                out.append(
                    (
                        _text(row[5]) or schema,
                        _text(row[6]) or name,
                        _text(row[7]),
                        _text(row[1]) or _text(row[0]) or "",
                        _text(row[2]),
                        _text(row[3]),
                        _text(row[11]) if len(row) > 11 else None,
                    )
                )
        return pd.DataFrame(out, columns=_FK_COLUMNS)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the ODBC connection."""
        with self._lock:
            self.conn.close()
