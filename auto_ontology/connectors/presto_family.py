# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright (c) 2026, Rahul Singh.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Common catalog metadata and URL conventions for Trino and PrestoDB."""

from __future__ import annotations

import logging
from abc import abstractmethod
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import SQLDatabase

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8080
DEFAULT_SOURCE = "auto-ontology"

# Ports that are TLS by convention. 8080 (the default) and everything else
# is assumed to be cleartext unless the URL says otherwise.
_TLS_PORTS = frozenset({443, 8443})

# The engine's metadata schema, present in every catalog and never worth ingesting.
_SYSTEM_SCHEMA = "information_schema"
_INTEGER_TYPES = frozenset({"tinyint", "smallint", "integer", "bigint"})


_TABLE_SCHEMA = ["table_schema", "table_name", "table_type"]

_COLUMN_SCHEMA = [
    "table_schema",
    "table_name",
    "column_name",
    "data_type",
    "is_nullable",
    "ordinal_position",
]

_VIEW_SCHEMA = ["table_schema", "table_name", "view_definition"]

_PK_SCHEMA = ["table_schema", "table_name", "column_name", "ordinal_position"]

_FK_SCHEMA = [
    "table_schema",
    "table_name",
    "column_name",
    "referenced_schema",
    "referenced_table",
    "referenced_column",
]


def _quoted_identifier(name: str) -> str:
    """Return an ANSI double-quoted identifier.

    Both engines fold unquoted identifiers to lower case and reject any that contain a
    space or a reserved word, so every generated statement quotes its identifiers
    -- a catalog named ``my catalog`` or a table named ``order`` is otherwise a
    syntax error rather than a lookup failure.
    """
    return '"' + name.replace('"', '""') + '"'


def _qualified(*parts: str) -> str:
    """Return a double-quoted dotted reference, e.g. ``"hive"."default"."t"``."""
    return ".".join(_quoted_identifier(part) for part in parts)


def _quoted_literal(value: str) -> str:
    """Return a single-quoted SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def _first(query: dict[str, list[str]], key: str) -> str | None:
    """Return the first value already decoded by parse_qs."""
    return query.get(key, [None])[0]


def _parse_verify_ssl(value: str | None, *, strict: bool) -> bool:
    if value is None:
        return True
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if strict and normalized not in ("0", "false", "no", "off"):
        raise ValueError("verify_ssl must be true or false")
    return False


def _parse_catalog_url(
    connection_string: str, scheme: str, engine: str
) -> dict[str, Any]:
    """Parse the common catalog URL settings."""
    parsed = urlparse(connection_string)
    example = f"{scheme}://analyst@{engine.lower()}.example.com:8080/hive"
    if parsed.scheme.split("+", 1)[0].lower() != scheme:
        raise ValueError(f"Not a {engine} URL")
    if not parsed.hostname:
        raise ValueError(f"Invalid {engine} connection string (missing host)")

    username = unquote(parsed.username or "")
    if not username:
        raise ValueError(
            f"{engine} connection string requires a username, e.g. {example}"
        )

    # Distinguish "no password" (unauthenticated) from an empty one: urlparse
    # reports ``None`` for ``user@host`` and ``""`` for ``user:@host``, and both
    # mean the client must not attach a BasicAuthentication handler.
    password = unquote(parsed.password) if parsed.password else None

    # Trino historically ignored blank query options. PrestoDB retains them
    # so an explicitly blank verify_ssl value is rejected.
    query = parse_qs(parsed.query, keep_blank_values=scheme == "presto")
    catalog = unquote(parsed.path.lstrip("/")) or _first(query, "catalog") or ""
    if not catalog:
        raise ValueError(
            f"{engine} connection string requires a catalog, e.g. {example}"
        )

    port = parsed.port or DEFAULT_PORT

    http_scheme = (_first(query, "http_scheme") or "").strip().lower()
    if http_scheme and http_scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported {engine} http_scheme: {http_scheme!r} (use http or https)"
        )
    if not http_scheme:
        # The Trino client refuses to send basic credentials over cleartext, so a
        # password implies TLS; otherwise only the conventional TLS ports do.
        http_scheme = "https" if (password or port in _TLS_PORTS) else "http"

    return {
        "host": parsed.hostname,
        "port": port,
        "catalog": catalog,
        "username": username,
        "password": password,
        "schema": _first(query, "schema"),
        "http_scheme": http_scheme,
        "source": _first(query, "source") or DEFAULT_SOURCE,
        "verify_ssl": _parse_verify_ssl(
            _first(query, "verify_ssl"), strict=scheme == "presto"
        ),
    }


def _result_frame(rows: Any, description: Any) -> pd.DataFrame:
    if description is None:
        return pd.DataFrame()
    columns = [str(desc[0]) for desc in description]
    frame = pd.DataFrame(rows, columns=columns)
    dtypes = frame.dtypes
    # pandas turns an integer column that holds a NULL into float64, which
    # rounds ids above 2**53 and shows the NULL as NaN.
    for position, desc in enumerate(description):
        is_integer = str(desc[1]).lower() in _INTEGER_TYPES
        if is_integer and dtypes.iloc[position] == "float64":
            values = [row[position] for row in rows]
            frame.isetitem(position, pd.Series(values, dtype=object))
    return frame


class PrestoFamilyDatabase(SQLDatabase):
    """SQL database with one bound catalog and ANSI information-schema metadata."""

    _engine_name: str

    @abstractmethod
    def execute(
        self,
        sql: str,
        parameters: list[Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> pd.DataFrame:
        """Execute SQL with an optional coordinator timeout."""

    def __init__(
        self,
        settings: dict[str, Any],
        schemas: list[str] | None = None,
    ) -> None:
        self._settings = settings
        self._catalog = str(self._settings["catalog"])

        allowlist = [s for s in (schemas or []) if s and s.strip()]
        pinned = self._settings["schema"]
        if not allowlist and pinned:
            allowlist = [str(pinned)]
        # Keep the configured spelling for the SQL predicate and a folded copy
        # for matching catalog names.
        self._schema_names: list[str] = sorted({s.strip() for s in allowlist})
        self._schema_filter: set[str] | None = (
            {s.casefold() for s in self._schema_names} if self._schema_names else None
        )
        if self._schema_filter:
            logger.info(
                "%s ingestion restricted to schemas: %s",
                self._engine_name,
                sorted(self._schema_filter),
            )

    @property
    def database_name(self) -> str:
        return self._catalog

    def qualify(self, schema: Optional[str], table: str) -> str:
        """Prepend the bound catalog to make a ``catalog.schema.table`` reference.

        A connection binds one catalog, and a bare ``schema.table`` resolves
        against the session default instead -- so the base two-level default
        would point profiling probes at the wrong catalog.

        Raises:
            ValueError: *schema* is missing. A two-part name is read as
                ``schema.table``, so emitting ``catalog.table`` would put the
                catalog in the schema position and quietly resolve elsewhere.
        """
        if not schema:
            raise ValueError(
                f"{self._engine_name} requires a schema to qualify {table!r} "
                f"in catalog {self._catalog!r}"
            )
        return _qualified(self._catalog, schema, table)

    def _information_schema(self, relation: str) -> str:
        """Return the quoted reference to one ``information_schema`` relation."""
        return _qualified(self._catalog, _SYSTEM_SCHEMA, relation)

    def _metadata_schema_names(self) -> list[str]:
        return self._schema_names

    def _schema_condition(self, column: str = "table_schema") -> str:
        """The ``WHERE`` condition selecting which schemas to introspect.

        The allowlist is pushed to the server: ``information_schema`` on a
        federated catalog is a live scan of the underlying system's metadata, so
        filtering after the fact would still pay for every schema.
        """
        if not self._schema_names:
            return f"{column} <> {_quoted_literal(_SYSTEM_SCHEMA)}"
        selected = self._metadata_schema_names()
        if not selected:
            return "FALSE"
        names = ", ".join(_quoted_literal(name) for name in selected)
        return f"{column} IN ({names})"

    def _filter_by_schema(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Drop rows outside the allowlist, matching schema names case-insensitively.

        The server-side predicate uses the catalog's exact schema names.
        """
        if (
            self._schema_filter is None
            or frame.empty
            or "table_schema" not in frame.columns
        ):
            return frame
        keep = (
            frame["table_schema"].astype(str).str.casefold().isin(self._schema_filter)
        )
        return frame.loc[keep].reset_index(drop=True)

    def get_schemas(self, *, timeout_s: float | None = None) -> list[str]:
        """List the catalog's schemas.

        Used by the connection UI to let the user pick which schemas to ingest,
        and by the connection test — it runs a real query, so it proves the
        endpoint, the credentials and the catalog all work.
        """
        sql = (
            f"SELECT schema_name FROM {self._information_schema('schemata')} "
            f"WHERE schema_name <> {_quoted_literal(_SYSTEM_SCHEMA)} "
            "ORDER BY schema_name"
        )
        frame = self.execute(sql, timeout_s=timeout_s)
        if frame.empty:
            return []
        return [str(name) for name in frame.iloc[:, 0].tolist()]

    def get_tables(self) -> pd.DataFrame:
        frame = self.execute(f"""
            SELECT
                table_schema,
                table_name,
                CASE table_type
                    WHEN 'VIEW' THEN '{TableTypes.VIEW}'
                    WHEN 'MATERIALIZED VIEW' THEN '{TableTypes.MATERIALIZED_VIEW}'
                    ELSE '{TableTypes.BASE_TABLE}'
                END AS table_type
            FROM {self._information_schema("tables")}
            WHERE {self._schema_condition()}
            ORDER BY table_schema, table_name
        """)
        if frame.empty:
            return pd.DataFrame(columns=_TABLE_SCHEMA)
        return self._filter_by_schema(frame)

    def get_columns(self) -> pd.DataFrame:
        frame = self.execute(f"""
            SELECT
                table_schema,
                table_name,
                column_name,
                data_type,
                is_nullable = 'YES' AS is_nullable,
                ordinal_position
            FROM {self._information_schema("columns")}
            WHERE {self._schema_condition()}
            ORDER BY table_schema, table_name, ordinal_position
        """)
        if frame.empty:
            return pd.DataFrame(columns=_COLUMN_SCHEMA)
        return self._filter_by_schema(frame)

    def get_views(self) -> pd.DataFrame:
        frame = self.execute(f"""
            SELECT
                table_schema,
                table_name,
                view_definition
            FROM {self._information_schema("views")}
            WHERE {self._schema_condition()}
            ORDER BY table_schema, table_name
        """)
        if frame.empty:
            return pd.DataFrame(columns=_VIEW_SCHEMA)
        return self._filter_by_schema(frame)

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """Return an empty frame for the coordinator's transient query history.

        ``system.runtime.queries`` holds only what is still resident on the
        coordinator (minutes, not hours) and is unreadable without cluster-admin
        privileges, so it is not a usable history source.
        """
        return pd.DataFrame(columns=["end_time", "query_text"])

    def get_pks(self) -> pd.DataFrame:
        """Catalog metadata exposes no primary keys, so this is always empty."""
        return pd.DataFrame(columns=_PK_SCHEMA)

    def get_fks(self) -> pd.DataFrame:
        """Catalog metadata exposes no foreign keys, so this is always empty."""
        return pd.DataFrame(columns=_FK_SCHEMA)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def ping(self) -> None:
        """Verify the endpoint, the credentials, and that the catalog is readable."""
        self.execute(f"SELECT 1 FROM {self._information_schema('schemata')} LIMIT 1")
