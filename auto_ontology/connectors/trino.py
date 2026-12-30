# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trino connector implementing Auto Ontology's SQLDatabase ABC.

Trino is a distributed query engine that federates other systems -- Hive, Iceberg,
PostgreSQL, Kafka -- behind one ANSI SQL surface. It speaks HTTP rather than a
wire protocol, so it is reached with the official ``trino`` Python client
(``trino.dbapi``) instead of a socket driver.

Three properties of the engine shape this connector:

* **Three-level naming.** Objects are ``catalog.schema.table``. A connection
  binds one catalog, which becomes :attr:`~TrinoDatabase.database_name` -- NeMo
  routes SQL by that name, so one connection per catalog is the unit here, the
  same model :mod:`auto_ontology.connectors.kyuubi` uses.
* **A real ``information_schema``.** Unlike Spark/Kyuubi, every Trino catalog
  exposes ``information_schema.{schemata,tables,columns,views}``, so metadata is
  read with ordinary queries rather than a ``DESCRIBE`` per table.
* **No constraints.** Trino declares neither primary nor foreign keys -- the
  underlying connectors do not surface them. :meth:`TrinoDatabase.get_pks` and
  :meth:`TrinoDatabase.get_fks` therefore return correctly shaped *empty*
  frames rather than raising, so ingestion just records no keys.

Authentication is optional. A development cluster typically runs unauthenticated
over plain HTTP, where the username is only an identity label for the query
history; a hardened cluster uses HTTP basic auth over TLS. The transport is
picked from the URL:

``http_scheme=...``
    Explicit, and always wins.
``https``
    Chosen when a password is supplied (the Trino client refuses to send basic
    credentials over cleartext HTTP) or the port is 443 / 8443.
``http``
    Everything else, including the default port 8080.

Example
-------
::

    CONNECTION_STRINGS=trino://analyst@trino.example.com:8080/hive?schema=default
    CONNECTION_STRINGS=trino://analyst:SECRET@trino.example.com:443/hive
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Optional

import pandas as pd
from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.presto_family import (
    PrestoFamilyDatabase,
    _VIEW_SCHEMA,
    _parse_catalog_url,
    _qualified as _qualified,
    _quoted_identifier as _quoted_identifier,
    _quoted_literal as _quoted_literal,
    _result_frame,
)

if TYPE_CHECKING:
    from trino.dbapi import Connection

logger = logging.getLogger(__name__)

_RUN_TIME_PROPERTY = "query_max_run_time"


def _parse_connection_string(connection_string: str) -> dict[str, Any]:
    return _parse_catalog_url(connection_string, "trino", "Trino")


def _run(cursor: Any, sql: str, parameters: Optional[list]) -> pd.DataFrame:
    """Execute *sql* on *cursor* and collect the result as a DataFrame."""
    if parameters:
        cursor.execute(sql, parameters)
    else:
        cursor.execute(sql)
    return _result_frame(cursor.fetchall(), cursor.description)


class TrinoDatabase(PrestoFamilyDatabase):
    """Concrete :class:`SQLDatabase` backed by Trino over its HTTP protocol.

    Parameters
    ----------
    connection_string:
        ``trino://user[:password]@host:8080/catalog[?schema=...]``
    schemas:
        Optional ingestion allowlist. Empty or ``None`` means every schema in the
        catalog except ``information_schema``. A ``?schema=`` in the URL seeds
        the same allowlist, so a connection pinned to one schema needs no
        separate filter.
    """

    _engine_name = "Trino"
    supports_statement_timeout = True

    def __init__(
        self,
        connection_string: str,
        schemas: list[str] | None = None,
    ) -> None:
        super().__init__(_parse_connection_string(connection_string), schemas)
        self._lock = threading.RLock()
        self._connection: "Connection | None" = None
        # Cleared the first time the cluster refuses _RUN_TIME_PROPERTY.
        self._run_time_property_allowed = True

    def _metadata_schema_names(self) -> list[str]:
        """Send each allowlist entry as typed, lower-cased and casefolded.

        Trino compares varchar case-sensitively and stores schema names in lower
        case, so sending only "Sales" would drop the schema ``sales`` on the
        server, before ``_filter_by_schema`` could match it. The casefolded form
        is sent too, so "Straße" also reaches ``strasse``. Plain literals, rather
        than ``lower(column)``, keep the predicate pushed down.
        """
        return sorted(
            {
                *self._schema_names,
                *(n.lower() for n in self._schema_names),
                *(n.casefold() for n in self._schema_names),
            }
        )

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _open(self) -> "Connection":
        """Open a Trino DBAPI connection.

        The driver is imported lazily so importing this module stays cheap, and
        so a deployment that never configures a Trino connection does not need
        the client installed.
        """
        from trino.auth import BasicAuthentication
        from trino.dbapi import connect

        password = self._settings["password"]
        connection = connect(
            host=str(self._settings["host"]),
            port=int(self._settings["port"]),
            user=str(self._settings["username"]),
            catalog=self._catalog,
            # Bind the pinned schema when there is exactly one, so an unqualified
            # table reference in generated SQL resolves the way the user expects.
            schema=self._schema_names[0] if len(self._schema_names) == 1 else None,
            http_scheme=str(self._settings["http_scheme"]),
            auth=(
                BasicAuthentication(str(self._settings["username"]), str(password))
                if password
                else None
            ),
            source=str(self._settings["source"]),
            verify=bool(self._settings["verify_ssl"]),
        )
        logger.info(
            "Opened Trino connection to %s://%s:%s/%s",
            self._settings["http_scheme"],
            self._settings["host"],
            self._settings["port"],
            self._catalog,
        )
        return connection

    @contextmanager
    def _cursor(self) -> Iterator[Any]:
        """Yield a cursor on the shared connection.

        Access is serialised: ``trino.dbapi.Connection`` keeps a single HTTP
        session and mutates per-request state (session properties, the
        transaction id) on it, so concurrent cursors would interleave.
        """
        with self._lock:
            if self._connection is None:
                self._connection = self._open()
            cursor = self._connection.cursor()
            try:
                yield cursor
            finally:
                try:
                    cursor.close()
                except Exception:
                    logger.debug("Failed to close Trino cursor", exc_info=True)

    def _reset_connection(self) -> None:
        if self._connection is not None:
            try:
                self._connection.close()
            except Exception:
                logger.debug("Failed to close Trino connection", exc_info=True)
            self._connection = None

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    @property
    def dialect(self) -> str:
        """Return this engine's sqlglot dialect name.

        Must be a member of ``sqlglot.dialects.DIALECTS`` — callers pass it
        straight to sqlglot without translation. See ``CONNECTOR_REGISTRY``.
        """
        return "trino"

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
        """Run *sql* and return the result as a DataFrame.

        A statement that returns no rows (DDL, ``SET SESSION``) yields an empty
        frame rather than raising.

        With *timeout_s*, the coordinator fails the query once it has run that
        long, queueing included (``query_max_run_time``). The property rides on
        this one request's session header rather than a ``SET SESSION``, so it
        costs no extra round trip and cannot outlive the statement. A cluster
        whose access control refuses the property gets the statement uncapped,
        as before the cap existed, instead of failing every query.
        """
        with self._lock:
            if timeout_s is None or not self._run_time_property_allowed:
                with self._cursor() as cursor:
                    return _run(cursor, sql, parameters)
            started = time.monotonic()
            try:
                with self._session_property(
                    _RUN_TIME_PROPERTY, f"{max(1, int(timeout_s))}s"
                ):
                    with self._cursor() as cursor:
                        return _run(cursor, sql, parameters)
            except Exception as exc:
                # ``TrinoQueryError.error_name``; read by attribute so the
                # driver stays a lazy import.
                error_name = getattr(exc, "error_name", None)
                if error_name == "EXCEEDED_TIME_LIMIT":
                    raise StatementTimeout.since(timeout_s, started) from exc
                if error_name == "PERMISSION_DENIED" and _RUN_TIME_PROPERTY in str(exc):
                    logger.warning(
                        "Trino denies setting %s on %s; statements run uncapped",
                        _RUN_TIME_PROPERTY,
                        self._catalog,
                    )
                    self._run_time_property_allowed = False
                    with self._cursor() as cursor:
                        return _run(cursor, sql, parameters)
                raise

    @contextmanager
    def _session_property(self, name: str, value: str) -> Iterator[None]:
        """Send *name*=*value* as a session property on requests made inside.

        The driver builds each request's ``X-Trino-Session`` header from the
        connection's client session, and :attr:`_lock` serialises every request
        on that connection, so nothing outside this block ever carries it.
        """
        with self._lock:
            if self._connection is None:
                self._connection = self._open()
            session = self._connection._client_session  # noqa: SLF001 - see above
            previous = session.properties
            session.properties = {**previous, name: value}
            try:
                yield
            finally:
                session.properties = previous

    def get_views(self) -> pd.DataFrame:
        """Return view definitions, or nothing when the catalog has no view support.

        ``information_schema.views`` exists in every catalog, but a connector
        that cannot store views (Kafka, JMX, most JDBC-backed ones) fails the
        query instead of returning an empty result. That is not an ingestion
        error — the catalog simply has no views.
        """
        try:
            return super().get_views()
        except Exception:
            logger.debug(
                "Trino catalog %s does not expose information_schema.views",
                self._catalog,
                exc_info=True,
            )
            return pd.DataFrame(columns=_VIEW_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._reset_connection()
