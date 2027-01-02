# SPDX-FileCopyrightText: Copyright (c) 2026, Rahul Singh.
# SPDX-License-Identifier: Apache-2.0

"""PrestoDB connector using the official Presto HTTP client."""

from __future__ import annotations

import logging
import math
import ssl
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

import pandas as pd
from requests import PreparedRequest, Response
from requests.adapters import HTTPAdapter
from requests.exceptions import InvalidSchema

from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.presto_family import (
    PrestoFamilyDatabase,
    _parse_catalog_url,
    _result_frame,
)

if TYPE_CHECKING:
    from prestodb.dbapi import Connection

logger = logging.getLogger(__name__)

_RUN_TIME_PROPERTY = "query_max_run_time"
_SCHEMA_LIST_TIMEOUT_S = 15
_INVALID_CA_BUNDLE = "PrestoDB CA bundle is unreadable or invalid"


class _RejectCleartext(HTTPAdapter):
    """Reject HTTP at dispatch, including when the driver follows a URL."""

    def send(self, request: PreparedRequest, **kwargs: Any) -> Response:
        raise InvalidSchema("PrestoDB HTTPS connections refuse cleartext HTTP requests")


class _PrestoHTTPSAdapter(HTTPAdapter):
    """Apply the configured CA after Requests merges environment settings."""

    def __init__(self, ca_bundle: str) -> None:
        super().__init__()
        self._ca_bundle = ca_bundle

    def send(self, request: PreparedRequest, **kwargs: Any) -> Response:
        kwargs["verify"] = self._ca_bundle
        return super().send(request, **kwargs)

    def cert_verify(self, conn: Any, url: str, verify: Any, cert: Any) -> None:
        # The file may disappear after the connection's initial validation.
        try:
            super().cert_verify(conn, url, verify, cert)
        except OSError as exc:
            logger.warning("PrestoDB CA bundle verification failed", exc_info=True)
            raise ValueError(_INVALID_CA_BUNDLE) from exc


class PrestoDatabase(PrestoFamilyDatabase):
    """Connect to one catalog via ``presto://user[:password]@host:8080/catalog``."""

    _engine_name = "PrestoDB"
    supports_statement_timeout = True

    @classmethod
    def match_saved_schema(cls, requested: str, available: Sequence[str]) -> list[str]:
        folded = requested.casefold()
        return [name for name in available if name.casefold() == folded]

    def __init__(
        self, connection_string: str, schemas: list[str] | None = None
    ) -> None:
        settings = _parse_catalog_url(
            connection_string, self.dialect, self._engine_name
        )
        super().__init__(settings, schemas)
        if settings["password"] and settings["http_scheme"] != "https":
            raise ValueError("PrestoDB password authentication requires HTTPS")

        query = parse_qs(urlparse(connection_string).query)
        ca_bundle = query.get("ca_bundle", [None])[0]
        if ca_bundle and settings["http_scheme"] != "https":
            raise ValueError("PrestoDB ca_bundle requires HTTPS")
        if ca_bundle and not settings["verify_ssl"]:
            raise ValueError("PrestoDB ca_bundle requires certificate verification")
        self._verify: bool | str = ca_bundle or settings["verify_ssl"]
        self._connection: Connection | None = None
        # The DB-API driver keeps a mutable client session across cursors.
        self._lock = threading.RLock()
        self._metadata_schemas: tuple[str, ...] | None = None
        self._metadata_scopes = 0

    @property
    def dialect(self) -> str:
        return "presto"

    def _metadata_schema_names(self) -> list[str]:
        with self._lock:
            if self._metadata_schemas is not None:
                return list(self._metadata_schemas)
            # Match case-insensitively, then use the catalog's spelling so
            # the metadata predicate can be pushed down.
            allowlist = self._schema_filter or set()
            return [
                name
                for name in self.get_schemas(timeout_s=None)
                if name.casefold() in allowlist
            ]

    @contextmanager
    def reuse_connection(self) -> Iterator[None]:
        """Share the schema snapshot while metadata extraction scopes are active."""
        if not self._schema_filter:
            yield
            return
        with self._lock:
            if self._metadata_schemas is None:
                self._metadata_schemas = tuple(self._metadata_schema_names())
            self._metadata_scopes += 1
        try:
            yield
        finally:
            with self._lock:
                self._metadata_scopes -= 1
                if self._metadata_scopes == 0:
                    self._metadata_schemas = None

    def get_schemas(
        self, *, timeout_s: float | None = _SCHEMA_LIST_TIMEOUT_S
    ) -> list[str]:
        # The connection form enumerates schemas as its connectivity test.
        # Use the same coordinator cap it will need when executing queries.
        return super().get_schemas(timeout_s=timeout_s)

    def _open(self, *, session_properties: dict[str, str] | None = None) -> Connection:
        from prestodb.auth import BasicAuthentication
        from prestodb.dbapi import connect

        settings = self._settings
        password = settings["password"]
        host = settings["host"]
        if isinstance(self._verify, str):
            try:
                ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(
                    cafile=self._verify
                )
            except (OSError, ValueError) as exc:
                logger.warning(
                    "PrestoDB cannot load CA bundle %r", self._verify, exc_info=True
                )
                raise ValueError(_INVALID_CA_BUNDLE) from exc
        # The Presto driver interpolates host and port directly into its URL.
        if ":" in host:
            host = f"[{host}]"
        connection = connect(
            host=host,
            port=settings["port"],
            user=settings["username"],
            catalog=self._catalog,
            schema=self._schema_names[0] if len(self._schema_names) == 1 else None,
            http_scheme=settings["http_scheme"],
            source=settings["source"],
            auth=BasicAuthentication(settings["username"], password)
            if password
            else None,
            session_properties=session_properties,
        )
        # prestodb 0.8 has no public session or TLS verification argument.
        session = connection._http_session  # noqa: SLF001
        session.verify = self._verify
        if isinstance(self._verify, str):
            session.mount("https://", _PrestoHTTPSAdapter(self._verify))
        if settings["http_scheme"] == "https":
            session.mount("http://", _RejectCleartext())
        return connection

    @staticmethod
    def _close(connection: Connection) -> None:
        # prestodb 0.8's Connection.close() leaves the Requests session open.
        connection._http_session.close()  # noqa: SLF001

    @staticmethod
    def _execute_on(
        connection: Connection, sql: str, parameters: list[Any] | None
    ) -> pd.DataFrame:
        cursor = connection.cursor()
        try:
            cursor.execute(sql, parameters)
            return _result_frame(cursor.fetchall(), cursor.description)
        except Exception:
            try:
                cursor.cancel()
            except Exception:
                logger.debug("Could not cancel PrestoDB query", exc_info=True)
            raise
        finally:
            cursor.close()

    def execute(
        self,
        sql: str,
        parameters: list[Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> pd.DataFrame:
        if timeout_s is None:
            with self._lock:
                if self._connection is None:
                    self._connection = self._open()
                return self._execute_on(self._connection, sql, parameters)

        # A separate session keeps the coordinator cap scoped to this statement.
        started = time.monotonic()
        effective_timeout_s = max(1, math.ceil(timeout_s))
        connection = self._open(
            session_properties={_RUN_TIME_PROPERTY: f"{effective_timeout_s}s"}
        )
        try:
            return self._execute_on(connection, sql, parameters)
        except Exception as exc:
            error_name = getattr(exc, "error_name", None)
            if error_name == "EXCEEDED_TIME_LIMIT":
                raise StatementTimeout.since(effective_timeout_s, started) from exc
            if error_name == "PERMISSION_DENIED" and _RUN_TIME_PROPERTY in str(exc):
                raise PermissionError(
                    f"PrestoDB requires permission to set {_RUN_TIME_PROPERTY}. "
                    "Ask a PrestoDB administrator to grant it to the connection user."
                ) from exc
            raise
        finally:
            self._close(connection)

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._close(self._connection)
                self._connection = None
