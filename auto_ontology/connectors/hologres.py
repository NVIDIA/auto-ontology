# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hologres sessions use the PostgreSQL wire protocol and autocommit only."""

from __future__ import annotations

import re
import weakref
from urllib.parse import parse_qsl, unquote, urlsplit

import psycopg
from psycopg_pool import ConnectionPool, PoolTimeout


def _version(value: str) -> tuple[int, int]:
    match = re.match(r"^Hologres\s+v?(\d+)\.(\d+)\b", value or "", re.I)
    if not match:
        raise ValueError("Unrecognized Hologres version from hg_version()")
    major, minor = map(int, match.groups())
    if major < 4:
        raise ValueError(
            f"Hologres {major}.{minor} detected, version 4.0 or later required"
        )
    return major, minor


def _settings(url: str) -> dict:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid Hologres host or port") from None
    database = unquote(parsed.path[1:])
    if (
        parsed.scheme != "hologres"
        or not parsed.hostname
        or not parsed.username
        or not parsed.password
        or not database
        or parsed.fragment
        or port == 0
    ):
        raise ValueError("Expected hologres://USER:PASSWORD@HOST:PORT/DATABASE")
    options = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if options.keys() - {"sslmode"}:
        raise ValueError("Unsupported Hologres connection option")
    return dict(
        host=parsed.hostname,
        port=port or 80,
        user=unquote(parsed.username),
        password=unquote(parsed.password),
        dbname=database,
        connect_timeout=10,
        application_name="auto-ontology-hologres",
        autocommit=True,
        prepare_threshold=None,
        **options,
    )


class HologresSession:
    """Validate the engine before making a connection available to ingestion."""

    def __init__(self, connection_string: str) -> None:
        self._pool = ConnectionPool(
            kwargs=_settings(connection_string),
            min_size=1,
            max_size=4,
            max_idle=300,
            max_lifetime=1800,
            timeout=12,
            check=ConnectionPool.check_connection,
            open=True,
        )
        self._finalizer = weakref.finalize(self, self._pool.close)
        try:
            with self._pool.connection() as conn:
                version, self._database_name = conn.execute(
                    "SELECT hg_version(), current_database()"
                ).fetchone()
                self.version = _version(version)
        except Exception as exc:
            self.close()
            if isinstance(exc, psycopg.errors.UndefinedFunction):
                raise ValueError("Hologres hg_version() is unavailable") from None
            if isinstance(exc, psycopg.errors.InsufficientPrivilege):
                raise PermissionError("Permission denied for hg_version()") from None
            if isinstance(exc, (psycopg.Error, PoolTimeout)):
                raise ConnectionError(
                    "Cannot connect to Hologres or read hg_version()"
                ) from None
            raise

    @property
    def database_name(self) -> str:
        return self._database_name

    def close(self) -> None:
        self._finalizer()
