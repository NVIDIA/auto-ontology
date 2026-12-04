# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize file ingestion, name reuse and cleanup across replicas."""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg

from auto_ontology.infra.postgres import get_postgres_connection_string


CONNECTION_WORK_NAMESPACE = "auto-ontology:file-ingestion"


class ConnectionWorkBusy(ValueError):
    """A Settings save can be retried when existing work for the name finishes."""


@contextmanager
def connection_work_lock(database_name: str, *, wait: bool = True) -> Iterator[bool]:
    # A dedicated session holds the lock across the separate catalog and vector
    # transactions. Closing it releases the lock even on failure.
    with psycopg.connect(
        get_postgres_connection_string(), autocommit=True, connect_timeout=3
    ) as connection:
        keys = (CONNECTION_WORK_NAMESPACE, database_name)
        if wait:
            connection.execute(
                "SELECT pg_advisory_lock(hashtext(%s), hashtext(%s))", keys
            )
            yield True
        else:
            row = connection.execute(
                "SELECT pg_try_advisory_lock(hashtext(%s), hashtext(%s))", keys
            ).fetchone()
            yield bool(row and row[0])
