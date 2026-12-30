# SPDX-FileCopyrightText: Copyright (c) 2026 deepinsight coder
# SPDX-License-Identifier: Apache-2.0

"""Detaching a saved connection keeps what was ingested from it.

Real rows and a real source database, because the promise is about what the
store still holds afterwards. Only the calls to the ingestion service and the
cache refresh are replaced. Needs a database and skips without one.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("psycopg")
import psycopg  # noqa: E402
from sqlalchemy import text  # noqa: E402

from auto_ontology.catalog import ingest, ingest_catalog  # noqa: E402
from auto_ontology.connectors import registry  # noqa: E402
from auto_ontology.connectors.connection_string_factory import (  # noqa: E402
    build_connection_string,
)
from auto_ontology.dal import connections as connections_dal  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402
from auto_ontology.server.connections import service  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_store() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM catalog_database LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture(autouse=True)
def resets(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The cleanups asked of the ingestion service."""
    asked: list[str] = []
    for name in ("VAULT_ADDR", "VAULT_NAMESPACE", "VAULT_ROLE_ID", "VAULT_SECRET_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(service, "trigger_reset", asked.append)
    monkeypatch.setattr(service, "trigger_ingest", lambda _connection: None)
    monkeypatch.setattr(service, "refresh_chat_workers", lambda: None)
    return asked


def _connection(database_name: str) -> dict[str, Any]:
    return {
        "type": "postgres",
        "host": os.environ.get("POSTGRES_HOST", "localhost"),
        "port": os.environ.get("POSTGRES_PORT", "5432"),
        "user": os.environ["POSTGRES_USER"],
        "password": os.environ["POSTGRES_PASSWORD"],
        "database": database_name,
    }


def _admin(statement: str) -> None:
    with psycopg.connect(
        build_connection_string(_connection("postgres")),
        autocommit=True,
        connect_timeout=5,
    ) as conn:
        conn.execute(statement)


def _forget(database_name: str) -> None:
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name == database_name)
    )


@pytest.fixture
def source_db() -> Iterator[str]:
    """A throwaway source database with one table."""
    name = f"detach_{uuid.uuid4().hex[:12]}"
    _admin(f'CREATE DATABASE "{name}"')
    with psycopg.connect(
        build_connection_string(_connection(name)), autocommit=True
    ) as conn:
        conn.execute("CREATE TABLE orders (id integer PRIMARY KEY, total numeric)")
    yield name
    registry.invalidate_connectors_cache()
    _forget(name)
    _admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def _ingest(database_name: str) -> None:
    connector = registry.create_connector(
        build_connection_string(_connection(database_name))
    )
    try:
        ingest_catalog(connector)
    finally:
        connector.close()


def _saved(database_name: str) -> bool:
    return any(
        connection["database"] == database_name
        for connection in connections_dal.list_connections()
    )


def _add(table: Any, **values: Any) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


def _tables(database_name: str) -> list[str]:
    return [
        row["name"]
        for row in store().query_read(
            text(
                "SELECT t.name FROM catalog_table t "
                "JOIN catalog_schema sc ON sc.id = t.schema_id "
                "JOIN catalog_database d ON d.id = sc.database_id "
                "WHERE d.name = :name"
            ),
            {"name": database_name},
        )
    ]


def _authored(database_name: str) -> list[dict[str, Any]]:
    """The table's id and description, with the term and attribute hung off it."""
    return store().query_read(
        text(
            "SELECT d.id AS database_id, t.id AS table_id, t.description, "
            "term.description AS term, a.name AS attribute "
            "FROM catalog_database d "
            "JOIN catalog_schema sc ON sc.database_id = d.id "
            "JOIN catalog_table t ON t.schema_id = sc.id "
            "JOIN table__term l ON l.table_id = t.id "
            "JOIN term ON term.id = l.term_id "
            "JOIN column_attribute a ON a.table_id = t.id "
            "WHERE d.name = :name"
        ),
        {"name": database_name},
    )


def test_authored_state_survives_detaching_and_reattaching_the_source(
    source_db: str, resets: list[str]
) -> None:
    service.create_connection(connection=_connection(source_db))
    _ingest(source_db)
    [table] = store().query_read(
        text(
            "SELECT t.id FROM catalog_table t "
            "JOIN catalog_schema sc ON sc.id = t.schema_id "
            "JOIN catalog_database d ON d.id = sc.database_id WHERE d.name = :name"
        ),
        {"name": source_db},
    )
    store().query_write(
        s.catalog_table.update()
        .where(s.catalog_table.c.id == table["id"])
        .values(description="curated")
    )
    term_name = f"{source_db}-order"
    term = _add(s.term, name=term_name, description="authored")
    try:
        store().query_write(
            s.table__term.insert().values(table_id=table["id"], term_id=term)
        )
        _add(
            s.column_attribute,
            name="total",
            term_name=term_name,
            table_id=table["id"],
            source_column="total",
        )
        before = _authored(source_db)
        assert [row["description"] for row in before] == ["curated"]

        assert service.detach_connection(source_db) == {"database_name": source_db}
        assert not _saved(source_db)
        assert _authored(source_db) == before
        # Detaching again finds nothing to detach.
        assert service.detach_connection(source_db) is None

        service.create_connection(connection=_connection(source_db))
        _ingest(source_db)
        assert _saved(source_db)
        assert _authored(source_db) == before
        assert resets == []
    finally:
        store().query_write(s.term.delete().where(s.term.c.id == term))
        # Names its table without a foreign key, so nothing cascades to it.
        store().query_write(
            s.column_attribute.delete().where(
                s.column_attribute.c.term_name == term_name
            )
        )


def test_an_ingest_running_during_the_detach_does_not_reattach(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detached once the source has been read and before the catalog is written."""
    service.create_connection(connection=_connection(source_db))
    extract = ingest.extract_tabular_db_data

    def extract_then_detach(connector: Any) -> dict[str, Any]:
        data = extract(connector)
        assert service.detach_connection(source_db) is not None
        return data

    monkeypatch.setattr(ingest, "extract_tabular_db_data", extract_then_detach)
    _ingest(source_db)

    assert not _saved(source_db)
    assert _tables(source_db) == ["orders"]


def test_a_connection_saved_again_during_the_detach_is_not_a_success(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    service.create_connection(connection=_connection(source_db))
    clear = service.clear_connection

    def clear_then_an_edit_lands(*, database_name: str) -> None:
        clear(database_name=database_name)
        connections_dal.insert_connection(
            connection=json.dumps(_connection(source_db)), database_name=database_name
        )

    monkeypatch.setattr(service, "clear_connection", clear_then_an_edit_lands)
    with pytest.raises(RuntimeError, match="still saved"):
        service.detach_connection(source_db)


@pytest.mark.parametrize("spaces", ["", " "])
def test_a_name_saved_with_spaces_around_it_is_detached(spaces: str) -> None:
    """The lookup ignores the spaces; the write has to use the name as saved."""
    name = f"detach_{uuid.uuid4().hex[:12]}"
    saved = f"{name} "
    connections_dal.insert_connection(
        connection=json.dumps(_connection(saved)), database_name=saved
    )
    try:
        assert service.detach_connection(name + spaces) is not None
        assert not _saved(saved)
    finally:
        _forget(saved)


def test_a_second_row_that_an_sso_change_made_is_detached_too() -> None:
    """The change writes the name without its space, beside the row it read."""
    name = f"detach_{uuid.uuid4().hex[:12]}"
    both = [name, f"{name} "]
    connections_dal.insert_connection(
        connection=json.dumps(_connection(both[1])), database_name=both[1]
    )
    try:
        service.set_sso_federation(database_name=name, enabled=True)
        held = connections_dal.connection_rows()
        assert [held[saved] for saved in both] == [True, True]

        assert service.detach_connection(name) is not None

        held = connections_dal.connection_rows()
        assert [held[saved] for saved in both] == [False, False]
        assert service.detach_connection(name) is None
    finally:
        for saved in both:
            _forget(saved)


def test_detaching_an_unsupported_type_lets_the_other_connections_load(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a downgrade needs: to this release ``futuredb`` is what a connector
    added later is to an older one, which builds every saved connection or none."""
    monkeypatch.delenv("CONNECTION_STRINGS", raising=False)

    def build_all() -> list[str]:
        return [build_connection_string(c) for c in connections_dal.list_connections()]

    newer = f"newer_{uuid.uuid4().hex[:12]}"
    service.create_connection(connection=_connection(source_db))
    connections_dal.insert_connection(
        connection=json.dumps({"type": "futuredb", "database": newer}),
        database_name=newer,
    )
    try:
        with pytest.raises(ValueError, match="futuredb"):
            build_all()

        service.detach_connection(newer)

        assert any(url.endswith(f"/{source_db}") for url in build_all())
        assert source_db in [c.database_name for c in registry.get_connectors()]
    finally:
        _forget(newer)
