# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CustomAnalysis, PqlAnalysis, and UI-managed connections.

The zone rule on ``list_custom_analyses`` is the sharpest thing here. It is
all-or-nothing for a more concrete reason than the Term or SqlAttribute rules:
the analysis's **SQL text is returned to the caller**, so showing one that
touches an out-of-zone table discloses that table's name and columns even though
no rows are ever read.
"""

from __future__ import annotations

import json

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import select  # noqa: E402

from auto_ontology.dal import connections as conn  # noqa: E402
from auto_ontology.dal import custom_analyses as ca  # noqa: E402
from auto_ontology.dal import pql_analyses as pa  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM custom_analysis LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


def _add(table, **values) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


def _link(table, **values) -> None:
    store().query_write(table.insert().values(**values))


class World:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.database = _add(s.catalog_database, name=prefix)
        self.schema = _add(s.catalog_schema, database_id=self.database, name="public")
        self.tables: dict[str, str] = {}
        self.analyses: dict[str, str] = {}
        self.zones: dict[str, str] = {}
        self.queries: list[str] = []

    def table(self, name: str, columns: tuple[str, ...] = ("id",)) -> str:
        tid = _add(s.catalog_table, schema_id=self.schema, name=name)
        self.tables[name] = tid
        for position, column in enumerate(columns, start=1):
            _add(
                s.catalog_column,
                table_id=tid,
                name=column,
                data_type="integer",
                ordinal_position=position,
            )
        return tid

    def analysis(
        self,
        name: str,
        *,
        sql: str | None = None,
        tables: tuple[str, ...] = (),
        description: str | None = None,
    ) -> str:
        aid = _add(
            s.custom_analysis, name=f"{self.prefix}-{name}", description=description
        )
        self.analyses[name] = aid
        if sql is not None:
            qid = _add(s.sql_query, sql_full_query=sql)
            self.queries.append(qid)
            _link(s.custom_analysis__sql, analysis_id=aid, sql_query_id=qid)
            for table in tables:
                _link(s.sql_query__table, sql_query_id=qid, table_id=self.tables[table])
        return aid

    def zone(self, name: str, *, table: str) -> str:
        zid = _add(s.zone, name=f"{self.prefix}-{name}")
        self.zones[name] = zid
        _link(s.zone_target, zone_id=zid, table_id=self.tables[table])
        return zid


@pytest.fixture
def world():
    w = World(f"c-{uuid.uuid4().hex[:8]}")
    yield w
    for zone_id in w.zones.values():
        store().query_write(s.zone.delete().where(s.zone.c.id == zone_id))
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name == w.prefix)
    )
    for table in (s.custom_analysis, s.pql_analysis):
        store().query_write(table.delete().where(table.c.name.like(f"{w.prefix}%")))
    for query_id in w.queries:
        store().query_write(s.sql_query.delete().where(s.sql_query.c.id == query_id))


@pytest.fixture
def reset_queue(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[set[str]]:
    """Run scheduler retries only for the test's own pending records."""
    from auto_ontology.ingestion_service import ingest

    names = {world.prefix}
    monkeypatch.setattr(
        ingest,
        "pending_connection_resets",
        lambda: [name for name in conn.pending_connection_resets() if name in names],
    )
    yield names
    for name in names - {world.prefix}:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.name == name)
        )


def _mine(rows, world):
    return [r for r in rows if str(r.get("name", "")).startswith(world.prefix)]


# --------------------------------------------------------------------------
# CustomAnalysis — zone scoping
# --------------------------------------------------------------------------


@pytest.fixture
def scoped(world):
    world.table("orders")
    world.table("secrets")
    world.analysis("inside", sql="SELECT 1", tables=("orders",))
    world.analysis("outside", sql="SELECT 2", tables=("secrets",))
    world.analysis("both", sql="SELECT 3", tables=("orders", "secrets"))
    world.zone_id = world.zone("Sales", table="orders")
    return world


def test_an_analysis_touching_one_out_of_zone_table_is_hidden(scoped) -> None:
    """The SQL text is the payload, so partial visibility leaks a schema."""
    visible = {r["name"] for r in ca.list_custom_analyses(zone_ids=[scoped.zone_id])}
    assert visible == {f"{scoped.prefix}-inside"}


def test_no_zone_ids_means_unscoped_not_empty(scoped) -> None:
    assert len(_mine(ca.list_custom_analyses(None), scoped)) == 3
    assert ca.list_custom_analyses(zone_ids=[]) == []


# --------------------------------------------------------------------------
# CustomAnalysis — reads
# --------------------------------------------------------------------------


def test_an_analysis_with_no_sql_is_invisible_to_the_list(world) -> None:
    world.analysis("orphan")
    world.analysis("real", sql="SELECT 1")
    assert {r["name"] for r in _mine(ca.list_custom_analyses(), world)} == {
        f"{world.prefix}-real"
    }


def test_but_fetch_with_sql_still_returns_it(world) -> None:
    """The one place the statement join is optional.

    The caller asked for specific ids, and a silently absent entry is harder to
    notice than one with an empty ``sql``.
    """
    orphan = world.analysis("orphan")
    rows = ca.fetch_custom_analyses_with_sql([orphan])
    assert rows == [
        {
            "id": orphan,
            "name": f"{world.prefix}-orphan",
            "description": "",
            "sql": "",
        }
    ]


def test_domain_rules_fold_the_sql_into_the_description(world) -> None:
    """The `description` here is a rendered blob, not the column."""
    world.analysis("revenue", sql="SELECT 1", description="how revenue is counted")

    rule = next(
        r for r in ca.fetch_custom_analyses() if r["name"].startswith(world.prefix)
    )
    assert rule == {
        "name": f"{world.prefix}-revenue",
        "description": "how revenue is counted\nSQL: SELECT 1",
    }


def test_a_rule_with_no_description_is_still_a_rule(world) -> None:
    world.analysis("bare", sql="SELECT 1")
    rule = next(
        r for r in ca.fetch_custom_analyses() if r["name"].startswith(world.prefix)
    )
    assert rule["description"] == "SQL: SELECT 1"


def test_find_by_name_excludes_the_analysis_being_edited(world) -> None:
    analysis = world.analysis("revenue", sql="SELECT 1")
    assert ca.find_analysis_by_name(f"{world.prefix}-revenue", analysis) is None
    assert ca.find_analysis_by_name(f"{world.prefix}-revenue", None) == {
        "id": analysis,
        "name": f"{world.prefix}-revenue",
    }


def test_find_by_sql_matches_exact_text_only(world) -> None:
    """Unlike find_attr_by_expression, which normalises. Inherited, not chosen.

    Loosening it here would start rejecting saves that succeed today.
    """
    analysis = world.analysis("revenue", sql="SELECT  1")
    assert ca.find_analysis_by_sql("SELECT  1", None) == {
        "id": analysis,
        "name": f"{world.prefix}-revenue",
    }
    assert ca.find_analysis_by_sql("select 1", None) is None


def test_get_by_id_is_an_existence_check(world) -> None:
    analysis = world.analysis("revenue", sql="SELECT 1")
    assert ca.get_custom_analysis_by_id(analysis) == analysis
    assert ca.get_custom_analysis_by_id("no-such-analysis") is None


def test_tables_from_analyses_nests_columns(world) -> None:
    world.table("orders", columns=("id", "amount"))
    first = world.analysis("one", sql="SELECT 1", tables=("orders",))
    second = world.analysis("two", sql="SELECT 2", tables=("orders",))

    tables = ca.fetch_tables_from_custom_analyses([first, second])
    assert len(tables) == 1
    assert [c["name"] for c in tables[0]["columns"]] == ["id", "amount"]


def test_empty_id_lists_short_circuit() -> None:
    assert ca.fetch_custom_analyses_with_sql([]) == []
    assert ca.fetch_tables_from_custom_analyses([]) == []
    assert pa.fetch_pql_analyses_by_ids([]) == {}


# --------------------------------------------------------------------------
# CustomAnalysis — writes
# --------------------------------------------------------------------------


def test_detaching_sql_leaves_the_statement_alone(world) -> None:
    analysis = world.analysis("revenue", sql="SELECT 1")
    query_id = world.queries[-1]

    ca.detach_existing_sql_edges(analysis)

    assert ca.fetch_custom_analyses_with_sql([analysis])[0]["sql"] == ""
    assert store().query_read(
        select(s.sql_query.c.id).where(s.sql_query.c.id == query_id)
    )


def test_delete_removes_the_analysis_and_its_statement(world) -> None:
    """`DETACH DELETE ca, sql` deleted both, and that is preserved.

    An analysis's statement is not shared — it is parsed from text typed into
    this analysis — so leaving it behind accumulates unreachable rows that still
    surface in query-history reads.
    """
    analysis = world.analysis("revenue", sql="SELECT 1")
    query_id = world.queries[-1]

    ca.delete_custom_analysis_node(analysis)

    assert ca.get_custom_analysis_by_id(analysis) is None
    assert (
        store().query_read(select(s.sql_query.c.id).where(s.sql_query.c.id == query_id))
        == []
    )


def test_delete_cascades_the_link_row(world) -> None:
    analysis = world.analysis("revenue", sql="SELECT 1")
    ca.delete_custom_analysis_node(analysis)
    assert (
        store().query_read(
            select(s.custom_analysis__sql.c.sql_query_id).where(
                s.custom_analysis__sql.c.analysis_id == analysis
            )
        )
        == []
    )


# --------------------------------------------------------------------------
# CustomAnalysis — embedding docs
# --------------------------------------------------------------------------


def test_analysis_doc_text_is_reproduced_exactly(world) -> None:
    """Changing a separator silently invalidates every stored vector."""
    analysis = world.analysis("revenue", sql="SELECT 1", description="total revenue")

    assert ca._custom_analysis_docs(analysis) == [
        {
            "text": (
                f"custom_analysis: {world.prefix}-revenue, "
                f"description: total revenue, sql: SELECT 1"
            ),
            "name": f"{world.prefix}-revenue",
            "label": "CustomAnalysis",
            "id": analysis,
        }
    ]


def test_a_blank_analysis_description_is_omitted(world) -> None:
    analysis = world.analysis("revenue", sql="SELECT 1", description="   ")
    text = ca._custom_analysis_docs(analysis)[0]["text"]
    assert "description:" not in text


# --------------------------------------------------------------------------
# PqlAnalysis
# --------------------------------------------------------------------------


@pytest.fixture
def pql(world):
    pa.upsert_pql_analysis_node(
        str(uuid.uuid4()), f"{world.prefix}-churn", "who will churn", "PREDICT x"
    )
    world.pql_id = pa.find_pql_analysis_by_name(f"{world.prefix}-churn", None)["id"]
    return world


def test_pql_upsert_is_by_id_and_overwrites(pql) -> None:
    """A PUT: every field is assigned, because the conflict checks already ran."""
    pa.upsert_pql_analysis_node(
        pql.pql_id, f"{pql.prefix}-churn", "revised", "PREDICT y"
    )
    rows = [r for r in pa.list_pql_analyses() if r["name"].startswith(pql.prefix)]
    assert rows == [
        {
            "id": pql.pql_id,
            "name": f"{pql.prefix}-churn",
            "description": "revised",
            "pql": "PREDICT y",
        }
    ]


def test_pql_conflict_lookups_exclude_the_row_being_edited(pql) -> None:
    assert pa.find_pql_analysis_by_name(f"{pql.prefix}-churn", pql.pql_id) is None
    assert pa.find_pql_analysis_by_pql("PREDICT x", pql.pql_id) is None
    assert pa.find_pql_analysis_by_pql("PREDICT x", None)["id"] == pql.pql_id


def test_pql_fetch_by_ids_strips_and_defaults(pql) -> None:
    """These go into a prompt, where None would render as the word "None"."""
    pa.upsert_pql_analysis_node(pql.pql_id, f"{pql.prefix}-churn", "  ", " PREDICT x ")
    row = pa.fetch_pql_analyses_by_ids([pql.pql_id])[pql.pql_id]
    assert row["description"] == ""
    assert row["pql"] == "PREDICT x"


def test_pql_delete(pql) -> None:
    pa.delete_pql_analysis_node(pql.pql_id)
    assert pa.get_pql_analysis_by_id(pql.pql_id) is None


def test_pql_docs_embed_the_question_not_the_pql(pql) -> None:
    """Retrieval here is question-to-question; the PQL is payload.

    Embedding the query body would pull the vector toward syntax and away from
    the question a user actually types.
    """
    docs = pa._pql_analysis_docs(pql.pql_id)
    assert docs == [
        {
            "text": f"{pql.prefix}-churn: who will churn",
            "name": f"{pql.prefix}-churn",
            "id": pql.pql_id,
        }
    ]
    assert "PREDICT" not in docs[0]["text"]


def test_a_blank_pql_description_is_omitted(pql) -> None:
    pa.upsert_pql_analysis_node(pql.pql_id, f"{pql.prefix}-churn", "  ", "PREDICT x")
    assert pa._pql_analysis_docs(pql.pql_id)[0]["text"] == f"{pql.prefix}-churn"


# --------------------------------------------------------------------------
# Connections
# --------------------------------------------------------------------------


def test_insert_connection_creates_the_database_if_absent(world) -> None:
    """A connection is normally configured *before* anything is ingested."""
    name = f"{world.prefix}-fresh"
    try:
        result = conn.insert_connection(
            connection='{"host": "db.example", "port": 5432}', database_name=name
        )
        assert result["name"] == name
        assert result["connection"] == {"host": "db.example", "port": 5432}
    finally:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.name == name)
        )


def test_insert_connection_updates_an_existing_database(world) -> None:
    conn.insert_connection(connection='{"host": "first"}', database_name=world.prefix)
    conn.insert_connection(connection='{"host": "second"}', database_name=world.prefix)
    row = store().query_read(
        select(s.catalog_database.c.connection).where(
            s.catalog_database.c.id == world.database
        )
    )[0]
    assert row["connection"] == {"host": "second"}


def test_databases_without_a_connection_are_skipped(world, monkeypatch) -> None:
    """This is "connections", not "databases" — an ingested catalog with no UI
    connection has nothing to return."""
    monkeypatch.setattr(conn, "read_secret", lambda name: None)
    before = conn.list_connections()

    conn.insert_connection(connection='{"host": "db"}', database_name=world.prefix)
    after = conn.list_connections()

    assert {"host": "db"} in after
    assert len(after) == len(before) + 1


def test_a_vault_secret_wins_over_the_stored_connection(world, monkeypatch) -> None:
    conn.insert_connection(connection='{"host": "stored"}', database_name=world.prefix)
    monkeypatch.setattr(
        conn,
        "read_secret",
        lambda name: {"host": "vault"} if name == world.prefix else None,
    )
    assert {"host": "vault"} in conn.list_connections()
    assert {"host": "stored"} not in conn.list_connections()


def test_cleanup_protects_both_versions_after_an_incomplete_vault_update(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = {"type": "sqlite", "file_path": "previous.db"}
    newer = {"type": "sqlite", "file_path": "current.db"}
    # A record written by the pre-revision implementation, which wrote to Vault first.
    store().query_write(
        s.catalog_database.update()
        .where(s.catalog_database.c.name == world.prefix)
        .values(connection=stored, file_revision=None)
    )

    def read(name: str, *, strict: bool = False) -> dict | None:
        return newer if name == world.prefix else None

    monkeypatch.setattr(conn, "read_secret", read)
    assert stored not in conn.list_connections()
    protected = conn.list_connections_for_cleanup()
    assert newer in protected and stored in protected


def test_verify_connectivity_succeeds_against_a_live_store() -> None:
    conn.verify_connectivity()


@pytest.mark.parametrize("replacement", ["same-file", "edited-file", "network"])
def test_confirmed_removal_preserves_a_replaced_source(
    world: World, replacement: str
) -> None:
    name = world.prefix
    original = {"type": "sqlite", "database": name, "file_path": "sales.sqlite"}
    conn.insert_connection(connection=json.dumps(original), database_name=name)

    def version() -> str:
        return next(
            record["_removal_version"]
            for record in conn.list_connections(include_removal_version=True)
            if record.get("database") == name
        )

    confirmed = version()
    if replacement == "edited-file":
        current = {**original, "file_path": "next/sales.sqlite"}
    else:
        conn.clear_connection(database_name=name)
        current = (
            original
            if replacement == "same-file"
            else {"type": "postgresql", "database": name}
        )
    conn.insert_connection(connection=json.dumps(current), database_name=name)
    with pytest.raises(conn.ConnectionVersionChanged, match="changed or was removed"):
        with conn.connection_for_removal(name, expected_version=confirmed):
            pytest.fail("stale confirmation reached the deletion")
    with conn.connection_for_removal(name, expected_version=version()) as live:
        assert live["type"] == current["type"]
    assert conn.connection_removal_state(name) == "present"


@pytest.mark.parametrize(
    ("kind", "field", "before", "after"),
    [
        ("postgresql", "host", "first.invalid", "second.invalid"),
        ("oracle", "ssl_server_cert_dn", "CN=first", "CN=second"),
        ("Oracle", "ssl_ca_file", "Y2EtMQ==", "Y2EtMg=="),
    ],
)
@pytest.mark.parametrize("vault", [False, True])
def test_network_removal_tracks_the_effective_source_without_using_credentials(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    vault: bool,
    kind: str,
    field: str,
    before: str,
    after: str,
) -> None:
    name = world.prefix
    settings = {
        "type": kind,
        "database": name,
        "host": "first.invalid",
        "port": 5432,
        "user": "reader",
        "password": "fixture",
    }

    if kind.lower() == "oracle":
        settings.update(port=1521, protocol="tcps")
    settings[field] = before

    def read_secret(
        database_name: str, *, strict: bool = False
    ) -> dict[str, str | int] | str:
        return dict(settings) if vault and database_name == name else ""

    monkeypatch.setattr(conn, "read_secret", read_secret)

    def write() -> dict[str, object]:
        return conn.insert_connection(
            database_name=name, connection="" if vault else json.dumps(settings)
        )

    def version() -> str:
        return next(
            row["_removal_version"]
            for row in conn.list_connections(include_removal_version=True)
            if row.get("database") == name
        )

    row_id = write()["id"]
    confirmed = version()
    settings["password"] = "rotated-fixture"
    assert write()["id"] == row_id
    assert version() == confirmed
    settings[field] = after
    if not vault:
        assert write()["id"] == row_id
    with pytest.raises(conn.ConnectionVersionChanged):
        with conn.connection_for_removal(name, expected_version=confirmed):
            pytest.fail("a changed network source reached deletion")
    with conn.connection_for_removal(name, expected_version=version()) as current:
        assert current[field] == after
    assert conn.connection_removal_state(name) == "present"


@pytest.mark.parametrize(
    "recreated", [None, {"type": "postgresql", "host": "replacement.invalid"}]
)
@pytest.mark.parametrize("pending_vault", [False, True])
def test_legacy_upsert_cannot_overwrite_a_detached_row(
    world: World, recreated: dict[str, str] | None, pending_vault: bool
) -> None:
    from sqlalchemy.dialects.postgresql import insert
    from sqlalchemy.exc import IntegrityError

    name = world.prefix
    table_id = world.table("preserved")
    conn.clear_connection(database_name=name, delete_vault_secret=pending_vault)
    # The merge-base DAL updates only connection, including JSON null when
    # the legacy API stores its settings in Vault.
    statement = insert(s.catalog_database).values(name=name, connection=recreated)
    with pytest.raises(IntegrityError, match="pending connection removal"):
        store().query_write(
            statement.on_conflict_do_update(
                index_elements=[s.catalog_database.c.name],
                set_={"connection": statement.excluded.connection},
            ).returning(s.catalog_database.c.id)
        )
    assert conn.connection_removal_state(name) == (
        "credential_cleanup_pending" if pending_vault else "detached"
    )
    assert store().query_read(
        select(s.catalog_table.c.id).where(s.catalog_table.c.id == table_id)
    )


def test_cleanup_preserves_an_existing_conflicting_legacy_record(world: World) -> None:
    from auto_ontology.dal.reset import reset_connection_data
    from auto_ontology.infra.connection_work import ConnectionWorkBusy

    name = world.prefix
    table_id = world.table("replacement")
    settings = {"database": name, "type": "postgresql", "host": "replacement.invalid"}
    # A persisted catalog from before the fence may already contain both.
    store().query_write(
        s.catalog_database.update()
        .where(s.catalog_database.c.name == name)
        .values(connection=settings, connection_reset_pending=True)
    )
    assert conn.connection_removal_state(name) == "present"
    with pytest.raises(ConnectionWorkBusy, match="Reconcile the connection"):
        reset_connection_data(name, only_if_detached=True)
    with pytest.raises(ConnectionWorkBusy, match="Reconcile the connection"):
        conn.insert_connection(database_name=name, connection=json.dumps(settings))
    assert store().query_read(
        select(s.catalog_table.c.id).where(s.catalog_table.c.id == table_id)
    )


def test_final_cleanup_rechecks_an_acknowledged_vault_removal(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.dal import reset

    name = world.prefix
    secret = {name: "original fixture"}
    monkeypatch.setattr(reset, "is_vault_configured", lambda: True)
    monkeypatch.setattr(reset, "delete_secrets", lambda key: secret.pop(key, None))
    conn.clear_connection(database_name=name, delete_vault_secret=True)
    reset.finish_pending_vault_delete(name)
    assert name not in secret
    secret[name] = "legacy fixture"

    def unavailable(key: str) -> None:
        raise ConnectionError("Vault unavailable")

    with monkeypatch.context() as down:
        down.setattr(reset, "delete_secrets", unavailable)
        with pytest.raises(ConnectionError):
            reset.reset_connection_data(name, only_if_detached=True)
    assert name in conn.pending_connection_resets()
    assert conn.connection_removal_state(name) == "credential_cleanup_pending"
    assert name in secret
    reset.reset_connection_data(name, only_if_detached=True)
    assert name not in secret
    assert conn.connection_removal_state(name) == "absent"


def test_vault_delete_404_keeps_credential_cleanup_pending(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hvac
    from unittest.mock import Mock
    from auto_ontology.connectors import vault
    from auto_ontology.dal import reset

    client = Mock()
    monkeypatch.setattr(reset, "is_vault_configured", lambda: True)
    monkeypatch.setattr(vault, "is_vault_configured", lambda: True)
    monkeypatch.setattr(vault, "get_client", lambda: client)
    erase = client.secrets.kv.v1.delete_secret
    erase.side_effect = hvac.exceptions.InvalidPath()
    name = world.prefix
    conn.clear_connection(database_name=name, delete_vault_secret=True)
    with pytest.raises(hvac.exceptions.InvalidPath):
        reset.finish_pending_vault_delete(name)
    with pytest.raises(hvac.exceptions.InvalidPath):
        reset.reset_connection_data(name, only_if_detached=True)
    assert conn.connection_removal_state(name) == "credential_cleanup_pending"
    erase.side_effect = None
    reset.finish_pending_vault_delete(name)
    reset.reset_connection_data(name, only_if_detached=True)
    assert conn.connection_removal_state(name) == "absent"


def test_delayed_connection_reset_preserves_a_reused_file(world: World) -> None:
    from auto_ontology.dal.reset import reset_connection_data

    settings = {"type": "sqlite", "file_path": "orders.db", "database": world.prefix}
    first = conn.insert_connection(
        connection=json.dumps(settings), database_name=world.prefix
    )
    world.table("old_orders")
    old_analysis = world.analysis(
        "old-report", sql="select * from old_orders", tables=("old_orders",)
    )
    conn.clear_connection(database_name=world.prefix)
    second = conn.insert_connection(
        connection=json.dumps(settings), database_name=world.prefix
    )
    assert second["file_revision"] != first["file_revision"]
    assert second["id"] != first["id"]
    assert not store().query_read(
        select(s.custom_analysis.c.id).where(s.custom_analysis.c.id == old_analysis)
    )
    result = reset_connection_data(world.prefix, only_if_detached=True)
    assert result.data_rows == result.semantic_rows == 0
    assert conn.current_file_revision(world.prefix) == second["file_revision"]
    assert any(
        row.get("file_path") == "orders.db"
        for row in conn.list_connections_for_cleanup()
    )

    # The direct ingestion reset cannot remove the settings that protect the file.
    reset_connection_data(world.prefix, only_if_detached=False)
    assert conn.current_file_revision(world.prefix) == second["file_revision"]

    conn.clear_connection(database_name=world.prefix)
    reset_connection_data(world.prefix, only_if_detached=True)
    assert not store().query_read(
        s.catalog_database.select().where(s.catalog_database.c.name == world.prefix)
    )


@pytest.mark.parametrize("reuse_name", [True, False], ids=["save", "worker"])
def test_pending_removal_waits_for_transcript_before_cleanup(
    world: World, reuse_name: bool
) -> None:
    from auto_ontology.dal import conversation_uploads, reset
    from auto_ontology.dal.scope_lock import share_scope
    from auto_ontology.infra.connection_work import ConnectionWorkBusy

    name = world.prefix
    settings = {"type": "sqlite", "database": name, "file_path": "replacement.sqlite"}

    def cleanup() -> None:
        if reuse_name:
            conn.insert_connection(database_name=name, connection=json.dumps(settings))
        else:
            reset.reset_connection_data(name, only_if_detached=True)

    with share_scope(name):
        old = conversation_uploads.start_upload(
            database_name=name,
            conversation_id="before-removal",
            file_name="example.json",
            size_bytes=42,
            uploaded_by=None,
            replace=False,
        ).upload
        conn.clear_connection(database_name=name)
        with pytest.raises(ConnectionWorkBusy, match="transcript"):
            cleanup()
        assert conn.connection_removal_state(name) == "detached"
        assert conversation_uploads.finish_ingest(old, turns=1) is not None

    cleanup()
    assert conversation_uploads.get_upload(old["id"]) is None
    assert conn.connection_removal_state(name) == (
        "present" if reuse_name else "absent"
    )


def test_manual_network_reset_commits_catalog_deletion_before_vectors(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock
    from auto_ontology.dal import reset

    network = {"type": "postgresql", "host": "local", "database": world.prefix}
    conn.insert_connection(connection=json.dumps(network), database_name=world.prefix)
    monkeypatch.setattr(
        reset, "_delete_data_vectors", Mock(side_effect=RuntimeError("unavailable"))
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        reset.reset_connection_data(world.prefix, only_if_detached=False)
    assert not store().query_read(
        select(s.catalog_database.c.id).where(s.catalog_database.c.name == world.prefix)
    )


def test_network_credentials_and_sso_can_change_during_ingestion(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock
    from auto_ontology.infra.connection_work import (
        ConnectionWorkBusy,
        try_connection_work_lock,
    )
    from auto_ontology.server.connections import service

    settings = {
        "type": "databricks",
        "database": world.prefix,
        "host": "local",
        "password": "old-fixture",
    }
    conn.insert_connection(database_name=world.prefix, connection=json.dumps(settings))
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)
    ingest = Mock()
    monkeypatch.setattr(service, "trigger_ingest", ingest)
    with try_connection_work_lock(world.prefix) as acquired:
        assert acquired
        settings["password"] = "rotated-fixture"
        service.update_connection(database_name=world.prefix, connection=settings)
        service.set_sso_federation(database_name=world.prefix, enabled=True)
        with pytest.raises(ConnectionWorkBusy):
            service.update_connection(
                database_name=world.prefix,
                connection={**settings, "schemas": ["sales"]},
            )
    ingest.assert_not_called()
    assert {**settings, "sso_federation": True} in conn.list_connections()


def test_oracle_default_owner_change_waits_for_active_ingest(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock
    from auto_ontology.infra.connection_work import (
        ConnectionWorkBusy,
        try_connection_work_lock,
    )
    from auto_ontology.server.connections import service

    settings = {
        "type": "oracle",
        "database": world.prefix,
        "user": "HR",
        "password": "initial",
    }
    conn.insert_connection(database_name=world.prefix, connection=json.dumps(settings))
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)
    ingest = Mock()
    monkeypatch.setattr(service, "trigger_ingest", ingest)
    rotated = {**settings, "password": "rotated"}
    new_owner = {**rotated, "user": "SALES"}
    with try_connection_work_lock(world.prefix) as acquired:
        assert acquired
        service.update_connection(database_name=world.prefix, connection=rotated)
        with pytest.raises(ConnectionWorkBusy):
            service.update_connection(database_name=world.prefix, connection=new_owner)
        assert rotated in conn.list_connections()
        ingest.assert_not_called()
    service.update_connection(database_name=world.prefix, connection=new_owner)
    ingest.assert_called_once_with(new_owner)


def test_interrupted_vault_removal_is_completed_before_name_reuse(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock
    from auto_ontology.dal import reset
    from auto_ontology.server.connections import service

    secrets = {world.prefix: {"type": "postgresql", "database": world.prefix}}
    conn.insert_connection(database_name=world.prefix, connection="")
    monkeypatch.setattr(conn, "read_secret", lambda name, **kw: secrets.get(name, ""))
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    monkeypatch.setattr(reset, "is_vault_configured", lambda: True)
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)
    monkeypatch.setattr(service, "trigger_reset", Mock())
    world.table("previous_orders")
    analysis = world.analysis(
        "report", sql="select * from previous_orders", tables=("previous_orders",)
    )

    def interrupted(name: str) -> None:
        assert name in conn.pending_connection_resets()
        secrets.pop(name)
        raise ConnectionError("Vault acknowledgment unavailable")

    monkeypatch.setattr(reset, "delete_secrets", interrupted)
    assert service.delete_connection(world.prefix) == {
        "database_name": world.prefix,
        "credential_cleanup_pending": True,
    }
    # The first response can be lost after the catalog commit. Repeating the
    # request reports the marker without deleting the secret a second time.
    assert conn.connection_removal_state(world.prefix) == "credential_cleanup_pending"
    assert service.delete_connection(world.prefix) == {
        "database_name": world.prefix,
        "credential_cleanup_pending": True,
    }
    assert world.prefix in conn.pending_connection_resets()
    assert not any(
        row.get("database") == world.prefix for row in conn.list_connections()
    )
    retry = Mock()
    monkeypatch.setattr(reset, "delete_secrets", retry)
    conn.insert_connection(
        database_name=world.prefix,
        create_only=True,
        connection=json.dumps(
            {"type": "sqlite", "file_path": "orders.sqlite", "database": world.prefix}
        ),
    )
    retry.assert_called_once_with(world.prefix)
    assert not store().query_read(
        select(s.custom_analysis.c.id).where(s.custom_analysis.c.id == analysis)
    )
    assert world.prefix not in conn.pending_connection_resets()
    assert conn.connection_removal_state(world.prefix) == "present"
    reset.finish_pending_vault_delete(world.prefix)
    retry.assert_called_once_with(world.prefix)


@pytest.mark.usefixtures("reset_queue")
def test_upgraded_scheduler_retries_vault_before_finishing_a_deferred_removal(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock
    import httpx
    from auto_ontology.dal import reset
    from auto_ontology.ingestion_service import ingest
    from auto_ontology.server.connections import service
    from auto_ontology.server.ingestion import proxy

    name = world.prefix
    credentials = {name: {"type": "postgresql", "database": name}}
    conn.insert_connection(database_name=name, connection="")
    monkeypatch.setattr(conn, "read_secret", lambda key, **kw: credentials.get(key, ""))
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    monkeypatch.setattr(reset, "is_vault_configured", lambda: True)
    monkeypatch.setattr(service, "_refresh_connection_caches", Mock())
    monkeypatch.setattr(
        reset,
        "delete_secrets",
        Mock(side_effect=PermissionError("Vault is unavailable")),
    )
    legacy = Mock(return_value=httpx.Response(404))
    monkeypatch.setattr(proxy.httpx, "post", legacy)

    assert service.delete_connection(name) == {
        "database_name": name,
        "credential_cleanup_pending": True,
    }
    assert legacy.call_args.args[0].endswith("/ingest/cleanup-detached")
    # A failed retry must preserve both the credential and its cleanup record.
    ingest.retry_detached_resets()
    assert name in credentials
    assert conn.connection_removal_state(name) == "credential_cleanup_pending"

    monkeypatch.setattr(reset, "delete_secrets", credentials.pop)
    ingest.retry_detached_resets()
    assert name not in credentials
    assert conn.connection_removal_state(name) == "absent"


@pytest.mark.parametrize("kind", ["postgresql", "sqlite"])
def test_verified_removal_can_erase_an_unreadable_credential_for_a_known_connection(
    world: World, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    from unittest.mock import Mock
    from auto_ontology.dal import reset
    from auto_ontology.server.connections import service

    name = world.prefix
    conn.insert_connection(
        connection=json.dumps({"type": kind, "database": name}), database_name=name
    )
    denied_read = Mock(side_effect=PermissionError("Vault denies reads"))
    monkeypatch.setattr(conn, "read_secret", denied_read)
    monkeypatch.setattr(service, "read_secret", denied_read)
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    monkeypatch.setattr(reset, "is_vault_configured", lambda: True)
    erased = Mock()
    monkeypatch.setattr(reset, "delete_secrets", erased)
    monkeypatch.setattr(service, "_refresh_connection_caches", Mock())
    monkeypatch.setattr(service, "trigger_reset", Mock())

    denied_grant = Mock(side_effect=PermissionError("Management permission required"))
    with pytest.raises(PermissionError, match="Management permission"):
        service.delete_connection(name, authorize_file=denied_grant)
    assert conn.connection_removal_state(name) == "present"
    erased.assert_not_called()

    grant = Mock()
    assert service.delete_connection(name, authorize_file=grant) == {
        "database_name": name,
        "credential_cleanup_pending": True,
    }
    grant.assert_called()
    erased.assert_called_once_with(name)
    assert conn.connection_removal_state(name) == "credential_cleanup_pending"


def test_vault_only_row_with_unreadable_identity_stays_attached(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock
    from auto_ontology.server.connections import service

    conn.insert_connection(database_name=world.prefix, connection="")
    monkeypatch.setattr(
        conn, "read_secret", Mock(side_effect=PermissionError("Vault denies reads"))
    )
    with pytest.raises(PermissionError, match="Vault denies reads"):
        service.delete_connection(world.prefix, authorize_file=Mock())
    assert conn.connection_removal_state(world.prefix) == "present"


def test_aborted_vault_successor_is_cleaned_before_a_successful_retry(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal import reset

    name = world.prefix
    old = {"type": "postgresql", "database": name, "user": "original"}
    new = {**old, "user": "replacement"}
    secrets = {name: old}
    conn.insert_connection(database_name=name, connection="")
    monkeypatch.setattr(conn, "read_secret", lambda key, **kwargs: secrets.get(key, ""))
    monkeypatch.setattr(reset, "is_vault_configured", lambda: True)
    monkeypatch.setattr(reset, "delete_secrets", lambda key: secrets.pop(key, None))
    conn.clear_connection(database_name=name, delete_vault_secret=True)

    def interrupted_write() -> None:
        secrets[name] = new
        raise ConnectionError("lost acknowledgment")

    with pytest.raises(ConnectionError, match="lost acknowledgment"):
        conn.insert_connection(
            database_name=name,
            connection="",
            create_only=True,
            write_credentials=interrupted_write,
        )
    assert new not in conn.list_connections()
    assert name in conn.pending_connection_resets()
    reset.reset_connection_data(name, only_if_detached=True)
    assert name not in secrets
    conn.insert_connection(
        database_name=name,
        connection="",
        create_only=True,
        write_credentials=lambda: secrets.update({name: new}),
    )
    reset.finish_pending_vault_delete(name)
    reset.reset_connection_data(name, only_if_detached=True)
    assert secrets[name] == new and new in conn.list_connections()


def test_network_ingestion_is_fenced_from_a_managed_successor(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace
    from unittest.mock import Mock
    from auto_ontology.infra.connection_work import ConnectionWorkBusy
    from auto_ontology.ingestion_service import ingest

    network = {"type": "postgresql", "host": "local", "database": world.prefix}
    conn.insert_connection(connection=json.dumps(network), database_name=world.prefix)
    source = SimpleNamespace(
        database_name=world.prefix, catalog_connection_name=world.prefix
    )
    settings = {"type": "sqlite", "file_path": "orders.db", "database": world.prefix}
    started, release = Event(), Event()

    def index(_: object) -> None:
        started.set()
        assert release.wait(20)

    monkeypatch.setattr(ingest, "_run_ingest", index)
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(ingest.run_ingest, source)
        try:
            assert started.wait(20)
            conn.clear_connection(database_name=world.prefix)
            with pytest.raises(ConnectionWorkBusy):
                conn.insert_connection(
                    database_name=world.prefix, connection=json.dumps(settings)
                )
        finally:
            release.set()
        assert worker.result()
    late = Mock()
    monkeypatch.setattr(ingest, "_run_ingest", late)
    assert not ingest.run_ingest(source)
    conn.insert_connection(database_name=world.prefix, connection=json.dumps(settings))
    assert not ingest.run_ingest(source)
    assert not ingest.run_ingest(SimpleNamespace(database_name=world.prefix))
    late.assert_not_called()


@pytest.mark.usefixtures("reset_queue")
def test_failed_vector_reset_is_retried_without_vault_or_a_live_connection(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock
    from auto_ontology.dal import reset
    from auto_ontology.ingestion_service.ingest import retry_detached_resets

    conn.clear_connection(database_name=world.prefix)
    vectors = Mock(side_effect=RuntimeError("pgvector unavailable"))
    monkeypatch.setattr(reset, "_delete_data_vectors", vectors)
    with pytest.raises(RuntimeError, match="pgvector unavailable"):
        reset.reset_connection_data(world.prefix, only_if_detached=True)
    assert world.prefix in conn.pending_connection_resets()
    vectors.side_effect = None
    vectors.return_value = 0
    retry_detached_resets()
    assert world.prefix not in conn.pending_connection_resets()
    assert not store().query_read(
        s.catalog_database.select().where(s.catalog_database.c.name == world.prefix)
    )


def test_pending_reset_leaves_a_recreated_vault_only_connection_alone(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock
    from auto_ontology.dal import reset

    conn.clear_connection(database_name=world.prefix)
    assert world.prefix in conn.pending_connection_resets()
    conn.insert_connection(connection="", database_name=world.prefix)
    assert world.prefix not in conn.pending_connection_resets()
    delete_vectors = Mock()
    monkeypatch.setattr(reset, "_delete_data_vectors", delete_vectors)
    reset.reset_connection_data(world.prefix, only_if_detached=True)
    delete_vectors.assert_not_called()
    assert store().query_read(
        s.catalog_database.select().where(s.catalog_database.c.name == world.prefix)
    )


def test_busy_file_save_preserves_reference_and_does_not_block_other_resets(
    world: World,
    reset_queue: set[str],
) -> None:
    from auto_ontology.infra.connection_work import (
        try_connection_work_lock,
        ConnectionWorkBusy,
    )
    from auto_ontology.ingestion_service.ingest import retry_detached_resets

    other = world.prefix + "-other"

    reset_queue.add(other)

    def save(name: str, path: str) -> dict:
        return conn.insert_connection(
            connection=json.dumps(
                {"type": "sqlite", "database": name, "file_path": path}
            ),
            database_name=name,
        )

    first = save(world.prefix, "first.sqlite")
    save(other, "other.sqlite")
    conn.clear_connection(database_name=other)
    with try_connection_work_lock(world.prefix):
        with pytest.raises(ConnectionWorkBusy, match="retry the save"):
            save(world.prefix, "second.sqlite")
        assert conn.current_file_revision(world.prefix) == first["file_revision"]
        conn.clear_connection(database_name=world.prefix)
        retry_detached_resets()
        assert world.prefix in conn.pending_connection_resets()
        assert other not in conn.pending_connection_resets()
    retry_detached_resets()
    assert world.prefix not in conn.pending_connection_resets()


def test_failed_reuse_cannot_publish_vault_credentials(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock
    from auto_ontology.dal.reset import reset_connection_data

    conn.clear_connection(database_name=world.prefix)
    secret = {"database": world.prefix, "type": "postgresql"}
    monkeypatch.setattr(
        conn, "read_secret", lambda name: secret if name == world.prefix else None
    )
    assert secret not in conn.list_connections()
    publish = Mock()
    monkeypatch.setattr(
        conn,
        "reset_connection_data",
        Mock(side_effect=RuntimeError("cleanup interrupted")),
    )
    with pytest.raises(RuntimeError, match="cleanup interrupted"):
        conn.insert_connection(
            connection="", database_name=world.prefix, write_credentials=publish
        )
    publish.assert_not_called()
    assert world.prefix in conn.pending_connection_resets()
    monkeypatch.setattr(conn, "reset_connection_data", reset_connection_data)
    conn.insert_connection(
        connection="", database_name=world.prefix, write_credentials=publish
    )
    publish.assert_called_once_with()
    assert secret in conn.list_connections()


def test_chat_catalog_requires_the_admitted_managed_revision(world: World) -> None:
    from types import SimpleNamespace
    from auto_ontology.dal import datasources as ds
    from auto_ontology.dal.datasources import fetch_tables_by_ids
    from auto_ontology.retrieval.text_to_sql.react.catalog import _in_database

    tid = world.table("sales")
    settings = {"type": "sqlite", "database": world.prefix, "file_path": "sales.sqlite"}
    rev = conn.insert_connection(
        connection=json.dumps(settings), database_name=world.prefix
    )["file_revision"]
    assert fetch_tables_by_ids([tid]) == []
    assert not ds.fetch_tables_for_schema(world.schema)
    assert not ds.fetch_schemas_for_database(world.database)
    assert not ds.fetch_columns_for_table(tid)
    assert ds.count_columns_for_table(tid) == 0
    assert world.schema not in ds.fetch_all_schema_ids()
    assert not ds.fetch_table_column_names(world.prefix)
    conn.finish_file_ingest(world.prefix, rev)
    assert not conn.begin_file_ingest(world.prefix, rev)
    assert ds.fetch_tables_for_schema(world.schema)[0]["file_revision"] == rev
    assert ds.fetch_schemas_for_database(world.database)["schemas_count"] == 1
    assert ds.count_columns_for_table(tid) == 1
    (table,) = fetch_tables_by_ids([tid])
    for target in (None, world.prefix):
        ctx = SimpleNamespace(database_name=target, connectors=[])
        assert not _in_database(ctx, table)
        connector = SimpleNamespace(database_name=world.prefix, file_revision="old")
        ctx.connectors.append(connector)
        assert not _in_database(ctx, table)
        connector.file_revision = rev
        assert _in_database(ctx, table)
    conn.clear_connection(database_name=world.prefix)
    assert fetch_tables_by_ids([tid]) == []
    assert not ds.fetch_tables_for_schema(world.schema)
    assert not ds.fetch_schemas_for_database(world.database)
    assert not ds.fetch_columns_for_table(tid)
    assert ds.count_columns_for_table(tid) == 0
    assert world.schema not in ds.fetch_all_schema_ids()
    assert not ds.fetch_table_column_names(world.prefix)


def test_case_variant_creates_share_a_reservation_across_transactions(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from auto_ontology.infra.connection_work import ConnectionWorkBusy

    publishing, release = Event(), Event()
    network = {"database": world.prefix, "type": "postgresql"}
    alias = world.prefix.upper()
    file = {"database": alias, "type": "sqlite", "file_path": f"{alias}.sqlite"}
    vault = {}
    monkeypatch.setattr(conn, "read_secret", lambda name, **_: vault.get(name))

    def publish() -> None:
        publishing.set()
        assert release.wait(15)
        vault[world.prefix] = network

    def save_file() -> None:
        conn.insert_connection(
            database_name=alias, connection=json.dumps(file), create_only=True
        )

    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(
            conn.insert_connection,
            database_name=world.prefix,
            connection="",
            write_credentials=publish,
            create_only=True,
        )
        try:
            assert publishing.wait(15)
            with pytest.raises(ConnectionWorkBusy, match="being saved"):
                save_file()
        finally:
            release.set()
        writer.result()
    with pytest.raises(ConnectionWorkBusy, match="already exists"):
        save_file()
    assert network in conn.list_connections()
    assert not store().query_read(
        select(s.catalog_database.c.id).where(s.catalog_database.c.name == alias)
    )


def test_stale_network_update_cannot_overwrite_a_managed_replacement(
    world: World,
) -> None:
    from unittest.mock import Mock
    from auto_ontology.infra.connection_work import ConnectionWorkBusy

    network = {"type": "postgresql", "database": world.prefix, "host": "local"}
    conn.insert_connection(
        connection=json.dumps(network), database_name=world.prefix, create_only=True
    )
    conn.clear_connection(database_name=world.prefix)
    file_settings = {
        "type": "sqlite",
        "database": world.prefix,
        "file_path": "orders.sqlite",
    }
    replacement = conn.insert_connection(
        connection=json.dumps(file_settings),
        database_name=world.prefix,
        create_only=True,
    )
    publish = Mock()
    with pytest.raises(ConnectionWorkBusy, match="changed"):
        conn.insert_connection(
            connection="",
            database_name=world.prefix,
            expected_connection=network,
            write_credentials=publish,
        )
    with pytest.raises(ConnectionWorkBusy, match="already exists"):
        conn.insert_connection(
            connection="",
            database_name=world.prefix,
            create_only=True,
            write_credentials=publish,
        )
    publish.assert_not_called()
    assert conn.current_file_revision(world.prefix) == replacement["file_revision"]


@pytest.mark.parametrize("kind", ["sqlite", "duckdb"])
def test_shared_file_refreshes_changed_bytes_at_the_same_path(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    import sqlite3
    from contextlib import closing
    from unittest.mock import Mock

    import duckdb

    from auto_ontology.connectors.registry import create_connector
    from auto_ontology.connectors.connection_string_factory import (
        build_connection_string,
    )
    from auto_ontology.ingestion_service import ingest
    from auto_ontology.server.connections import service

    source = tmp_path / f"{world.prefix}.{kind}"
    settings = {"type": kind, "file_path": source.name, "database": world.prefix}
    url = build_connection_string(settings)
    connect = sqlite3.connect if kind == "sqlite" else duckdb.connect
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)
    notify_worker = Mock()
    monkeypatch.setattr(service, "trigger_ingest", notify_worker)
    index = Mock()
    monkeypatch.setattr(ingest, "_run_ingest", index)

    def write(sql: str) -> None:
        with closing(connect(str(source))) as db:
            db.execute(sql)
            db.commit()

    def refresh() -> bool:
        with create_connector(url) as connector:
            connector.file_revision = conn.current_file_revision(world.prefix)
            return ingest.run_ingest(connector)

    write("CREATE TABLE orders (id INTEGER)")
    service.create_connection(connection=settings)
    first = conn.current_file_revision(world.prefix)
    assert refresh()
    assert not refresh()
    notify_worker.reset_mock()
    service.update_connection(database_name=world.prefix, connection=settings)
    notify_worker.assert_not_called()
    assert conn.file_ingestion_revisions()[world.prefix] == (first, first)

    write("INSERT INTO orders VALUES (1)")
    assert refresh()
    second = conn.current_file_revision(world.prefix)
    assert second != first
    assert conn.file_ingestion_revisions()[world.prefix] == (second, second)
    assert not refresh()

    write("INSERT INTO orders VALUES (2)")
    service.update_connection(database_name=world.prefix, connection=settings)
    notify_worker.assert_called_once()
    third = conn.current_file_revision(world.prefix)
    assert third != second
    assert conn.file_ingestion_revisions()[world.prefix] == (third, second)
    assert refresh()
    assert index.call_count == 3


@pytest.mark.parametrize("failure", ["classifier", "partial", "propagation"])
def test_enabled_pii_pass_must_finish_before_a_file_is_published(
    world: World, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    import pandas as pd
    from auto_ontology.ingestion_service import ingest
    from auto_ontology.pii_detection.service import PiiTaggingResult

    table = world.table("orders", ("contact_email",))
    column = store().query_read(
        select(s.catalog_column.c.id).where(s.catalog_column.c.table_id == table)
    )[0]
    settings = {
        "type": "sqlite",
        "file_path": "orders.sqlite",
        "database": world.prefix,
    }
    revision = conn.insert_connection(
        connection=json.dumps(settings), database_name=world.prefix
    )["file_revision"]
    source = SimpleNamespace(database_name=world.prefix, file_revision=revision)
    columns = pd.DataFrame(
        [{"id": column["id"], "column_name": "contact_email", "table_name": "orders"}]
    )
    catalog = Mock(return_value=(pd.DataFrame([{"id": table}]), columns))
    monkeypatch.setattr(ingest, "ingest_catalog", catalog)
    monkeypatch.setattr(ingest, "get_embed_params", lambda: None)
    monkeypatch.setattr(ingest, "is_flag_enabled", lambda key: True)
    monkeypatch.setattr(ingest, "sync_catalog_embeddings", lambda *args, **kw: 0)
    detect = Mock(
        return_value=PiiTaggingResult(
            scanned=1, processed=0 if failure == "partial" else 1
        )
    )
    if failure == "classifier":
        detect.side_effect = RuntimeError("classifier unavailable")
    propagate = Mock(return_value=failure != "propagation")
    monkeypatch.setattr(ingest, "detect_and_tag_pii", detect)
    monkeypatch.setattr(ingest, "run_pii_propagation", propagate)
    with pytest.raises(RuntimeError):
        ingest.run_ingest(source)
    propagate.assert_called_once_with(world.prefix, required_database=world.prefix)
    assert conn.file_ingestion_revisions()[world.prefix] == (revision, None)
    detect.side_effect = None
    detect.return_value = PiiTaggingResult(scanned=1, processed=1)
    propagate.return_value = True
    assert ingest.run_ingest(source, scheduled=True)
    assert conn.file_ingestion_revisions()[world.prefix] == (revision, revision)
    detect.reset_mock()
    propagate.reset_mock()
    assert not ingest.run_ingest(source)
    detect.assert_not_called()
    assert not ingest.run_ingest(source, scheduled=True)
    propagate.assert_called_once_with(world.prefix, required_database=world.prefix)
    (retry_frame,) = detect.call_args.args
    assert retry_frame["column_name"].tolist() == ["contact_email"]
    assert set(retry_frame.columns) == {
        "id",
        "table_name",
        "column_name",
        "description",
    }
    assert catalog.call_count == 2
    assert conn.file_ingestion_revisions()[world.prefix] == (revision, revision)


def test_empty_file_replaces_previous_catalog_and_vectors(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    import pandas as pd
    from auto_ontology.catalog.store.schemas import get_schemas_ids_and_names
    from auto_ontology.ingestion_service import ingest

    settings = {"type": "sqlite", "database": world.prefix, "file_path": "empty.sqlite"}
    revision = conn.insert_connection(
        connection=json.dumps(settings), database_name=world.prefix
    )["file_revision"]
    assert get_schemas_ids_and_names(database_name=world.prefix)
    monkeypatch.setattr(ingest, "get_embed_params", lambda: None)
    monkeypatch.setattr(ingest, "is_flag_enabled", lambda key: False)
    monkeypatch.setattr(
        ingest, "ingest_catalog", lambda source: (pd.DataFrame(), pd.DataFrame())
    )
    vectors = Mock()
    monkeypatch.setattr(ingest, "get_data_vdb", lambda: vectors)
    ingest.run_ingest(
        SimpleNamespace(database_name=world.prefix, file_revision=revision)
    )
    vectors.delete_by_database.assert_called_once_with(world.prefix)
    assert not get_schemas_ids_and_names(database_name=world.prefix)
    assert conn.current_file_revision(world.prefix) == revision
    assert any(
        row.get("database") == world.prefix and row["file_ingest_pending"] is False
        for row in conn.list_connections()
    )


def test_only_successful_ingestion_of_the_saved_revision_clears_pending(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from auto_ontology.ingestion_service import ingest

    def save(path: str) -> str:
        settings = {"type": "duckdb", "database": world.prefix, "file_path": path}
        return conn.insert_connection(
            connection=json.dumps(settings), database_name=world.prefix
        )["file_revision"]

    def pending() -> bool:
        return next(
            row["file_ingest_pending"]
            for row in conn.list_connections()
            if row.get("database") == world.prefix
        )

    first = save("one.db")
    second = save("two.db")
    worker = Mock(side_effect=RuntimeError("worker unavailable"))
    monkeypatch.setattr(ingest, "_run_ingest", worker)
    source = SimpleNamespace(database_name=world.prefix, file_revision=second)
    ingest.run_ingest(SimpleNamespace(database_name=world.prefix, file_revision=first))
    worker.assert_not_called()
    with pytest.raises(RuntimeError, match="worker unavailable"):
        ingest.run_ingest(source)
    assert pending()
    assert save("two.db") == second
    worker.side_effect = None
    ingest.run_ingest(source)
    assert not pending()
    assert save("two.db") == second and not pending()
    third = save("three.db")
    conn.finish_file_ingest(world.prefix, second)
    assert third != second and pending()


def test_standing_pii_rule_withholds_file_samples_before_publication(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import pandas as pd
    from sqlalchemy import case
    from auto_ontology.dal import rules, tags
    from auto_ontology.ingestion_service import ingest
    from auto_ontology.utils import catalog_embed_sync
    from auto_ontology.utils.embedding import EmbedParams
    from auto_ontology.server.rules import service as rule_service

    settings = {"type": "sqlite", "database": world.prefix, "file_path": "sales.sqlite"}
    revision = conn.insert_connection(
        database_name=world.prefix, connection=json.dumps(settings)
    )["file_revision"]
    source = SimpleNamespace(database_name=world.prefix, file_revision=revision)
    pii_name = "private" + world.database.replace("-", "")
    table = world.table("orders", (pii_name, "title"))
    columns = store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.table_id == table)
        .values(
            sample_values=case(
                (s.catalog_column.c.name == pii_name, '["private sample"]'),
                else_='["public sample"]',
            )
        )
        .returning(s.catalog_column.c.id, s.catalog_column.c.name)
    )
    column_frame = pd.DataFrame(
        [
            {
                "id": col["id"],
                "column_name": col["name"],
                "table_name": "orders",
                "sample_values": [
                    "private sample" if col["name"] == pii_name else "public sample"
                ],
            }
            for col in columns
        ]
    )
    tables = pd.DataFrame([{"id": table, "table_name": "orders"}])
    monkeypatch.setattr(
        ingest, "ingest_catalog", lambda _: (tables, column_frame.copy())
    )
    monkeypatch.setattr(ingest, "is_flag_enabled", lambda _: False)
    seen = []

    def embed(
        records: list[dict], params: EmbedParams, *, label: str
    ) -> list[list[dict]]:
        assert conn.file_ingestion_revisions()[label] == (revision, None)
        for record in records:
            seen.append(record["text"])
            record["metadata"]["embedding"] = [0.5]
        return [records]

    monkeypatch.setattr(catalog_embed_sync, "batch_embed_chunks", embed)
    vectors = Mock()
    vectors.fetch_rows_for_diff.return_value = {}
    vectors.run.side_effect = lambda batch, *, upsert: len(batch[0])
    monkeypatch.setattr(catalog_embed_sync, "get_data_vdb", lambda: vectors)
    pii = tags.get_or_create_tag(name=tags.PII_TAG_NAME)
    created: list[str] = []
    created_tags: list[str] = []

    def create_tag(suffix: str) -> str:
        tag_id = tags.create_tag(name=f"{world.prefix}-{suffix}")["id"]
        created_tags.append(tag_id)
        return tag_id

    def save(name: str, term: str, output: str, **filters: list[str]) -> None:
        created.append(
            rules.create_rule(
                name=f"{world.prefix}-{name}",
                search_term=term,
                text_match_option="contains",
                filters={"objects": ["Column"], **filters},
                tags=[output],
                created_by="test",
            )
        )

    try:
        first = create_tag("initial")
        second = create_tag("reviewed")
        unrelated = create_tag("unrelated")
        # The protected rule sorts before its two prerequisites. The reverse
        # edge exercises a seeded cycle without relying on rule name order.
        save("a", pii_name, pii["id"], tags=[second], data=[world.database])
        save("b", pii_name, second, tags=[first], data=[world.schema])
        save("c", pii_name, first)
        save("d", pii_name, first, tags=[second])
        # Neither an invalid search scoped to another database, nor an
        # invalid label outside the prerequisite chain, can block this file.
        save("foreign", "", pii["id"], data=[str(uuid.uuid4())])
        save("unrelated", "", unrelated)
        with monkeypatch.context() as failure:
            failure.setattr(
                rule_service,
                "_apply_one",
                Mock(side_effect=RuntimeError("interrupted")),
            )
            with pytest.raises(RuntimeError, match="interrupted"):
                ingest.run_ingest(source)
        assert conn.file_ingestion_revisions()[world.prefix] == (revision, None)
        assert not seen
        assert ingest.run_ingest(source, scheduled=True)
        assert conn.file_ingestion_revisions()[world.prefix] == (revision, revision)
        profiles = store().query_read(
            select(s.catalog_column.c.name, s.catalog_column.c.sample_values).where(
                s.catalog_column.c.table_id == table
            )
        )
        assert {row["name"]: row["sample_values"] for row in profiles} == {
            pii_name: None,
            "title": '["public sample"]',
        }
        assert all("private sample" not in text for text in seen)
        assert any("public sample" in text for text in seen)
    finally:
        for rule_id in created:
            rules.delete_rule(rule_id)
        for tag_id in created_tags:
            tags.delete_tag(tag_id)


@pytest.mark.parametrize("kind", ["sqlite", "duckdb"])
def test_manual_reset_preserves_an_active_operator_file(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    import sqlite3
    from contextlib import closing
    from unittest.mock import Mock
    import duckdb
    from auto_ontology.connectors.connection_string_factory import (
        build_connection_string,
    )
    from auto_ontology.dal import reset

    path = tmp_path / f"{world.prefix}.{kind}"
    with closing(
        (duckdb.connect if kind == "duckdb" else sqlite3.connect)(str(path))
    ) as db:
        db.execute("CREATE TABLE orders (id INTEGER)")
        db.commit()
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        build_connection_string({"type": kind, "file_path": path.name}),
    )
    monkeypatch.setattr(conn, "list_connections", lambda: [])
    data = Mock(return_value=0)
    semantic = Mock(return_value=0)
    monkeypatch.setattr(reset, "_delete_data_vectors", data)
    monkeypatch.setattr(reset, "_delete_semantic_vectors", semantic)
    table = world.table("orders")

    def has_table() -> bool:
        return bool(
            store().query_read(
                select(s.catalog_table.c.id).where(s.catalog_table.c.id == table)
            )
        )

    for detached in (False, True):
        reset.reset_connection_data(world.prefix, only_if_detached=detached)
        assert has_table()
    data.assert_not_called()
    semantic.assert_not_called()
    monkeypatch.delenv("CONNECTION_STRINGS")
    reset.reset_connection_data(world.prefix, only_if_detached=False)
    assert not has_table()
    data.assert_called_once_with(world.prefix)
    semantic.assert_called_once_with(world.prefix)
    assert path.is_file()


@pytest.mark.parametrize("interruption", ["embedding", "inspection"])
def test_enabling_detection_rebuilds_a_sample_bearing_published_file_index(
    world: World, monkeypatch: pytest.MonkeyPatch, interruption: str
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    import pandas as pd
    from auto_ontology.dal import tags
    from auto_ontology.ingestion_service import ingest
    from auto_ontology.utils import catalog_embed_sync
    from auto_ontology.utils.embedding import EmbedParams
    from auto_ontology.pii_detection.service import PiiTaggingResult

    settings = {
        "type": "sqlite",
        "database": world.prefix,
        "file_path": "orders.sqlite",
    }
    rev = conn.insert_connection(
        database_name=world.prefix, connection=json.dumps(settings)
    )["file_revision"]
    table = world.table("orders", ("contact",))
    (row,) = store().query_read(
        select(s.catalog_column.c.id).where(s.catalog_column.c.table_id == table)
    )
    column = row["id"]
    source = SimpleNamespace(database_name=world.prefix, file_revision=rev)
    conn.finish_file_ingest(world.prefix, rev)
    texts = {column: "contact, sample_values: private sample"}
    vdb = Mock()
    vdb.ids_with_content_containing.side_effect = lambda ids, marker: [
        i for i in ids if marker in texts.get(i, "")
    ]
    vdb.delete_by_database.side_effect = lambda name: texts.clear()

    def write(records: list[list[dict]], *, upsert: bool) -> int:
        assert upsert
        for record in records[0]:
            m = record["metadata"]
            texts[m["id"]] = m["content"]
        return len(records[0])

    vdb.run.side_effect = write
    vdb.fetch_rows_for_diff.return_value = {}
    monkeypatch.setattr(ingest, "get_data_vdb", lambda: vdb)
    monkeypatch.setattr(catalog_embed_sync, "get_data_vdb", lambda: vdb)
    monkeypatch.setattr(ingest, "is_flag_enabled", lambda key: True)
    frame = pd.DataFrame(
        [
            {
                "id": column,
                "column_name": "contact",
                "table_name": "orders",
                "sample_values": ["private sample"],
            }
        ]
    )
    monkeypatch.setattr(
        ingest,
        "ingest_catalog",
        lambda _: (pd.DataFrame([{"id": table, "table_name": "orders"}]), frame.copy()),
    )

    def classify(columns: pd.DataFrame) -> PiiTaggingResult:
        assert conn.file_ingestion_revisions()[world.prefix] == (rev, None)
        assert not texts
        pii = tags.get_or_create_tag(name=tags.PII_TAG_NAME)
        tags.attach_tag(tag_id=pii["id"], kind=tags.TARGET_COLUMN, item_id=column)
        return PiiTaggingResult(scanned=1, processed=1)

    monkeypatch.setattr(ingest, "detect_and_tag_pii", classify)

    def embed(
        records: list[dict], params: EmbedParams, *, label: str
    ) -> list[list[dict]]:
        for record in records:
            record["metadata"]["embedding"] = [0.5]
        return [records]

    if interruption == "inspection":
        vdb.ids_with_content_containing.side_effect = RuntimeError("offline")
    monkeypatch.setattr(
        catalog_embed_sync,
        "batch_embed_chunks",
        Mock(side_effect=RuntimeError("offline")),
    )
    with pytest.raises(RuntimeError, match="offline"):
        ingest.run_ingest(source, scheduled=True)
    assert conn.file_ingestion_revisions()[world.prefix] == (rev, None)
    if interruption == "embedding":
        assert not texts
    monkeypatch.setattr(catalog_embed_sync, "batch_embed_chunks", embed)
    assert ingest.run_ingest(source, scheduled=True)
    assert conn.file_ingestion_revisions()[world.prefix] == (rev, rev)
    assert column in texts and all(
        "private sample" not in value for value in texts.values()
    )
