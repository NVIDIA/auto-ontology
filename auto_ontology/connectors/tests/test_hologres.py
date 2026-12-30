# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hologres connector contract tests, independent of a live instance."""

from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import psycopg
import pytest

from auto_ontology.connectors.hologres import (
    HologresDatabase,
    HologresSession,
    _partition_names,
    _select,
    _settings,
    _version,
)

from auto_ontology.connectors.hologres_history import _template, templates

URL = "hologres://user%24:p%40%23%2B+@example.org:80/db%20name"


@pytest.mark.parametrize(
    "value,expected",
    [
        ("Hologres 4.0", (4, 0)),
        ("Hologres 4.1.7-beta", (4, 1)),
        ("Hologres 10.12.1 (tag: compiler) compatible with PostgreSQL 11.3", (10, 12)),
    ],
)
def test_version(value: str, expected: tuple[int, int]) -> None:
    assert _version(value) == expected


@pytest.mark.parametrize(
    "value", ["Hologres 3.99.1", "PostgreSQL 11.3", "", "Hologres 4"]
)
def test_refuse_unverified_or_old_versions(value: str) -> None:
    with pytest.raises(ValueError):
        _version(value)


def test_tls_is_required_by_default() -> None:
    assert _settings(URL)["sslmode"] == "require"
    with pytest.raises(ValueError, match="sslmode"):
        _settings(URL + "?sslmode=disable&sslmode=require")


@pytest.mark.parametrize("sslmode", ["disable", "allow", "prefer", "unknown"])
def test_reject_unencrypted_hologres_urls(sslmode: str) -> None:
    with pytest.raises(ValueError, match="sslmode"):
        _settings(URL + "?sslmode=" + sslmode)


@pytest.mark.parametrize("sslmode", ["require", "verify-ca", "verify-full"])
def test_options(sslmode: str) -> None:
    settings = _settings(URL + "?sslmode=" + sslmode)
    assert settings["user"] == "user$"
    assert settings["password"] == "p@#++"
    assert settings["dbname"] == "db name"
    assert settings["autocommit"] is True
    assert settings["sslmode"] == sslmode
    with pytest.raises(ValueError):
        _settings(URL + "?sslrootcert=/client/path")
    with pytest.raises(ValueError):
        _settings(URL + "?host=override")


@pytest.mark.parametrize(
    "error,expected",
    [
        (psycopg.OperationalError(URL), ConnectionError),
        (psycopg.errors.UndefinedFunction(URL), ValueError),
        (psycopg.errors.InsufficientPrivilege(URL), PermissionError),
    ],
)
def test_failed_probe_closes_pool_and_hides_driver_details(
    error: psycopg.Error, expected: type[Exception]
) -> None:
    with patch("auto_ontology.connectors.hologres.ConnectionPool") as pool:
        pool.return_value.connection.side_effect = error
        with pytest.raises(expected) as caught:
            HologresSession(URL)
        assert URL not in str(caught.value)
        assert caught.value.__suppress_context__
        pool.return_value.close.assert_called_once()


@pytest.mark.parametrize(
    "sql",
    [
        "BEGIN",
        "DELETE FROM t",
        "SELECT 1; SELECT 2",
        "SELECT * INTO t FROM x",
        "WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x",
        "SELECT * FROM t FOR UPDATE",
        "SELECT set_config('default_transaction_read_only', 'off', false)",
        "SELECT nextval('seq')",
    ],
)
def test_reject_writes(sql: str) -> None:
    with pytest.raises(ValueError, match="read-only"):
        _select(sql)


def test_close_session_if_restore_fails() -> None:
    with patch("auto_ontology.connectors.hologres.ConnectionPool") as pool:
        conn = pool.return_value.connection.return_value.__enter__.return_value
        conn.execute.return_value.fetchone.return_value = ("Hologres 4.0", "db")
        client = HologresSession(URL)
        conn.execute.side_effect = [
            conn.execute.return_value,
            None,
            psycopg.errors.QueryCanceled(),
            psycopg.Error(),
        ]
        with pytest.raises(TimeoutError):
            client.execute("SELECT 1", timeout_s=1)
        conn.close.assert_called_once()
        client.close()


def test_catalog_scope() -> None:
    with patch.object(HologresSession, "__init__", return_value=None):
        db = HologresDatabase(URL + "?schema=A%27B&schema=second")
        with patch.object(db, "_query") as run:
            for read in (db.get_tables, db.get_views, db.get_columns, db.get_pks):
                read()
                query, params = run.call_args.args
                assert params == (["A'B", "second"],)
                assert "A'B" not in query and "has_table_privilege" in query
                assert "relispartition" in query and "hg_dump_script" not in query
                assert "hologres_streaming_mv" in query
            run.side_effect = psycopg.errors.InsufficientPrivilege()
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                db.get_pks()


@pytest.mark.parametrize("schemas", [[], [""], ["  "]])
def test_empty_scope_never_broadens_to_all_schemas(schemas: list[str]) -> None:
    with pytest.raises(ValueError):
        HologresDatabase(URL, schemas=schemas)


def test_partition_names_and_permission_failure() -> None:
    assert _partition_names('{"region, code", "日期"}') == ["region, code", "日期"]
    with patch.object(HologresSession, "__init__", return_value=None):
        db = HologresDatabase(URL)
        with patch.object(
            db, "_query", side_effect=psycopg.errors.InsufficientPrivilege()
        ) as query:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                db.get_partition_columns()
            assert "hg_dump_script" not in query.call_args.args[0]


def test_dynamic_type_failure_does_not_downgrade_to_table() -> None:
    with patch.object(HologresSession, "__init__", return_value=None):
        db = HologresDatabase(URL)
        with patch.object(
            db, "_query", side_effect=psycopg.errors.InsufficientPrivilege()
        ) as query:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                db.get_tables()
            assert "hg_dynamic_table_properties" in query.call_args.args[0]
            query.assert_called_once()


def test_template_masking_and_scope() -> None:
    allowed = {("demo", "orders")}
    raw = """/* secret */ SELECT id FROM demo.orders WHERE x='secret' AND n=987654
        AND v=$$secret$$ AND b=E'secret' AND f=true -- secret"""
    safe = _template(raw, allowed, "db")
    assert safe and "secret" not in safe and "987654" not in safe and "TRUE" not in safe
    for raw in [
        "SELECT * FROM other.orders",
        "SELECT * FROM other.demo.orders",
        "SELECT * FROM demo.orders JOIN other.t ON true",
        "SELECT 'secret",
        "DELETE FROM demo.orders",
        "SELECT * FROM demo.orders; SELECT 1",
        "SELECT id FROM demo.orders -- " + "x" * 51200,
    ]:
        assert _template(raw, allowed, "db") is None


def test_history_respects_postgres_identifier_case() -> None:
    allowed = {("demo", "orders")}
    assert _template("SELECT ID FROM DB.DEMO.Orders", allowed, "db") == (
        "SELECT id FROM db.demo.orders"
    )
    assert _template("SELECT * FROM ORDERS", allowed, "db") == (
        'SELECT * FROM "demo".orders'
    )
    assert (
        _template("SELECT * FROM ORDERS", allowed | {("other", "orders")}, "db") is None
    )
    quoted = 'SELECT * FROM "Demo"."Orders"'
    assert _template(quoted, allowed, "db") is None
    assert _template(quoted, {("Demo", "Orders")}, "db") == quoted
    assert _template("SELECT * FROM DEMO.ORDERS", {("Demo", "Orders")}, "db") is None


def test_history_window_uses_completion_time() -> None:
    import duckdb
    from auto_ontology.connectors.hologres_history import _RANKED

    # Run the actual grouping and time predicate with synthetic log rows.
    with duckdb.connect() as conn:
        conn.execute("CREATE SCHEMA hologres")
        conn.execute("""
            CREATE VIEW hologres.hg_query_log AS
            SELECT current_database() AS datname, 'SUCCESS' AS status,
                   'SELECT' AS command_tag, 'test' AS application_name,
                   ['demo.orders'] AS table_read, 'SELECT * FROM demo.orders' AS query,
                   'fingerprint' AS digest, 1 AS calls,
                   now() - age_minutes * INTERVAL '1 minute' AS query_start,
                   600000 AS duration
            FROM (VALUES (65), (75)) AS samples(age_minutes)
        """)
        # Both started outside the hour. Only the 55-minute-old completion counts.
        statement = _RANKED.format(application="").replace("%s", "?")
        rows = conn.execute(statement, [1, ["demo.orders"]]).fetchall()
        assert len(rows) == 1
        assert rows[0][2] == 1


def test_history_parser_failure_does_not_log_query_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        caplog.at_level("DEBUG", logger="auto_ontology.connectors.hologres_history"),
        patch(
            "auto_ontology.connectors.hologres_history.sqlglot.parse",
            side_effect=ValueError("private_error"),
        ),
    ):
        assert (
            _template(
                "SELECT private_column FROM demo.orders", {("demo", "orders")}, "db"
            )
            is None
        )
    assert "Failed to parse Hologres query sample" in caplog.text
    assert "private_" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_history_ranking_and_deduplication() -> None:
    t = pd.Timestamp("2025-01-02")
    rows = pd.DataFrame(
        [
            ("bad", "SELECT * FROM invalid.table", 200, t),
            ("b", "SELECT b FROM demo.orders", 5, t),
            (None, "SELECT id FROM demo.orders WHERE a=1", 4, t),
            (None, "SELECT id FROM demo.orders WHERE a=2", 4, t),
            ("a", "SELECT a FROM demo.orders", 5, t),
            ("c", "SELECT c FROM demo.orders", 5, t + pd.Timedelta(1, "h")),
        ],
        columns=["fingerprint", "sample", "frequency", "end_time"],
    )
    frame = templates(rows, {("demo", "orders")}, "db", 3)
    assert list(frame.columns) == ["end_time", "query_text"]
    assert [q.split()[1] for q in frame.query_text] == ["id", "c", "a"]


def test_history_configuration_and_failure(caplog: pytest.LogCaptureFixture) -> None:
    with patch.object(HologresSession, "__init__", return_value=None):
        off = HologresDatabase(URL + "?include_query_history=false")
        assert off.get_queries().empty
        db = HologresDatabase(URL)
        assert db.include_query_history
        with (
            patch.object(
                db,
                "get_tables",
                return_value=pd.DataFrame(
                    {"table_schema": ["demo"], "table_name": ["orders"]}
                ),
            ),
            patch.object(db, "_query") as query,
        ):
            for error in (
                psycopg.errors.InsufficientPrivilege("secret"),
                RuntimeError("secret"),
            ):
                query.side_effect = error
                assert db.get_queries().empty
            stmt, params = query.call_args.args
            assert (
                "SUM(calls)" in stmt
                and "frequency DESC, end_time DESC, fingerprint" in stmt
            )
            assert "datname=current_database()" in stmt and params == [
                24,
                ["demo.orders"],
            ]
            assert "secret" not in caplog.text and "Permission denied" in caplog.text


def test_foreign_tables_are_opt_in_and_trigger_reingestion() -> None:
    with patch.object(HologresSession, "__init__", return_value=None):
        default = HologresDatabase(URL)
        enabled = HologresDatabase(URL + "?include_foreign_tables=true")
        assert default.ingest_scope_terms({}, []) != enabled.ingest_scope_terms(
            {"include_foreign_tables": True}, []
        )
        with pytest.raises(ValueError):
            HologresDatabase(URL + "?include_foreign_tables=maybe")
        for db in (default, enabled):
            with patch.object(db, "_query") as read:
                for method in (db.get_tables, db.get_columns, db.get_pks, db.get_views):
                    method()
                    assert ("'f'" in read.call_args.args[0]) == (db is enabled)
        with patch.object(default, "_query", side_effect=psycopg.OperationalError()):
            with pytest.raises(psycopg.OperationalError):
                default.excluded_relations()


def test_structured_connection_and_omitted_options() -> None:
    from auto_ontology.connectors.connection_string_factory import (
        build_connection_string,
    )
    from auto_ontology.server.connections.service import _with_stored_secrets

    fields = dict(
        type="hologres",
        host="db.example",
        user="BASIC$u",
        password="p#+@",
        database="db/foo",
    )
    url = build_connection_string(fields)
    assert (
        url
        == "hologres://BASIC%24u:p%23%2B%40@db.example:80/db%2Ffoo?include_query_history=true&include_foreign_tables=false&sslmode=require"
    )
    saved = dict(fields, include_query_history=False, include_foreign_tables=True)
    edited = _with_stored_secrets(dict(fields, password=""), saved)
    assert build_connection_string(edited).endswith(
        "include_query_history=false&include_foreign_tables=true&sslmode=require"
    )
    for invalid in (
        {"host": "x?bad"},
        {"port": 0},
        {"schemas": [" "]},
        {"include_query_history": "nope"},
        {"password": ""},
    ):
        with pytest.raises(ValueError):
            build_connection_string({**fields, **invalid})


def test_unavailable_hologres_does_not_disable_other_connectors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from auto_ontology.connectors import registry

    monkeypatch.setattr(registry, "_connectors", None)
    db_file = tmp_path / "other.sqlite"
    db_file.touch()
    monkeypatch.setenv("CONNECTION_STRINGS", URL + f",sqlite://{db_file}")
    with (
        patch("auto_ontology.dal.connections.list_connections", return_value=[]),
        patch.object(
            HologresDatabase, "__init__", side_effect=ValueError("unsupported version")
        ),
    ):
        try:
            assert [c.dialect for c in registry.get_connectors()] == ["sqlite"]
        finally:
            registry.invalidate_connectors_cache()


@pytest.mark.parametrize("mixed", [False, True])
def test_hologres_retries_after_cooldown_without_reopening_healthy_connections(
    monkeypatch: pytest.MonkeyPatch, mixed: bool
) -> None:
    from auto_ontology.connectors import registry

    monkeypatch.setattr(registry, "_connectors", None)
    healthy = Mock(database_name="other")
    recovered = Mock(database_name="orders")
    saved = [
        dict(
            type="hologres",
            host="server",
            user="u",
            password="p",
            database="orders",
            schemas=["sales"],
            table_allow_regex="^daily",
        )
    ]
    if mixed:
        saved.append(
            dict(
                type="postgresql",
                host="other",
                user="u",
                password="p",
                database="other",
            )
        )
    attempts = [
        ConnectionError(),
        *([healthy] if mixed else []),
        PermissionError(),
        recovered,
    ]
    expected = [healthy] if mixed else []
    with (
        patch(
            "auto_ontology.dal.connections.list_connections", return_value=saved
        ) as read,
        patch.object(registry, "create_connector", side_effect=attempts) as create,
        patch.object(registry, "monotonic", return_value=100.0) as clock,
    ):
        try:
            assert registry.get_connectors() == expected
            assert registry.get_connectors() == expected
            assert create.call_count == len(saved)
            clock.return_value += 60
            assert registry.get_connectors() == expected
            assert registry.get_connectors() == expected
            assert create.call_count == len(saved) + 1
            clock.return_value += 60
            assert registry.get_connectors() == [recovered, *expected]
            assert create.call_args == create.call_args_list[0]
            assert create.call_args.kwargs["schemas"] == ["sales"]
            assert create.call_args.kwargs["table_filter"].keep("daily_sales")
            assert not create.call_args.kwargs["table_filter"].keep("weekly_sales")
            clock.return_value += 60
            assert registry.get_connectors() == [recovered, *expected]
            assert create.call_count == len(saved) + 2
            read.assert_called_once()
            healthy.close.assert_not_called()
        finally:
            registry.invalidate_connectors_cache()
    recovered.close.assert_called_once()


def test_invalidation_forgets_failed_hologres(monkeypatch: pytest.MonkeyPatch) -> None:
    from auto_ontology.connectors import registry

    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setenv("CONNECTION_STRINGS", URL)
    with (
        patch("auto_ontology.dal.connections.list_connections", return_value=[]),
        patch.object(
            registry, "create_connector", side_effect=ConnectionError()
        ) as create,
    ):
        assert registry.get_connectors() == []
        registry.invalidate_connectors_cache()
        monkeypatch.delenv("CONNECTION_STRINGS")
        assert registry.get_connectors() == []
        create.assert_called_once()


def test_offline_model_export_uses_postgres_dialect() -> None:
    from auto_ontology.server.model_interchange import service

    with (
        patch.object(service, "get_connectors", return_value=[]),
        patch.object(
            service,
            "list_connections",
            return_value=[{"type": "hologres", "database": "orders"}],
        ),
    ):
        assert service._dialect_by_database_name() == {"orders": "postgres"}
