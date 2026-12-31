# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regex allow/deny filtering of relations at catalog-extraction time."""

from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pandas as pd
import pytest

from auto_ontology.catalog.extract import create_dataframe
from auto_ontology.catalog.table_filter import (
    InvalidTableFilterError,
    TableFilter,
    from_connection,
)


def _connector(tables: list[dict], columns: list[dict], **kwargs) -> SimpleNamespace:
    return SimpleNamespace(
        get_tables=lambda: pd.DataFrame(tables),
        get_columns=lambda: pd.DataFrame(columns),
        get_views=lambda: pd.DataFrame(),
        get_queries=lambda: pd.DataFrame(),
        get_pks=lambda: pd.DataFrame(),
        get_fks=lambda: pd.DataFrame(),
        **kwargs,
    )


def test_deny_drops_matching_relations() -> None:
    f = from_connection({"table_deny_regex": "^tmp_"})
    assert f.keep("orders") is True
    assert f.keep("tmp_orders") is False


def test_allow_keeps_only_matching_relations() -> None:
    f = from_connection({"table_allow_regex": "^fact_"})
    assert f.keep("fact_sales") is True
    assert f.keep("dim_date") is False


def test_deny_wins_over_allow() -> None:
    """So "this family, except these" is expressible."""
    f = from_connection(
        {"table_allow_regex": "^fact_", "table_deny_regex": "_deprecated$"}
    )
    assert f.keep("fact_sales") is True
    assert f.keep("fact_sales_deprecated") is False


def test_patterns_are_unanchored_and_case_sensitive() -> None:
    f = from_connection({"table_deny_regex": "stage"})
    assert f.keep("pg_perfbot_flat_all_stage") is False  # substring match
    assert f.keep("pg_perfbot_flat_all_STAGE") is True  # case-sensitive


def test_blank_and_missing_patterns_are_inactive() -> None:
    assert from_connection({}).active is False
    assert from_connection({"table_allow_regex": "   "}).active is False
    assert from_connection(None).active is False


def test_invalid_regex_raises_rather_than_being_ignored() -> None:
    """Silently dropping it would ingest everything the operator excluded."""
    with pytest.raises(InvalidTableFilterError) as exc:
        from_connection({"table_deny_regex": "([unclosed"})
    assert "Table denylist" in str(exc.value)


def test_create_dataframe_applies_the_connectors_filter() -> None:
    tables = [
        {"table_schema": "public", "table_name": "orders"},
        {"table_schema": "public", "table_name": "tmp_orders"},
    ]
    columns = [
        {"table_schema": "public", "table_name": "orders", "column_name": "id"},
        {"table_schema": "public", "table_name": "tmp_orders", "column_name": "id"},
    ]
    connector = _connector(
        tables,
        columns,
        table_filter=TableFilter(
            deny=from_connection({"table_deny_regex": "^tmp_"}).deny
        ),
    )

    out_tables, out_columns, *_ = create_dataframe(connector)

    assert list(out_tables["table_name"]) == ["orders"]
    # Columns must be filtered in lockstep, or the coverage check below would
    # see a described relation that is no longer listed.
    assert list(out_columns["table_name"]) == ["orders"]


def test_create_dataframe_without_a_filter_is_unchanged() -> None:
    tables = [{"table_schema": "public", "table_name": "orders"}]
    columns = [{"table_schema": "public", "table_name": "orders", "column_name": "id"}]

    out_tables, out_columns, *_ = create_dataframe(_connector(tables, columns))

    assert list(out_tables["table_name"]) == ["orders"]
    assert list(out_columns["table_name"]) == ["orders"]


def test_filtering_does_not_trip_the_column_coverage_guard() -> None:
    """Dropping a table whose columns remain would raise; it must not."""
    tables = [
        {"table_schema": "s", "table_name": "keep"},
        {"table_schema": "s", "table_name": "drop_me"},
    ]
    columns = [
        {"table_schema": "s", "table_name": "keep", "column_name": "a"},
        {"table_schema": "s", "table_name": "drop_me", "column_name": "b"},
    ]
    connector = _connector(
        tables, columns, table_filter=from_connection({"table_deny_regex": "drop_me"})
    )

    out_tables, _, *_ = create_dataframe(connector)  # must not raise

    assert list(out_tables["table_name"]) == ["keep"]


def test_get_connectors_passes_the_filter_to_every_connector(monkeypatch) -> None:
    """The stored pattern has to reach the connectors ingestion actually uses.

    Regression: the filter was wired into the federated (SSO) connector path
    only, so `get_connectors` — which is what a triggered ingest resolves
    through — built connectors with no filter at all. The pattern was stored and
    displayed correctly, and ingestion quietly took every table anyway.
    """
    from auto_ontology.connectors import registry

    captured: dict = {}

    def fake_create_connector(cs, schemas=None, table_filter=None):
        captured["schemas"] = schemas
        captured["table_filter"] = table_filter
        return SimpleNamespace(database_name="db", close=lambda: None)

    monkeypatch.setattr(registry, "create_connector", fake_create_connector)
    monkeypatch.setattr(registry, "build_connection_string", lambda conn: "sqlite:///x")
    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections",
        lambda: [{"database": "db", "type": "sqlite", "table_deny_regex": "^tmp_"}],
    )
    monkeypatch.setattr(registry, "_connectors", None)

    try:
        registry.get_connectors()
    finally:
        monkeypatch.setattr(registry, "_connectors", None)

    assert captured["table_filter"] is not None
    assert captured["table_filter"].active is True
    assert captured["table_filter"].keep("tmp_orders") is False


def test_get_connectors_skips_a_connection_it_cannot_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One saved connection this runtime cannot serve must not hide the others."""
    from auto_ontology.connectors import registry

    monkeypatch.setattr(registry, "share_scope", lambda _: nullcontext())

    def fake_build(conn: dict[str, str]) -> str:
        if conn["type"] == "unsupported":
            raise ValueError("Unsupported database type: 'unsupported'")
        return f"sqlite:///{conn['database']}"

    created: list[str] = []
    state = {"driver_installed": False}
    flaky_loaded = threading.Event()

    def fake_create_connector(
        cs: str, schemas: list[str] | None = None, table_filter: object = None
    ) -> SimpleNamespace:
        if cs.endswith("flaky") and not state["driver_installed"]:
            raise RuntimeError("source unreachable")
        created.append(cs)
        if cs.endswith("flaky"):
            flaky_loaded.set()
        return SimpleNamespace(database_name=cs, close=lambda: None)

    monkeypatch.setattr(registry, "create_connector", fake_create_connector)
    monkeypatch.setattr(registry, "build_connection_string", fake_build)
    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections",
        lambda database_name=None: [
            record
            for record in [
                {"database": "sales", "type": "unsupported"},
                {"database": "flaky", "type": "sqlite"},
                {"database": "ok", "type": "sqlite"},
            ]
            if database_name is None or record["database"] == database_name
        ],
    )
    monkeypatch.setenv("CONNECTION_STRINGS", "sqlite:///from_env")
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_pending", [])
    monkeypatch.setattr(registry, "_retry_after", 0.0)

    first = registry.get_connectors()
    assert [c.database_name for c in first] == ["sqlite:///ok"]

    original = registry.get_connector_snapshot()
    assert original.unavailable("sales")
    assert original.unavailable("FLAKY")
    assert not original.unavailable("unknown")

    again = registry.get_connectors()
    assert again[0] is first[0]
    assert created == ["sqlite:///ok"]

    state["driver_installed"] = True
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    healed = registry.get_connectors()
    assert [c.database_name for c in healed] == ["sqlite:///ok"]
    assert flaky_loaded.wait(1)
    deadline = time.monotonic() + 1
    while registry._retrying_generation is not None and time.monotonic() < deadline:
        time.sleep(0.001)
    healed = registry.get_connectors()
    assert [c.database_name for c in healed] == ["sqlite:///ok", "sqlite:///flaky"]
    assert healed[0] is first[0]
    assert len(registry._pending) == 1
    assert original.unavailable("flaky")
    assert not registry.get_connector_snapshot().unavailable("flaky")
    assert registry.get_connector_snapshot().unavailable("sales")
    registry.invalidate_connectors_cache()
    assert not registry._pending
    assert original.unavailable("sales")


def test_cold_connector_load_waits_for_concurrent_readers_without_blocking_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import registry

    creation_started = threading.Event()
    allow_creation_to_finish = threading.Event()
    invalidation_finished = threading.Event()
    created: list[SimpleNamespace] = []

    def fake_create_connector(
        _connection_string: str,
        schemas: list[str] | None = None,
        table_filter: object = None,
    ) -> SimpleNamespace:
        if not created:
            creation_started.set()
            assert allow_creation_to_finish.wait(2)
        connector = SimpleNamespace(
            database_name="db",
            closed=False,
            close=lambda: setattr(connector, "closed", True),
        )
        created.append(connector)
        return connector

    monkeypatch.setattr(registry, "create_connector", fake_create_connector)
    monkeypatch.setattr(
        registry, "build_connection_string", lambda _connection: "sqlite:///db"
    )
    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections",
        lambda: [{"database": "db", "type": "sqlite"}],
    )
    reader_entered_wait = threading.Event()

    class _SignalingCondition(threading.Condition):
        def wait(self, timeout: float | None = None) -> bool:
            reader_entered_wait.set()
            return super().wait(timeout)

    monkeypatch.setattr(
        registry,
        "_connectors_condition",
        _SignalingCondition(registry._connectors_lock),
    )
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_pending", [])
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    monkeypatch.setattr(registry, "_retrying_generation", None)
    monkeypatch.setattr(registry, "_loading_token", None)
    monkeypatch.setattr(registry, "_cache_generation", 0)

    initial_result: list[list[SimpleNamespace]] = []
    concurrent_result: list[list[SimpleNamespace]] = []
    initial_load = threading.Thread(
        target=lambda: initial_result.append(registry.get_connectors())
    )
    concurrent_read = threading.Thread(
        target=lambda: concurrent_result.append(registry.get_connectors())
    )
    try:
        initial_load.start()
        assert creation_started.wait(1)
        concurrent_read.start()
        assert reader_entered_wait.wait(1)
        assert concurrent_read.is_alive()
    finally:
        allow_creation_to_finish.set()
        initial_load.join(1)
        concurrent_read.join(1)

    assert not initial_load.is_alive()
    assert not concurrent_read.is_alive()
    assert len(created) == 1
    assert initial_result == [[created[0]]]
    assert concurrent_result == [[created[0]]]

    registry.invalidate_connectors_cache()
    created.clear()
    creation_started.clear()
    allow_creation_to_finish.clear()

    stale_result: list[list[SimpleNamespace]] = []
    stale_load = threading.Thread(
        target=lambda: stale_result.append(registry.get_connectors())
    )
    invalidation: threading.Thread | None = None
    try:
        stale_load.start()
        assert creation_started.wait(1)

        def invalidate() -> None:
            registry.invalidate_connectors_cache()
            invalidation_finished.set()

        invalidation = threading.Thread(target=invalidate)
        invalidation.start()
        assert invalidation_finished.wait(1)
    finally:
        allow_creation_to_finish.set()
        stale_load.join(1)
        if invalidation is not None:
            invalidation.join(1)

    assert not stale_load.is_alive()
    assert len(created) == 2
    assert created[0].closed is True
    assert created[1].closed is False
    assert stale_result == [[created[1]]]

    loaded = registry.get_connectors()
    assert len(loaded) == 1
    assert loaded[0] is created[1]


def test_retry_connectors_warns_when_recovered_name_duplicates_cached(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from auto_ontology.connectors import registry

    monkeypatch.setattr(registry, "share_scope", lambda _: nullcontext())

    state = {"ready": False}
    flaky_loaded = threading.Event()

    def fake_create_connector(
        connection_string: str,
        schemas: list[str] | None = None,
        table_filter: object = None,
    ) -> SimpleNamespace:
        if connection_string == "sqlite:///flaky":
            if not state["ready"]:
                raise RuntimeError("temporarily unavailable")
            flaky_loaded.set()
        return SimpleNamespace(database_name="shared_db", close=lambda: None)

    monkeypatch.setattr(registry, "create_connector", fake_create_connector)
    monkeypatch.setattr(
        registry,
        "build_connection_string",
        lambda conn: conn["connection_string"],
    )
    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections",
        lambda database_name=None: [
            record
            for record in [
                {
                    "database": "ok",
                    "connection_string": "sqlite:///ok",
                    "type": "sqlite",
                },
                {
                    "database": "flaky",
                    "connection_string": "sqlite:///flaky",
                    "type": "sqlite",
                },
            ]
            if database_name is None or record["database"] == database_name
        ],
    )
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_pending", [])
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    monkeypatch.setattr(registry, "_retrying_generation", None)
    monkeypatch.setattr(registry, "_loading_token", None)

    first = registry.get_connectors()
    assert [c.database_name for c in first] == ["shared_db"]

    state["ready"] = True
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    with caplog.at_level("WARNING", logger=registry.__name__):
        registry.get_connectors()
        assert flaky_loaded.wait(1)
        deadline = time.monotonic() + 1
        while registry._retrying_generation is not None and time.monotonic() < deadline:
            time.sleep(0.001)

    assert "Duplicate connector database_name 'shared_db'" in caplog.text


def test_retry_thread_start_failure_preserves_cached_connectors_and_clears_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import registry

    healthy = SimpleNamespace(database_name="ok", close=lambda: None)
    monkeypatch.setattr(
        registry, "create_connector", lambda *_a, **_kw: pytest.fail("retry ran inline")
    )

    monkeypatch.setattr(registry, "_connectors", [healthy])
    monkeypatch.setattr(registry, "_pending", [registry._Source("flaky")])
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    monkeypatch.setattr(registry, "_retrying_generation", None)
    monkeypatch.setattr(registry, "_loading_token", None)
    monkeypatch.setattr(registry, "_cache_generation", 0)

    class _FailingThread:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(registry.threading, "Thread", _FailingThread)

    result = registry.get_connectors()

    assert result == [healthy]
    assert registry._retrying_generation is None
    assert registry._retry_after > time.monotonic() - 1.0


def test_malformed_connection_string_does_not_stop_healthy_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import registry

    created: list[str] = []

    def fake_create_connector(
        connection_string: str,
        schemas: list[str] | None = None,
        table_filter: object = None,
    ) -> SimpleNamespace:
        if "[" in connection_string:
            raise ValueError("malformed URL")
        created.append(connection_string)
        return SimpleNamespace(database_name=connection_string, close=lambda: None)

    monkeypatch.setattr(registry, "create_connector", fake_create_connector)
    monkeypatch.setattr(
        registry,
        "build_connection_string",
        lambda connection: connection["connection_string"],
    )
    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections",
        lambda: [
            {
                "connection_string": "postgresql://user:p@[bad-host/db",
                "type": "postgres",
            },
            {"connection_string": "sqlite:///healthy", "type": "sqlite"},
        ],
    )
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_pending", [])
    monkeypatch.setattr(registry, "_loading_token", None)

    loaded = registry.get_connectors()

    assert created == ["sqlite:///healthy"]
    assert [connector.database_name for connector in loaded] == ["sqlite:///healthy"]


def test_all_failed_sources_are_unavailable_instead_of_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import registry
    from auto_ontology.server.sql_attributes import service

    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("offline")

    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections",
        lambda: [{"database": "sales"}],
    )
    monkeypatch.setattr(
        registry, "build_connection_string", lambda conn: "sqlite:///sales"
    )
    monkeypatch.setattr(registry, "create_connector", unavailable)
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_pending", [])
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    assert registry.get_connectors() == []
    with pytest.raises(service.SqlAttributeSqlError, match="currently unavailable"):
        service.validate_sql_attribute(expression="SELECT id FROM t")
    with pytest.raises(ValueError, match="currently unavailable"):
        service._resolve_sql_scope("sales")
    with pytest.raises(ValueError, match="not found"):
        service._resolve_sql_scope("unknown")


def test_sql_attribute_scope_is_stable_during_outages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors.registry import ConnectorSnapshot
    from auto_ontology.server.sql_attributes import service
    from auto_ontology.server import sql_utils

    healthy = SimpleNamespace(database_name="sales", dialect="postgres")
    other = SimpleNamespace(database_name="orders", dialect="mysql")
    monkeypatch.setattr(service, "get_connector_snapshot", lambda: snapshot)
    monkeypatch.setattr(
        sql_utils, "get_connectors", lambda: pytest.fail("second registry read")
    )
    snapshot = ConnectorSnapshot((healthy, other))
    assert service._resolve_sql_scope(None) == (None, ["postgres", "mysql"])
    snapshot = ConnectorSnapshot((healthy,), ("orders",))
    assert service._resolve_sql_scope("sales") == ("sales", ["postgres"])
    for snapshot in (
        snapshot,
        ConnectorSnapshot((), ("sales", "orders")),
        ConnectorSnapshot((), ("",)),
    ):
        with pytest.raises(service.SqlAttributeSqlError, match="unavailable"):
            service.validate_sql_attribute(expression="SELECT id FROM t")
    snapshot = ConnectorSnapshot((healthy,))
    assert service._resolve_sql_scope(None) == ("sales", ["postgres"])


def test_failed_snapshot_keeps_published_connectors_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock
    from auto_ontology.connectors import registry

    connector = SimpleNamespace(database_name="shop", close=Mock())
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_pending", [])
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv("CONNECTION_STRINGS", "sqlite:///shop")
    monkeypatch.setattr(registry, "create_connector", lambda *a, **kw: connector)
    snapshot = registry._snapshot_locked
    calls = 0

    def fail_once() -> registry.ConnectorSnapshot:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("snapshot failed after publication")
        return snapshot()

    monkeypatch.setattr(registry, "_snapshot_locked", fail_once)
    assert registry.get_connectors() == [connector]
    assert registry.get_connectors() == [connector]
    connector.close.assert_not_called()


def test_retry_rereads_saved_credentials_and_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import registry

    monkeypatch.setattr(registry, "share_scope", lambda _: nullcontext())

    records = [{"database": "shop ", "password": "old", "schemas": ["legacy"]}]
    attempts = []

    def create(
        cs: str, schemas: list[str], table_filter: TableFilter
    ) -> SimpleNamespace:
        attempts.append((cs, schemas, table_filter.keep("tmp")))
        if cs == "old":
            raise RuntimeError("login rejected")
        return SimpleNamespace(database_name="shop", close=lambda: None)

    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_pending", [])
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    monkeypatch.setattr(
        registry, "build_connection_string", lambda conn: conn["password"]
    )
    monkeypatch.setattr(registry, "create_connector", create)
    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections",
        lambda database_name=None: [
            row
            for row in records
            if database_name is None or row["database"] == database_name
        ],
    )
    assert registry.get_connector_snapshot().unavailable("shop")

    def unavailable() -> None:
        raise RuntimeError("store unavailable")

    with monkeypatch.context() as outage:
        outage.setattr("auto_ontology.dal.connections.list_connections", unavailable)
        registry._retry_connectors(registry._pending, registry._cache_generation, set())
        assert registry.get_connector_snapshot().unavailable("shop")
    records[:] = [
        {
            "database": "shop ",
            "password": "new",
            "schemas": ["sales"],
            "table_deny_regex": "^tmp$",
        }
    ]
    registry._retry_connectors(registry._pending, registry._cache_generation, set())
    assert attempts == [("old", ["legacy"], True), ("new", ["sales"], False)]
    assert registry.get_connector_snapshot().resolve("shop") is not None
    assert not registry.get_connector_snapshot().pending


def test_retry_drops_deleted_source_only_after_confirmed_removal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import registry

    healthy = SimpleNamespace(database_name="live")
    monkeypatch.setattr(registry, "_connectors", [healthy])
    monkeypatch.setattr(registry, "_pending", [registry._Source("gone")])
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    for present in (True, False):
        monkeypatch.setattr(
            "auto_ontology.connectors.vault.has_secret", lambda _: present
        )
        registry._retry_connectors(
            registry._pending, registry._cache_generation, {"live"}
        )
        snapshot = registry.get_connector_snapshot()
        assert snapshot.loaded == (healthy,)
        assert snapshot.unavailable("gone") is present


@pytest.mark.parametrize("change", ["edited", "deleted", "unreadable"])
def test_retry_rechecks_the_saved_record_after_login(
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    from unittest.mock import Mock
    from auto_ontology.connectors import registry

    monkeypatch.setattr(registry, "share_scope", lambda _: nullcontext())

    saved = {"database": "shop", "password": "old"}
    records = [saved]
    stale = SimpleNamespace(database_name="shop", close=Mock())
    healthy = SimpleNamespace(database_name="live")

    def create(*args: object, **kwargs: object) -> SimpleNamespace:
        records[:] = [{**saved, "password": "new"}] if change == "edited" else []
        return stale

    def read(**_: object) -> list[dict[str, str]]:
        if not records and change == "unreadable":
            raise RuntimeError("catalog unavailable after login")
        return records

    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", read)
    monkeypatch.setattr(registry, "_connectors", [healthy])
    monkeypatch.setattr(registry, "_pending", [registry._Source("shop")])
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    monkeypatch.setattr(
        registry, "build_connection_string", lambda cfg: cfg["password"]
    )
    monkeypatch.setattr(registry, "create_connector", create)
    registry._retry_connectors(
        list(registry._pending), registry._cache_generation, {"live"}
    )
    snapshot = registry.get_connector_snapshot()
    assert snapshot.loaded == (healthy,)
    assert snapshot.unavailable("shop")
    stale.close.assert_called_once_with()


def test_failed_env_connection_string_scopes_compile_block_without_blocking_catalog_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import registry

    def create(cs: str, **_: object) -> SimpleNamespace:
        if "broken" in cs or "bad-url" in cs:
            raise RuntimeError("down")
        return SimpleNamespace(database_name="live", close=lambda: None)

    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_pending", [])
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "postgresql://u:p@ok:5432/live\npostgresql://u:p@broken:5432/sales\nbad-url",
    )
    monkeypatch.setattr(registry, "create_connector", create)

    snapshot = registry.get_connector_snapshot()
    assert snapshot.resolve_for_compile("live") is not None
    with pytest.raises(RuntimeError, match="Connector unavailable"):
        snapshot.resolve_for_compile("sales")
    # Unrelated catalog-only database still compiles despite both failed env entries.
    assert snapshot.resolve_for_compile("catalog_only") is None
    registry.invalidate_connectors_cache()


def test_failed_env_bigquery_url_uses_path_before_project_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import registry

    def fail_bigquery(cs: str, **_: object) -> SimpleNamespace:
        if cs.startswith("bigquery://"):
            raise ValueError("invalid maximum_bytes_billed")
        return SimpleNamespace(database_name="live", close=lambda: None)

    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_pending", [])
    monkeypatch.setattr(registry, "_retry_after", 0.0)
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "\n".join(
            [
                "postgresql://u:p@ok:5432/live",
                "bigquery://billing-project/sales?maximum_bytes_billed=bogus",
                "bigquery://only-project?maximum_bytes_billed=bogus",
            ]
        ),
    )
    monkeypatch.setattr(registry, "create_connector", fail_bigquery)

    snapshot = registry.get_connector_snapshot()
    with pytest.raises(RuntimeError, match="Connector unavailable"):
        snapshot.resolve_for_compile("sales")
    with pytest.raises(RuntimeError, match="Connector unavailable"):
        snapshot.resolve_for_compile("only-project")
    # The billing project of a path-named BigQuery URL is NOT the pending DB name.
    assert snapshot.resolve_for_compile("billing-project") is None
    registry.invalidate_connectors_cache()
