# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Re-ingest embeds only the rows whose text changed."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

import auto_ontology.utils.catalog_embed_sync as mod
from auto_ontology.utils.catalog_embed_sync import diff_rows
from auto_ontology.utils.embedding_rows import CatalogEmbeddingRowsOp

MODEL = "embed-v1"


def _row(node_id: str, text: str) -> dict[str, Any]:
    return {"text": text, "metadata": {"id": node_id}}


def test_unchanged_rows_are_skipped() -> None:
    diff = diff_rows([_row("a", "t")], {"a": [("t", MODEL, "row-t")]}, MODEL)

    assert diff.to_embed == []
    assert diff.unchanged == 1


def test_new_row_is_embedded_without_a_replacement() -> None:
    diff = diff_rows([_row("a", "t")], {}, MODEL)

    assert [r["metadata"]["id"] for r in diff.to_embed] == ["a"]
    assert diff.replaced == {}


def test_changed_text_is_embedded_and_replaces_the_old_row() -> None:
    diff = diff_rows([_row("a", "new")], {"a": [("old", MODEL, "row-old")]}, MODEL)

    assert [r["metadata"]["id"] for r in diff.to_embed] == ["a"]
    # The exact stored row that was read, so only it is deleted afterwards.
    assert diff.replaced == {"a": ["row-old"]}


def test_rows_gone_from_the_catalog_are_removed() -> None:
    stored = {"a": [("t", MODEL, "row-t")], "b": [("x", MODEL, "row-x")]}

    diff = diff_rows([_row("a", "t")], stored, MODEL)

    assert diff.removed == {"b"}
    assert diff.to_embed == []


def test_duplicate_stored_rows_are_replaced_by_one() -> None:
    diff = diff_rows(
        [_row("a", "t")], {"a": [("t", MODEL, "r1"), ("t", MODEL, "r2")]}, MODEL
    )

    assert diff.replaced == {"a": ["r1", "r2"]}


def test_other_embedding_model_forces_a_re_embed() -> None:
    diff = diff_rows([_row("a", "t")], {"a": [("t", "embed-v0", "row-t")]}, MODEL)

    assert diff.replaced == {"a": ["row-t"]}


def test_unstamped_rows_count_as_current() -> None:
    diff = diff_rows([_row("a", "t")], {"a": [("t", None, "row-t")]}, MODEL)

    assert diff.unchanged == 1


class _Vdb:
    def __init__(self, stored: dict[str, list[tuple[str, str | None]]]) -> None:
        self.stored = stored
        self.deleted: list[list[str]] = []
        self.superseded: list[dict[str, list[str]]] = []
        self.order: list[str] = []
        self.written: list[str] = []

    def fetch_rows_for_diff(self, database: str, labels: list[str]) -> Any:
        return self.stored

    def delete_by_ids(self, ids: list[str]) -> int:
        self.deleted.append(list(ids))
        return len(ids)

    def delete_superseded(self, old_rows: dict[str, list[str]]) -> int:
        self.order.append("delete")
        self.superseded.append(old_rows)
        return len(old_rows)

    def run(self, records: list, *, upsert: bool = False) -> int:
        assert upsert, "a changed row is replaced through an upsert"
        self.order.append("write")
        ids = [r["metadata"]["id"] for batch in records for r in batch]
        self.written.extend(ids)
        return len(ids)


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two tables with one column each, as the stored catalog reports them."""
    tables = pd.DataFrame(
        [
            {"id": "t1", "table_name": "a", "table_schema": "s", "description": ""},
            {"id": "t2", "table_name": "b", "table_schema": "s", "description": ""},
        ]
    )
    columns = pd.DataFrame(
        [
            {
                "id": cid,
                "table_name": table,
                "table_schema": "s",
                "column_name": name,
                "data_type": "int",
                "description": "",
                "sample_values": "",
            }
            for cid, table, name in (("c1", "a", "x"), ("c2", "b", "y"))
        ]
    )
    return tables, columns


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """The catalog above, plus a store that already holds it."""
    frames = _frames()
    monkeypatch.setattr(mod, "fetch_tables_and_columns_by_database", lambda db: frames)
    rows = CatalogEmbeddingRowsOp(database_name="db").process(frames)
    return {
        r["metadata"]["id"]: [(r["text"], MODEL, "row-" + r["metadata"]["id"])]
        for r in rows.to_dict("records")
    }


def _params() -> Any:
    return SimpleNamespace(model_name=MODEL)


def _use(monkeypatch: pytest.MonkeyPatch, vdb: _Vdb) -> None:
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kw: vdb)


def _embed_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    def embed(rows: Any, params: Any, label: str = "") -> Any:
        rows = list(rows)
        if rows:
            yield pd.DataFrame(
                [{**r, "metadata": {**r["metadata"], "embedding": [0.1]}} for r in rows]
            )

    monkeypatch.setattr(mod, "batch_embed_chunks", embed)


def test_nothing_is_embedded_when_the_catalog_is_unchanged(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    vdb = _Vdb(catalog)
    _use(monkeypatch, vdb)
    _embed_everything(monkeypatch)

    assert mod.sync_catalog_embeddings("db", _params()) == 0

    assert vdb.written == []
    assert vdb.superseded == []
    assert all(ids == [] for ids in vdb.deleted)


def test_a_changed_column_re_embeds_it_and_its_table_only(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog["c1"] = [
        ("a column that used to read differently", MODEL, "row-a-column-tha")
    ]
    catalog["t1"] = [("a table that listed the old column", MODEL, "row-a-table-that")]
    vdb = _Vdb(catalog)
    _use(monkeypatch, vdb)
    _embed_everything(monkeypatch)

    assert mod.sync_catalog_embeddings("db", _params()) == 2

    assert sorted(vdb.written) == ["c1", "t1"]
    assert sorted(vdb.superseded[0]) == ["c1", "t1"]
    # Written before the old copies are deleted, never the other way round.
    assert vdb.order == ["write", "delete"]


def test_dropped_nodes_are_deleted(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog["gone"] = [("x", MODEL, "row-x")]
    vdb = _Vdb(catalog)
    _use(monkeypatch, vdb)
    _embed_everything(monkeypatch)

    mod.sync_catalog_embeddings("db", _params())

    assert vdb.deleted[0] == ["gone"]


def test_dropped_nodes_are_deleted_before_anything_is_embedded(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run interrupted mid-embed must not leave vectors of gone nodes behind."""
    catalog["gone"] = [("x", MODEL, "row-x")]
    catalog["c1"] = [("old", MODEL, "row-old")]
    vdb = _Vdb(catalog)
    _use(monkeypatch, vdb)

    def embed(rows: Any, params: Any, label: str = "") -> Any:
        assert vdb.deleted == [["gone"]], "removal must come before the embed"
        raise RuntimeError("endpoint died")

    monkeypatch.setattr(mod, "batch_embed_chunks", embed)

    with pytest.raises(RuntimeError):
        mod.sync_catalog_embeddings("db", _params())

    assert vdb.deleted == [["gone"]]


def test_a_failed_embed_leaves_the_old_rows(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog["c1"] = [("old", MODEL, "row-old")]
    vdb = _Vdb(catalog)
    _use(monkeypatch, vdb)
    # Every row comes back without an embedding.
    monkeypatch.setattr(
        mod,
        "batch_embed_chunks",
        lambda rows, params, label="": iter([pd.DataFrame(list(rows))]),
    )

    assert mod.sync_catalog_embeddings("db", _params()) == 0

    assert vdb.written == []
    assert all(ids == [] for ids in vdb.deleted)


def test_an_empty_catalog_deletes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mod,
        "fetch_tables_and_columns_by_database",
        lambda db: (pd.DataFrame(), pd.DataFrame()),
    )
    monkeypatch.setattr(
        mod, "get_data_vdb", lambda **kw: pytest.fail("must not touch the VDB")
    )

    assert mod.sync_catalog_embeddings("db", _params()) == 0


def test_a_partial_read_with_no_columns_deletes_nothing(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    tables, columns = _frames()
    monkeypatch.setattr(
        mod,
        "fetch_tables_and_columns_by_database",
        lambda db: (tables, columns.iloc[0:0]),
    )
    vdb = _Vdb(catalog)
    _use(monkeypatch, vdb)
    _embed_everything(monkeypatch)

    assert mod.sync_catalog_embeddings("db", _params()) == 0

    assert vdb.deleted == []


def test_rows_are_stamped_with_the_embedding_model(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def embed(rows: Any, params: Any, label: str = "") -> Any:
        seen.extend(r["metadata"].get("embed_model") for r in rows)
        return iter(())

    vdb = _Vdb({})
    _use(monkeypatch, vdb)
    monkeypatch.setattr(mod, "batch_embed_chunks", embed)

    mod.sync_catalog_embeddings("db", _params())

    assert seen and set(seen) == {MODEL}


def test_a_node_built_twice_is_embedded_once(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    tables, columns = _frames()
    monkeypatch.setattr(
        mod,
        "fetch_tables_and_columns_by_database",
        lambda db: (pd.concat([tables, tables]), columns),
    )
    vdb = _Vdb({})
    _use(monkeypatch, vdb)
    _embed_everything(monkeypatch)

    mod.sync_catalog_embeddings("db", _params())

    assert sorted(vdb.written) == sorted(set(vdb.written))


def test_force_re_embeds_rows_that_have_not_changed() -> None:
    stored = {"a": [("t", MODEL, "row-t")], "b": [("x", MODEL, "row-x")]}

    diff = diff_rows([_row("a", "t")], stored, MODEL, force=True)

    assert [r["metadata"]["id"] for r in diff.to_embed] == ["a"]
    assert diff.replaced == {"a": ["row-t"]}
    assert diff.unchanged == 0
    # Forcing rebuilds what exists; a node that is gone is still just removed.
    assert diff.removed == {"b"}


def test_force_re_embeds_the_whole_catalog(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    vdb = _Vdb(catalog)
    _use(monkeypatch, vdb)
    _embed_everything(monkeypatch)

    written = mod.sync_catalog_embeddings("db", _params(), force=True)

    assert written == len(catalog)
    assert sorted(vdb.superseded[0]) == sorted(catalog)


def test_only_the_rows_that_were_read_are_deleted_after_the_replacement(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row another writer added for the node meanwhile is not one of them."""
    catalog["c1"] = [("old", MODEL, "row-read-by-the-sync")]
    vdb = _Vdb(catalog)
    _use(monkeypatch, vdb)
    _embed_everything(monkeypatch)

    mod.sync_catalog_embeddings("db", _params())

    assert vdb.superseded == [{"c1": ["row-read-by-the-sync"]}]


def test_an_incomplete_sync_is_an_error_only_when_asked_to_be(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    vdb = _Vdb({})
    _use(monkeypatch, vdb)
    # Nothing comes back embedded, so no row is written.
    monkeypatch.setattr(
        mod, "batch_embed_chunks", lambda rows, params, label="": iter(())
    )

    assert mod.sync_catalog_embeddings("db", _params()) == 0
    with pytest.raises(mod.IncompleteSyncError, match="were not embedded") as e:
        mod.sync_catalog_embeddings("db", _params(), strict=True)
    assert e.value.retryable is True


def test_a_complete_strict_sync_is_not_an_error(
    catalog: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    vdb = _Vdb({})
    _use(monkeypatch, vdb)
    _embed_everything(monkeypatch)

    assert mod.sync_catalog_embeddings("db", _params(), strict=True) > 0


def test_a_strict_sync_of_a_database_with_no_stored_tables_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What a misspelt database name looks like: nothing stored, nothing rebuilt."""
    monkeypatch.setattr(
        mod,
        "fetch_tables_and_columns_by_database",
        lambda db: (pd.DataFrame(), pd.DataFrame()),
    )
    monkeypatch.setattr(
        mod, "get_data_vdb", lambda **kw: pytest.fail("must not touch the VDB")
    )

    with pytest.raises(mod.IncompleteSyncError, match="No tables are stored") as e:
        mod.sync_catalog_embeddings("typo", _params(), strict=True)
    # Running it again cannot help; the command must not suggest it will.
    assert e.value.retryable is False


def test_a_strict_sync_of_tables_without_columns_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables, columns = _frames()
    monkeypatch.setattr(
        mod,
        "fetch_tables_and_columns_by_database",
        lambda db: (tables, columns.iloc[0:0]),
    )
    monkeypatch.setattr(
        mod, "get_data_vdb", lambda **kw: pytest.fail("must not touch the VDB")
    )

    with pytest.raises(mod.IncompleteSyncError, match="no columns"):
        mod.sync_catalog_embeddings("db", _params(), strict=True)


def _unstamped(catalog: dict[str, list]) -> dict[str, list]:
    return {k: [(text, None, rid) for text, _, rid in v] for k, v in catalog.items()}


def test_unstamped_rows_are_warned_about_once_per_database(
    catalog: dict[str, list],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _use(monkeypatch, _Vdb(_unstamped(catalog)))
    _embed_everything(monkeypatch)
    monkeypatch.setattr(mod, "_warned_unstamped", set())

    with caplog.at_level("WARNING", logger=mod.logger.name):
        mod.sync_catalog_embeddings("db", _params())
        mod.sync_catalog_embeddings("db", _params())

    warnings = [r.getMessage() for r in caplog.records if "no embed_model" in r.message]
    assert len(warnings) == 1
    assert "4 embedding row(s) of db" in warnings[0]
    assert "rebuild_catalog_embeddings db --force" in warnings[0]


def test_stamped_rows_are_not_warned_about(
    catalog: dict[str, list],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _use(monkeypatch, _Vdb(catalog))
    _embed_everything(monkeypatch)
    monkeypatch.setattr(mod, "_warned_unstamped", set())

    with caplog.at_level("WARNING", logger=mod.logger.name):
        mod.sync_catalog_embeddings("db", _params())

    assert not [r for r in caplog.records if "no embed_model" in r.message]


def test_confirmed_empty_cleanup_serializes_under_scope_lock_and_checks_catalog_under_lock(
    catalog: dict[str, list],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Iterator
    from contextlib import contextmanager

    events: list[str] = []
    vdb = _Vdb(catalog)
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kw: vdb)

    @contextmanager
    def fake_hold_scope(database_name: str) -> Iterator[None]:
        events.append(f"lock:{database_name}")
        try:
            yield
        finally:
            events.append(f"unlock:{database_name}")

    def empty_catalog(_db: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        events.append("read_catalog")
        return pd.DataFrame(), pd.DataFrame()

    orig_fetch = vdb.fetch_rows_for_diff
    orig_delete = vdb.delete_by_ids

    def tracked_fetch(
        db: str, labels: list[str]
    ) -> dict[str, list[tuple[str, str | None, str]]]:
        events.append("read_vdb")
        return orig_fetch(db, labels)

    def tracked_delete(ids: list[str]) -> int:
        events.append("delete_vdb")
        return orig_delete(ids)

    vdb.fetch_rows_for_diff = tracked_fetch  # type: ignore[method-assign]
    vdb.delete_by_ids = tracked_delete  # type: ignore[method-assign]
    monkeypatch.setattr(mod, "hold_scope", fake_hold_scope)
    monkeypatch.setattr(mod, "fetch_tables_and_columns_by_database", empty_catalog)

    assert mod.sync_catalog_embeddings("db", _params(), confirmed_empty=True) == 0
    assert events == [
        "lock:db",
        "read_catalog",
        "read_vdb",
        "delete_vdb",
        "unlock:db",
    ]
    assert vdb.deleted == [sorted(catalog)]


def test_confirmed_empty_cleanup_does_not_delete_when_catalog_was_restored(
    catalog: dict[str, list],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    from auto_ontology.connectors.registry import StaleScopeError

    vdb = _Vdb(catalog)
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kw: vdb)
    monkeypatch.setattr(mod, "hold_scope", lambda _db: nullcontext())
    monkeypatch.setattr(
        mod, "fetch_tables_and_columns_by_database", lambda _db: _frames()
    )

    with pytest.raises(StaleScopeError, match="catalog was populated concurrently"):
        mod.sync_catalog_embeddings("db", _params(), confirmed_empty=True)
    assert vdb.deleted == []


def test_confirmed_empty_cleanup_does_not_delete_when_scope_token_is_stale(
    catalog: dict[str, list],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    from auto_ontology.connectors.registry import StaleScopeError

    vdb = _Vdb(catalog)
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kw: vdb)
    monkeypatch.setattr(mod, "hold_scope", lambda _db: nullcontext())
    monkeypatch.setattr(
        mod,
        "is_scope_authorized",
        lambda _db, _token: False,
    )
    monkeypatch.setattr(
        mod,
        "fetch_tables_and_columns_by_database",
        lambda _db: (pd.DataFrame(), pd.DataFrame()),
    )

    with pytest.raises(StaleScopeError, match="saved connection scope"):
        mod.sync_catalog_embeddings(
            "db",
            _params(),
            confirmed_empty=True,
            authorized_scope_token=("rev-1", ("hidden",), "", "", "old_user"),
        )
    assert vdb.deleted == []


def test_ordinary_sync_holds_share_scope_from_catalog_read_through_delete_superseded(
    catalog: dict[str, list],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Iterator
    from contextlib import contextmanager

    events: list[str] = []
    # Force one changed row so delete_superseded runs on the ordinary sync path.
    stale_catalog = {
        **catalog,
        "t1": [("old text", MODEL, "row-t1-old")],
    }
    vdb = _Vdb(stale_catalog)
    _use(monkeypatch, vdb)
    _embed_everything(monkeypatch)

    @contextmanager
    def fake_share_scope(database_name: str) -> Iterator[None]:
        events.append(f"share_lock:{database_name}")
        try:
            yield
        finally:
            events.append(f"share_unlock:{database_name}")

    orig_fetch_catalog = mod.fetch_tables_and_columns_by_database
    orig_run = vdb.run
    orig_delete_superseded = vdb.delete_superseded

    def tracked_catalog(db: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        events.append("read_catalog")
        return orig_fetch_catalog(db)

    def tracked_run(records: Any, *, upsert: bool = False) -> int:
        events.append("vdb_run")
        return orig_run(records, upsert=upsert)

    def tracked_delete_superseded(old_rows: dict[str, list[str]]) -> int:
        events.append("delete_superseded")
        return orig_delete_superseded(old_rows)

    monkeypatch.setattr(mod, "share_scope", fake_share_scope)
    monkeypatch.setattr(mod, "fetch_tables_and_columns_by_database", tracked_catalog)
    vdb.run = tracked_run  # type: ignore[method-assign]
    vdb.delete_superseded = tracked_delete_superseded  # type: ignore[method-assign]

    assert mod.sync_catalog_embeddings("db", _params()) == 1
    assert events == [
        "share_lock:db",
        "read_catalog",
        "vdb_run",
        "delete_superseded",
        "share_unlock:db",
    ]


def test_ordinary_sync_raises_stale_scope_error_before_touching_vdb(
    catalog: dict[str, list],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    from auto_ontology.connectors.registry import StaleScopeError

    vdb = _Vdb(catalog)
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kw: vdb)
    monkeypatch.setattr(mod, "share_scope", lambda _db: nullcontext())
    monkeypatch.setattr(mod, "is_scope_authorized", lambda _db, _token: False)

    with pytest.raises(StaleScopeError, match="saved connection scope"):
        mod.sync_catalog_embeddings(
            "db",
            _params(),
            authorized_scope_token=("rev-1", (), "", "", "old_user"),
        )
    assert vdb.written == []
    assert vdb.deleted == []


def test_ordinary_empty_sync_reconciles_pending_cleanup_under_exclusive_lock(
    catalog: dict[str, list],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Iterator
    from contextlib import contextmanager

    events: list[str] = []
    vdb = _Vdb(catalog)
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kw: vdb)

    @contextmanager
    def fake_share_scope(database_name: str) -> Iterator[None]:
        events.append(f"share_lock:{database_name}")
        try:
            yield
        finally:
            events.append(f"share_unlock:{database_name}")

    @contextmanager
    def fake_hold_scope(database_name: str) -> Iterator[None]:
        events.append(f"hold_lock:{database_name}")
        try:
            yield
        finally:
            events.append(f"hold_unlock:{database_name}")

    def clear_pending(database_name: str | None) -> None:
        events.append(f"clear_pending:{database_name}")

    monkeypatch.setattr(mod, "share_scope", fake_share_scope)
    monkeypatch.setattr(mod, "hold_scope", fake_hold_scope)
    monkeypatch.setattr(mod, "has_pending_empty_vector_cleanup", lambda _db: True)
    monkeypatch.setattr(mod, "clear_empty_vector_cleanup_pending", clear_pending)
    monkeypatch.setattr(
        mod,
        "fetch_tables_and_columns_by_database",
        lambda _db: (pd.DataFrame(), pd.DataFrame()),
    )

    assert mod.sync_catalog_embeddings("db", _params()) == 0
    assert events == [
        "share_lock:db",
        "share_unlock:db",
        "hold_lock:db",
        "clear_pending:db",
        "hold_unlock:db",
    ]
    assert vdb.deleted == [sorted(catalog)]


def test_existing_marker_table_does_not_require_runtime_ddl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from auto_ontology.catalog.store import empty_cleanup

    store = Mock()
    store.query_read.return_value = [{"name": "vdb.empty_vector_cleanup_pending"}]
    monkeypatch.setattr(empty_cleanup, "store", lambda: store)
    monkeypatch.setattr(empty_cleanup, "_is_postgres", lambda: True)
    empty_cleanup.ensure_empty_vector_cleanup_table()
    store.query_read.assert_called_once()
    store.query_write.assert_not_called()
