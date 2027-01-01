# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for semantic embedding reconciliation and its CLI."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest


def _row(
    node_id: str, database_name: str | None, text: str, label: str = "Term"
) -> dict[str, Any]:
    return {
        "text": text,
        "path": f"semantic:{node_id}",
        "page_number": -1,
        "metadata": {
            "id": node_id,
            "label": label,
            "database_name": database_name,
        },
    }


def _params(model: str = "embed-v1") -> Any:
    return SimpleNamespace(model_name=model)


class _FakeSemanticVDB:
    def __init__(
        self, stored: dict[tuple[str, str], list[tuple[str, str | None, str]]]
    ) -> None:
        self.stored = dict(stored)
        self.calls: list[str] = []
        self.fetch_calls: list[tuple[list[str], str | None]] = []
        self.written: list[tuple[str, str]] = []
        self.deleted_placements: list[list[tuple[str, str]]] = []
        self.superseded: list[dict[tuple[str, str], list[str]]] = []
        self.advisory_locks: list[tuple[int, ...]] = []
        self.live_sql_seen: list[str | None] = []

    def fetch_placement_rows_for_diff(
        self, labels: list[str], *, database_name: str | None = None
    ) -> dict[tuple[str, str], list[tuple]]:
        self.calls.append("fetch_stored")
        self.fetch_calls.append((list(labels), database_name))
        if database_name is None:
            return dict(self.stored)
        return {k: v for k, v in self.stored.items() if k[1] == database_name}

    def prune_placements(
        self,
        placements: list[tuple[str, str]],
        confirm_removed: Any = None,
        *,
        advisory_locks: tuple[int, ...] = (),
        live_placements_sql: str | None = None,
    ) -> int:
        self.calls.append("prune_placements")
        self.advisory_locks.append(advisory_locks)
        self.live_sql_seen.append(live_placements_sql)
        target = (
            sorted(confirm_removed(set(placements)))
            if confirm_removed is not None
            else list(placements)
        )
        if not target:
            return 0
        self.deleted_placements.append(target)
        for p in target:
            self.stored.pop(p, None)
        return len(target)

    def publish_placements(
        self,
        records: list,
        superseded: dict[tuple[str, str], list[str]],
        *,
        filter_current: Any = None,
        expected_models: dict[str, str | None] | None = None,
    ) -> int:
        self.calls.append("publish_placements")
        flat = [r for batch in records for r in batch]
        current = filter_current(flat) if filter_current is not None else flat
        if not current:
            return 0
        written_now = [
            (str(r["metadata"]["id"]), r["metadata"].get("database_name") or "")
            for r in current
        ]
        self.written.extend(written_now)
        written_keys = set(written_now)
        kept_superseded = {k: v for k, v in superseded.items() if k in written_keys}
        if kept_superseded:
            self.superseded.append(kept_superseded)
        return len(written_now)


def _install_embed_ok(monkeypatch: pytest.MonkeyPatch, mod: Any) -> None:
    def fake_chunks(rows: Any, params: Any, label: str = "") -> Any:
        items = list(rows)
        if items:
            yield pd.DataFrame(
                [
                    {**r, "metadata": {**r["metadata"], "embedding": [0.1, 0.2]}}
                    for r in items
                ]
            )

    monkeypatch.setattr(mod, "batch_embed_chunks", fake_chunks)


@pytest.mark.parametrize(
    ("seed", "writer"),
    [(None, "sync"), ("old", "sync"), ("initial", "sync"), (None, "inline")],
)
def test_delayed_rebuild_cannot_revert_a_concurrent_model_switch(
    monkeypatch: pytest.MonkeyPatch, seed: str | None, writer: str
) -> None:
    """The winner commits on another connection while the first call embeds."""
    import uuid

    import psycopg
    from psycopg import sql

    import auto_ontology.semantic.embed as inline
    import auto_ontology.utils.semantic_embed_sync as mod
    from auto_ontology.infra.postgres import get_postgres_connection_string
    from auto_ontology.vdb.postgres import PostgresVDB

    try:
        dsn = get_postgres_connection_string()
        psycopg.connect(dsn, connect_timeout=3).close()
    except (KeyError, psycopg.OperationalError) as exc:
        pytest.skip(f"postgres not reachable: {exc}")
    name = f"model_race_{uuid.uuid4().hex[:10]}"
    vdb = PostgresVDB(connection_string=dsn, collection_name=name, schema_name="vdb")
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    term = {"id": "t1", "name": "shop"}
    switch = False

    def source(**kwargs: Any) -> list[dict[str, Any]]:
        # Same source throughout; only the vector writer and model differ.
        if writer == "inline":
            return inline._build_rows("shop", term, [])
        return [_row("t1", "shop", "same text")]

    def embed(rows: list[dict], params: Any) -> pd.DataFrame:
        for row in rows:
            row["metadata"]["embedding"] = [0.001] * 2048
        return pd.DataFrame(rows)

    monkeypatch.setattr(mod, "build_all_semantic_rows", source)
    monkeypatch.setattr(inline, "_fetch_notes", lambda terms, attrs: inline._Notes())
    monkeypatch.setattr(inline, "batch_embed", embed)

    def chunks(rows: list[dict], params: Any, **kwargs: Any) -> Any:
        if not rows:
            return
        if switch and params.model_name == "old":
            if writer == "inline":
                embedder = inline.SemanticEmbedder("shop", _params("new"), vdb)
                assert embedder.embed_term(term, []) == 1
            else:
                assert mod.sync_semantic_embeddings(_params("new"), strict=True) == 1
        yield embed(rows, params)

    monkeypatch.setattr(mod, "batch_embed_chunks", chunks)
    try:
        if seed:
            assert mod.sync_semantic_embeddings(_params(seed), strict=True) == 1
        switch = True
        with pytest.raises(mod.IncompleteSyncError, match="model") as error:
            mod.sync_semantic_embeddings(
                _params("old"), force=seed == "old", strict=True
            )
        # Do not advise rerunning the old configuration.
        assert not error.value.retryable
        stored = vdb.fetch_placement_rows_for_diff(["Term"])
        assert [r[1] for r in stored[("t1", "shop")]] == ["new"]
        assert mod.sync_semantic_embeddings(_params("new"), strict=True) == 0
    finally:
        vdb.close()
        with psycopg.connect(dsn) as conn:
            conn.execute(
                sql.SQL("DROP TABLE IF EXISTS vdb.{}").format(sql.Identifier(name))
            )


def test_unchanged_and_changed_multi_db_placements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB(
        {
            ("t1", "db_a"): [("Term: Order. Old", "embed-v1", "row-a")],
            ("t1", "db_b"): [("Term: Order. New", "embed-v1", "row-b")],
            ("pql1", ""): [("pql_analysis: Predict", "embed-v1", "row-pql")],
        }
    )
    wanted = [
        _row("t1", "db_a", "Term: Order. New"),
        _row("t1", "db_b", "Term: Order. New"),
        _row("pql1", None, "pql_analysis: Predict", label="PqlAnalysis"),
        _row("ca1", "db_a", "custom_analysis: Sales", label="CustomAnalysis"),
    ]
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", lambda **kw: wanted)
    _install_embed_ok(monkeypatch, mod)

    written = mod.sync_semantic_embeddings(_params("embed-v1"))

    assert written == 2
    assert sorted(vdb.written) == [("ca1", "db_a"), ("t1", "db_a")]
    assert vdb.superseded == [{("t1", "db_a"): ["row-a"]}]
    assert vdb.deleted_placements == []


def test_prune_is_opt_in_and_scoped_by_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    stored = {
        ("t1", "db_a"): [("Term: Order. Same", "embed-v1", "row-a")],
        ("t1", "db_b"): [("Term: Order. Same", "embed-v1", "row-b")],
        ("gone", "db_a"): [("Term: Gone.", "embed-v1", "row-gone")],
    }
    wanted = [_row("t1", "db_a", "Term: Order. Same")]

    vdb_no_prune = _FakeSemanticVDB(stored)
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb_no_prune)
    monkeypatch.setattr(mod, "build_all_semantic_rows", lambda **kw: wanted)
    _install_embed_ok(monkeypatch, mod)

    assert mod.sync_semantic_embeddings(_params(), prune=False) == 0
    assert vdb_no_prune.deleted_placements == []

    vdb_prune = _FakeSemanticVDB(stored)
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb_prune)
    assert mod.sync_semantic_embeddings(_params(), prune=True) == 0
    assert vdb_prune.deleted_placements == [[("gone", "db_a"), ("t1", "db_b")]]


def test_reads_stored_before_wanted_avoiding_concurrent_add_prune(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB({("t1", "db_a"): [("Term: Order.", "embed-v1", "row-1")]})
    events: list[str] = []

    def build_rows(**kw: Any) -> list[dict[str, Any]]:
        events.append("read_wanted")
        # Even if a concurrent writer inserted t2 before read_wanted, stored was
        # already read earlier without t2, so t2 cannot appear in diff.removed.
        vdb.stored[("t2", "db_a")] = [("Term: New.", "embed-v1", "row-2")]
        return [
            _row("t1", "db_a", "Term: Order."),
            _row("t2", "db_a", "Term: New."),
        ]

    orig_fetch = vdb.fetch_placement_rows_for_diff

    def tracked_fetch(labels: list[str], *, database_name: str | None = None) -> Any:
        events.append("read_stored")
        return orig_fetch(labels, database_name=database_name)

    monkeypatch.setattr(vdb, "fetch_placement_rows_for_diff", tracked_fetch)
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", build_rows)
    _install_embed_ok(monkeypatch, mod)

    mod.sync_semantic_embeddings(_params(), prune=True)

    assert events[:2] == ["read_stored", "read_wanted"]
    assert vdb.deleted_placements == []


def test_empty_wanted_leaves_vdb_untouched_and_strict_raises_non_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod
    from auto_ontology.utils.catalog_embed_sync import IncompleteSyncError

    vdb = _FakeSemanticVDB({("t1", "db_a"): [("Term: Order.", "embed-v1", "row-1")]})
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", lambda **kw: [])

    assert (
        mod.sync_semantic_embeddings(_params(), database_name="typo", prune=True) == 0
    )
    assert vdb.deleted_placements == []
    assert vdb.written == []

    with pytest.raises(IncompleteSyncError, match="No semantic nodes") as exc_info:
        mod.sync_semantic_embeddings(_params(), database_name="typo", strict=True)
    assert exc_info.value.retryable is False


def test_partial_embed_failure_preserves_old_row_and_strict_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod
    from auto_ontology.utils.catalog_embed_sync import IncompleteSyncError

    vdb = _FakeSemanticVDB({("t1", "db_a"): [("Term: Old.", "embed-v1", "row-old")]})
    wanted = [_row("t1", "db_a", "Term: New.")]
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", lambda **kw: wanted)
    monkeypatch.setattr(
        mod, "batch_embed_chunks", lambda rows, params, label="": iter(())
    )

    assert mod.sync_semantic_embeddings(_params()) == 0
    assert vdb.superseded == []

    with pytest.raises(IncompleteSyncError, match="were not embedded") as exc_info:
        mod.sync_semantic_embeddings(_params(), strict=True)
    assert exc_info.value.retryable is True


def test_force_re_embeds_unchanged_rows_and_cleans_old_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB(
        {
            ("t1", "db_a"): [("Term: Order.", "embed-v0", "row-a")],
            ("t1", "db_b"): [("Term: Order.", "embed-v1", "row-b")],
        }
    )
    wanted = [
        _row("t1", "db_a", "Term: Order."),
        _row("t1", "db_b", "Term: Order."),
    ]
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", lambda **kw: wanted)
    _install_embed_ok(monkeypatch, mod)

    written = mod.sync_semantic_embeddings(_params("embed-v1"), force=True)

    assert written == 2
    assert vdb.superseded == [
        {
            ("t1", "db_a"): ["row-a"],
            ("t1", "db_b"): ["row-b"],
        }
    ]


def test_unstamped_rows_warn_once_per_scope(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB({("t1", "db_a"): [("Term: Order.", None, "row-a")]})
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(
        mod,
        "build_all_semantic_rows",
        lambda **kw: [_row("t1", "db_a", "Term: Order.")],
    )
    monkeypatch.setattr(mod, "_warned_unstamped", set())

    with caplog.at_level("WARNING", logger=mod.logger.name):
        mod.sync_semantic_embeddings(_params(), database_name="db_a")
        mod.sync_semantic_embeddings(_params(), database_name="db_a")

    warnings = [r.getMessage() for r in caplog.records if "no embed_model" in r.message]
    assert len(warnings) == 1
    assert "rebuild_semantic_embeddings" in warnings[0]
    assert "--database db_a --force" in warnings[0]


def test_cli_forwards_flags_and_handles_incomplete_sync(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import auto_ontology.utils as utils_mod
    import auto_ontology.utils.rebuild_semantic_embeddings as cli
    import auto_ontology.utils.semantic_embed_sync as sync_mod
    from auto_ontology.utils.catalog_embed_sync import IncompleteSyncError

    seen: list[tuple[Any, dict[str, Any]]] = []

    def fake_sync(params: Any, **kwargs: Any) -> int:
        seen.append((params, kwargs))
        return 4

    monkeypatch.setattr(utils_mod, "get_embed_params", lambda: _params("m2"))
    monkeypatch.setattr(sync_mod, "sync_semantic_embeddings", fake_sync)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rebuild_semantic_embeddings",
            "--database",
            "shop",
            "--force",
            "--prune",
        ],
    )

    cli.main()

    assert seen == [
        (
            _params("m2"),
            {"database_name": "shop", "force": True, "strict": True, "prune": True},
        )
    ]
    assert "4 semantic row(s) written for shop" in capsys.readouterr().out

    def fail_sync(params: Any, **kwargs: Any) -> int:
        raise IncompleteSyncError("1 row(s) failed", retryable=True)

    monkeypatch.setattr(sync_mod, "sync_semantic_embeddings", fail_sync)
    monkeypatch.setattr(sys, "argv", ["rebuild_semantic_embeddings", "--force"])

    with pytest.raises(SystemExit, match="Run it again with --force"):
        cli.main()


def test_build_all_semantic_rows_collects_all_five_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.dal.custom_analyses as ca_dal
    import auto_ontology.dal.model_interchange as mi
    import auto_ontology.dal.pql_analyses as pql_dal

    id_queries = iter(
        [
            [{"id": "t1"}],
            [{"id": "a1"}],
            [{"id": "s1"}],
            [{"id": "t1"}],
            [{"id": "a1"}],
            [{"id": "s1"}],
        ]
    )

    class FakeStore:
        def query_read(self, stmt: object) -> list[dict]:
            return next(id_queries)

    monkeypatch.setattr(mi, "store", lambda: FakeStore())
    monkeypatch.setattr(
        mi,
        "_committed_semantic_rows",
        lambda ids: (
            [
                _row("t1", "db_a", "Term: T1.", label="Term"),
                _row("a1", "db_a", "ColumnAttribute: A1.", label="ColumnAttribute"),
                _row("s1", "db_b", "sql_attribute: s1", label="SqlAttribute"),
            ],
            {"t1", "a1", "s1"},
        ),
    )
    monkeypatch.setattr(
        ca_dal,
        "fetch_all_custom_analysis_embed_rows",
        lambda analysis_ids=None: [
            _row("ca1", "db_a", "custom_analysis: CA1", label="CustomAnalysis")
        ],
    )
    monkeypatch.setattr(
        pql_dal,
        "fetch_all_pql_analysis_embed_rows",
        lambda analysis_ids=None: [
            _row("pql1", None, "pql_analysis: PQL1", label="PqlAnalysis")
        ],
    )

    all_rows = mi.build_all_semantic_rows()
    assert [r["metadata"]["label"] for r in all_rows] == [
        "Term",
        "ColumnAttribute",
        "SqlAttribute",
        "CustomAnalysis",
        "PqlAnalysis",
    ]

    db_a_rows = mi.build_all_semantic_rows(database_name="db_a")
    assert [r["metadata"]["id"] for r in db_a_rows] == ["t1", "a1", "ca1"]


def test_fetch_all_analysis_embed_rows_batched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.dal.custom_analyses as ca_dal
    import auto_ontology.dal.pql_analyses as pql_dal

    monkeypatch.setattr(
        ca_dal,
        "_custom_analysis_docs",
        lambda analysis_id=None, analysis_ids=None: [
            {
                "id": "ca-1",
                "name": "CA1",
                "label": "CustomAnalysis",
                "text": "custom_analysis: CA1, sql: SELECT 1",
            },
            {
                "id": "ca-2",
                "name": "CA2",
                "label": "CustomAnalysis",
                "text": "custom_analysis: CA2, sql: SELECT 2",
            },
        ],
    )

    class FakeCaStore:
        def query_read(self, stmt: object) -> list[dict]:
            return [{"analysis_id": "ca-1", "database_name": "db_a"}]

    monkeypatch.setattr(ca_dal, "store", lambda: FakeCaStore())
    ca_rows = ca_dal.fetch_all_custom_analysis_embed_rows()
    assert [(r["metadata"]["id"], r["metadata"]["database_name"]) for r in ca_rows] == [
        ("ca-1", "db_a"),
        ("ca-2", None),
    ]

    monkeypatch.setattr(
        pql_dal,
        "_pql_analysis_docs",
        lambda analysis_id=None, analysis_ids=None: [
            {"id": "pql-1", "name": "Churn", "text": "pql_analysis: Churn"}
        ],
    )
    pql_rows = pql_dal.fetch_all_pql_analysis_embed_rows()
    assert len(pql_rows) == 1
    assert pql_rows[0]["metadata"]["label"] == "PqlAnalysis"
    assert pql_rows[0]["metadata"]["database_name"] is None


def test_metadata_only_change_triggers_reembed_without_force(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB(
        {
            (
                "a1",
                "db_a",
            ): [
                (
                    "ColumnAttribute: Id of Term Order. id",
                    "embed-v1",
                    "row-a1",
                    {
                        "id": "a1",
                        "label": "ColumnAttribute",
                        "is_unique": False,
                        "schema_name": "public",
                    },
                )
            ],
            (
                "t1",
                "db_a",
            ): [
                (
                    "Term: Order.",
                    "embed-v1",
                    "row-t1",
                    {
                        "id": "t1",
                        "label": "Term",
                        "schema_names": ["b", "a"],
                    },
                )
            ],
        }
    )
    wanted = [
        {
            "text": "ColumnAttribute: Id of Term Order. id",
            "metadata": {
                "id": "a1",
                "label": "ColumnAttribute",
                "database_name": "db_a",
                "is_unique": True,
                "schema_name": "public",
            },
        },
        {
            "text": "Term: Order.",
            "metadata": {
                "id": "t1",
                "label": "Term",
                "database_name": "db_a",
                "schema_names": ["a", "b"],
            },
        },
    ]
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", lambda **kw: wanted)
    _install_embed_ok(monkeypatch, mod)

    written = mod.sync_semantic_embeddings(_params("embed-v1"))

    assert written == 1
    assert vdb.written == [("a1", "db_a")]
    assert vdb.superseded == [{("a1", "db_a"): ["row-a1"]}]


def test_unstamped_warning_quotes_empty_and_spaced_database_names(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB(
        {
            ("p1", ""): [("PQL text", None, "r1")],
            ("t1", "my db"): [("Term text", None, "r2")],
        }
    )
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "_warned_unstamped", set())
    monkeypatch.setattr(
        mod,
        "build_all_semantic_rows",
        lambda database_name=None: (
            [_row("p1", "", "PQL text")]
            if database_name == ""
            else [_row("t1", "my db", "Term text")]
        ),
    )

    with caplog.at_level("WARNING", logger=mod.logger.name):
        mod.sync_semantic_embeddings(_params(), database_name="")
        mod.sync_semantic_embeddings(_params(), database_name="my db")

    warnings = [r.getMessage() for r in caplog.records if "no embed_model" in r.message]
    assert "--database '' --force" in warnings[0]
    assert "--database 'my db' --force" in warnings[1]


def test_prune_rechecks_committed_state_and_skips_reattached_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB(
        {
            ("t1", "db_a"): [("Term: Order.", "embed-v1", "row-a")],
            ("t1", "db_b"): [("Term: Order.", "embed-v1", "row-b")],
        }
    )
    calls = 0

    def build_rows(**kw: Any) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return [_row("t1", "db_a", "Term: Order.")]
        # Re-attached before locked prune confirmation ran.
        return [
            _row("t1", "db_a", "Term: Order."),
            _row("t1", "db_b", "Term: Order."),
        ]

    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", build_rows)
    _install_embed_ok(monkeypatch, mod)

    mod.sync_semantic_embeddings(_params(), prune=True)

    assert "prune_placements" in vdb.calls
    assert vdb.deleted_placements == []


@pytest.mark.parametrize("strict", [False, True])
def test_concurrent_edit_or_delete_during_embed_skips_stale_publish(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    strict: bool,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB(
        {
            ("t1", "db_a"): [("Term: T1. v0", "embed-v1", "r1")],
            ("t2", "db_a"): [("Term: T2. v0", "embed-v1", "r2")],
            ("t3", "db_a"): [("Term: T3. v0", "embed-v1", "r3")],
        }
    )
    snapshots = iter(
        [
            [
                _row("t1", "db_a", "Term: T1. v1"),
                _row("t2", "db_a", "Term: T2. v1"),
                _row("t3", "db_a", "Term: T3. v1"),
            ],
            [
                # t1 edited concurrently to v2; t2 deleted; only t3 stayed v1.
                _row("t1", "db_a", "Term: T1. v2"),
                _row("t3", "db_a", "Term: T3. v1"),
            ],
        ]
    )
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", lambda **kw: next(snapshots))
    _install_embed_ok(monkeypatch, mod)

    if strict:
        with pytest.raises(mod.IncompleteSyncError, match="2 of 3") as error:
            mod.sync_semantic_embeddings(_params(), strict=True)
        assert error.value.retryable
    else:
        assert mod.sync_semantic_embeddings(_params()) == 1
        assert "2 of 3" in caplog.text
    assert vdb.written == [("t3", "db_a")]
    assert vdb.superseded == [{("t3", "db_a"): ["r3"]}]

    # Reflect the successful write in the fake and retry against stable sources.
    vdb.stored[("t3", "db_a")] = [("Term: T3. v1", "embed-v1", "new3")]
    live = [_row("t1", "db_a", "Term: T1. v2"), _row("t3", "db_a", "Term: T3. v1")]
    monkeypatch.setattr(mod, "build_all_semantic_rows", lambda **kw: live)
    assert mod.sync_semantic_embeddings(_params(), strict=True) == 1
    assert vdb.written == [("t3", "db_a"), ("t1", "db_a")]
    assert vdb.superseded[-1] == {("t1", "db_a"): ["r1"]}
    assert vdb.deleted_placements == []


def test_strict_reports_fully_filtered_chunk_and_publishes_next_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB({("t1", "db_a"): [("old", "embed-v1", "r1")]})
    first = _row("t1", "db_a", "new")
    sibling = _row("t1", "db_b", "new")
    snapshots = iter([[first, sibling], [sibling], [sibling]])
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", lambda **kw: next(snapshots))

    def chunks(rows: list[dict], params: Any, **kwargs: Any) -> Any:
        for row in rows:
            row["metadata"]["embedding"] = [0.0, -0.2]
            yield pd.DataFrame([row])

    monkeypatch.setattr(mod, "batch_embed_chunks", chunks)
    with pytest.raises(mod.IncompleteSyncError, match="1 of 2") as error:
        mod.sync_semantic_embeddings(_params(), strict=True)
    assert error.value.retryable
    assert vdb.written == [("t1", "db_b")]
    assert vdb.superseded == []


def test_zero_vector_does_not_replace_old_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB({("t1", "db_a"): [("old", "embed-v1", "r1")]})
    wanted = [_row("t1", "db_a", "new"), _row("t2", "db_a", "valid")]
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", lambda **kw: wanted)

    def chunks(rows: list[dict], params: Any, **kwargs: Any) -> Any:
        rows[0]["metadata"]["embedding"] = [0.0, -0.0]
        rows[1]["metadata"]["embedding"] = [0.0, 0.1]
        yield pd.DataFrame(rows)

    monkeypatch.setattr(mod, "batch_embed_chunks", chunks)
    with pytest.raises(mod.IncompleteSyncError, match="1 of 2") as error:
        mod.sync_semantic_embeddings(_params(), strict=True)
    assert error.value.retryable
    assert vdb.written == [("t2", "db_a")]
    assert vdb.superseded == []


def test_filter_current_loads_only_chunk_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod

    vdb = _FakeSemanticVDB({})
    calls: list[tuple[str | None, list[str] | None]] = []

    def build_rows(
        database_name: str | None = None, ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        calls.append((database_name, ids))
        all_rows = [
            _row("t1", "db_a", "Term: T1."),
            _row("t2", "db_a", "Term: T2."),
        ]
        if ids is None:
            return all_rows
        return [r for r in all_rows if r["metadata"]["id"] in ids]

    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(mod, "build_all_semantic_rows", build_rows)

    def chunked(rows: Any, params: Any, label: str = "") -> Any:
        items = list(rows)
        for item in items:
            yield pd.DataFrame(
                [{**item, "metadata": {**item["metadata"], "embedding": [0.1]}}]
            )

    monkeypatch.setattr(mod, "batch_embed_chunks", chunked)

    written = mod.sync_semantic_embeddings(_params(), database_name="db_a")

    assert written == 2
    assert calls == [("db_a", None), ("db_a", ["t1"]), ("db_a", ["t2"])]


def test_prune_passes_advisory_lock_and_live_sql(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.utils.semantic_embed_sync as mod
    from auto_ontology.dal.model_interchange import MODEL_IMPORT_ADVISORY_LOCK

    vdb = _FakeSemanticVDB(
        {
            ("t1", "db_a"): [("Term: T1.", "embed-v1", "r1")],
            ("gone", "db_a"): [("Term: Gone.", "embed-v1", "r2")],
        }
    )
    monkeypatch.setattr(mod, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(
        mod, "build_all_semantic_rows", lambda **kw: [_row("t1", "db_a", "Term: T1.")]
    )
    monkeypatch.setattr(
        mod, "live_semantic_placements_sql", lambda: "SELECT 't1', 'db_a'"
    )
    _install_embed_ok(monkeypatch, mod)

    mod.sync_semantic_embeddings(_params(), prune=True)

    assert vdb.advisory_locks == [(MODEL_IMPORT_ADVISORY_LOCK,)]
    assert vdb.live_sql_seen == ["SELECT 't1', 'db_a'"]


def test_build_all_semantic_rows_and_analysis_fetches_accept_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.dal.custom_analyses as ca_dal
    import auto_ontology.dal.model_interchange as mi
    import auto_ontology.dal.pql_analyses as pql_dal

    seen_ids: list[list[str]] = []

    assert ca_dal.fetch_all_custom_analysis_embed_rows(analysis_ids=[]) == []
    assert pql_dal.fetch_all_pql_analysis_embed_rows(analysis_ids=[]) == []

    monkeypatch.setattr(mi, "store", lambda: pytest.fail("must not scan all ids"))
    monkeypatch.setattr(
        mi,
        "_committed_semantic_rows",
        lambda ids: (
            seen_ids.append(list(ids)) or [_row("t1", "db_a", "Term: T1.")],
            {"t1"},
        ),
    )
    monkeypatch.setattr(
        ca_dal,
        "fetch_all_custom_analysis_embed_rows",
        lambda analysis_ids=None: (
            seen_ids.append(list(analysis_ids or []))
            or [_row("ca1", "db_a", "custom_analysis: CA1", label="CustomAnalysis")]
        ),
    )
    monkeypatch.setattr(
        pql_dal,
        "fetch_all_pql_analysis_embed_rows",
        lambda analysis_ids=None: seen_ids.append(list(analysis_ids or [])) or [],
    )

    rows = mi.build_all_semantic_rows(ids=["t1", "ca1"])
    assert [r["metadata"]["id"] for r in rows] == ["t1", "ca1"]
    assert seen_ids == [["t1", "ca1"], ["t1", "ca1"], ["t1", "ca1"]]
    assert mi.build_all_semantic_rows(ids=[]) == []


def test_live_semantic_placements_sql_compiles_for_all_labels() -> None:
    from auto_ontology.dal.model_interchange import live_semantic_placements_sql

    compiled = live_semantic_placements_sql()
    for table in (
        "term",
        "column_attribute",
        "sql_attribute",
        "custom_analysis",
        "pql_analysis",
    ):
        assert table in compiled
    assert "%s" not in compiled
    assert ":" not in compiled
