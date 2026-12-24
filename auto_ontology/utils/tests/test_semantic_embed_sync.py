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

    def fetch_placement_rows_for_diff(
        self, labels: list[str], *, database_name: str | None = None
    ) -> dict[tuple[str, str], list[tuple[str, str | None, str]]]:
        self.calls.append("fetch_stored")
        self.fetch_calls.append((list(labels), database_name))
        if database_name is None:
            return dict(self.stored)
        return {k: v for k, v in self.stored.items() if k[1] == database_name}

    def delete_placements(self, placements: list[tuple[str, str]]) -> int:
        self.calls.append("delete_placements")
        self.deleted_placements.append(list(placements))
        for p in placements:
            self.stored.pop(p, None)
        return len(placements)

    def run(self, records: list, *, by_placement: bool = False) -> int:
        assert by_placement, (
            "semantic sync must upsert by (id, database_name) placement"
        )
        self.calls.append("write")
        written_now = [
            (str(r["metadata"]["id"]), r["metadata"].get("database_name") or "")
            for batch in records
            for r in batch
        ]
        self.written.extend(written_now)
        return len(written_now)

    def delete_superseded_placements(
        self, old_rows: dict[tuple[str, str], list[str]]
    ) -> int:
        self.calls.append("delete_superseded")
        self.superseded.append(old_rows)
        return sum(len(v) for v in old_rows.values())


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
        lambda: [_row("ca1", "db_a", "custom_analysis: CA1", label="CustomAnalysis")],
    )
    monkeypatch.setattr(
        pql_dal,
        "fetch_all_pql_analysis_embed_rows",
        lambda: [_row("pql1", None, "pql_analysis: PQL1", label="PqlAnalysis")],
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
        lambda analysis_id: [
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
        lambda analysis_id: [
            {"id": "pql-1", "name": "Churn", "text": "pql_analysis: Churn"}
        ],
    )
    pql_rows = pql_dal.fetch_all_pql_analysis_embed_rows()
    assert len(pql_rows) == 1
    assert pql_rows[0]["metadata"]["label"] == "PqlAnalysis"
    assert pql_rows[0]["metadata"]["database_name"] is None
