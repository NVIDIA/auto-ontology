# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repairing a stored graph narrows itself where a mistake would stick."""

from __future__ import annotations

import types
from typing import Any

import pytest
import sqlalchemy as sa

from auto_ontology.conversations.semantic import repair


def test_deleting_an_edge_matches_its_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """A semantic edge with the same endpoints and role is a different row."""
    edge = sa.Table(
        "conversation_edge",
        sa.MetaData(),
        sa.Column("source_id", sa.Text, primary_key=True),
        sa.Column("target_id", sa.Text, primary_key=True),
        sa.Column("type", sa.Text, primary_key=True),
        sa.Column("role", sa.Text, primary_key=True),
        sa.Column("evidence", sa.Text, nullable=True),
    )
    statements: list[Any] = []

    class Store:
        def query_write(self, statement: Any) -> list[Any]:
            statements.append(statement)
            return [("supersedes",)]

    sys_modules = __import__("sys").modules
    schema = types.ModuleType("auto_ontology.dal.schema")
    schema.conversation_edge = edge  # type: ignore[attr-defined]
    session = types.ModuleType("auto_ontology.dal.session")
    session.store = Store  # type: ignore[attr-defined]
    dal = types.ModuleType("auto_ontology.dal")
    dal.schema = schema  # type: ignore[attr-defined]
    dal.session = session  # type: ignore[attr-defined]
    monkeypatch.setitem(sys_modules, "auto_ontology.dal", dal)
    monkeypatch.setitem(sys_modules, "auto_ontology.dal.schema", schema)
    monkeypatch.setitem(sys_modules, "auto_ontology.dal.session", session)

    draft = object()
    row = {
        "source_id": "a",
        "target_id": "b",
        "type": "knowledge",
        "role": "supersedes",
        "evidence": "the quote that was judged",
    }
    assert repair._delete({id(draft): row}, [draft]) == 1

    [statement] = statements
    sql = str(statement.compile(compile_kwargs={"literal_binds": True}))
    assert "conversation_edge.type = 'knowledge'" in sql
    # The quote as well as the key: a rebuild committing during verification
    # can put different evidence under these same four columns, and that row
    # was never judged.
    assert "the quote that was judged" in sql


def test_an_edge_nobody_read_is_not_reported_as_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``checked`` is what a model ruled on, not what was handed to it.

    An edge citing a turn this run does not have is set aside as unchecked --
    an unasked question, not a verdict -- so counting it would report a clean
    pass over an edge nobody read.
    """
    from auto_ontology.conversations.semantic.verify import VerificationReport

    report = VerificationReport()
    report.supported.append(object())  # type: ignore[arg-type]
    report.unchecked.append(object())  # type: ignore[arg-type]

    monkeypatch.setattr(
        "auto_ontology.conversations.semantic.store.fetch_nodes",
        lambda *a, **k: [{"id": "n1"}],
    )
    monkeypatch.setattr(
        "auto_ontology.conversations.semantic.store.fetch_edges",
        lambda *a, **k: [
            {
                "source_name": "a",
                "target_name": "b",
                "role": "built_with",
                "turn_indexes": [1],
                "evidence": "",
            },
            {
                "source_name": "c",
                "target_name": "d",
                "role": "built_with",
                "turn_indexes": [999],
                "evidence": "",
            },
        ],
    )
    monkeypatch.setattr(
        "auto_ontology.conversations.store.fetch_turns", lambda *a, **k: [object()]
    )
    monkeypatch.setattr(
        "auto_ontology.conversations.semantic.windows.build_windows",
        lambda *a, **k: [
            types.SimpleNamespace(turn_indexes=[1], texts=["a turn"]),
        ],
    )
    monkeypatch.setattr(
        "auto_ontology.conversations.semantic.verify.verify_edges",
        lambda *a, **k: report,
    )
    monkeypatch.setattr(repair, "_check_citations", lambda *a, **k: None)

    result = repair.repair_stored_graph(database_name="beam", conversation_id="2")

    # Two edges were handed over; one was ruled on.
    assert result.checked == 1


def test_an_apply_run_clears_the_index_even_with_nothing_to_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recovery path for a run that died between the delete and the clear.

    The edge rows commit first, so such a run leaves its deleted edges in the
    path index. The next run sees nothing unsupported -- that earlier delete
    did succeed -- so if it returned early on ``not wrong`` nothing would ever
    clear them.
    """
    from auto_ontology.conversations.semantic.verify import VerificationReport

    report = VerificationReport()
    report.supported.append(object())  # type: ignore[arg-type]
    rebuilt: list[str] = []

    monkeypatch.setattr(
        "auto_ontology.conversations.semantic.store.fetch_nodes",
        lambda *a, **k: [{"id": "n1"}],
    )
    monkeypatch.setattr(
        "auto_ontology.conversations.semantic.store.fetch_edges",
        lambda *a, **k: [
            {
                "source_name": "a",
                "target_name": "b",
                "role": "built_with",
                "turn_indexes": [1],
                "evidence": "",
            }
        ],
    )
    monkeypatch.setattr(
        "auto_ontology.conversations.store.fetch_turns", lambda *a, **k: [object()]
    )
    monkeypatch.setattr(
        "auto_ontology.conversations.semantic.windows.build_windows",
        lambda *a, **k: [types.SimpleNamespace(turn_indexes=[1], texts=["a turn"])],
    )
    monkeypatch.setattr(
        "auto_ontology.conversations.semantic.verify.verify_edges",
        lambda *a, **k: report,
    )
    monkeypatch.setattr(repair, "_check_citations", lambda *a, **k: None)
    monkeypatch.setattr(
        repair,
        "_reembed_paths",
        lambda *, database_name, conversation_id: (
            rebuilt.append(conversation_id) or 1
        ),
    )

    result = repair.repair_stored_graph(
        database_name="beam", conversation_id="2", apply=True
    )

    assert result.deleted == 0
    assert rebuilt == ["2"], "an apply run must clear the index even with no deletes"


def test_old_path_vectors_go_even_if_none_replace_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The case repair exists for: the last unsupported edge was the only edge.

    Embedding then has nothing to write and reports zero, and if the deletion
    rode along with that write the vectors of the edges just removed would stay
    in the index -- where a second repair, finding nothing unsupported, would
    never look at them again.
    """
    deleted: list[tuple[str, str]] = []
    resets: list[bool] = []

    class Vdb:
        def delete_by_conversation(self, database_name: str, cid: str) -> None:
            deleted.append((database_name, cid))

    vdb_module = types.ModuleType("auto_ontology.vdb")
    vdb_module.get_one_hop_path_vdb = lambda **_: Vdb()  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "auto_ontology.vdb", vdb_module)

    def embed(*, database_name: str, conversation_id: str, reset: bool) -> int:
        resets.append(reset)
        return 0

    monkeypatch.setattr(
        "auto_ontology.conversations.semantic.pipeline._embed_paths", embed
    )

    assert repair._reembed_paths(database_name="beam", conversation_id="2") == 0

    assert deleted == [("beam", "2")]
    # ``reset`` off, so the clearing is not attempted twice -- and, more to the
    # point, is not the write's to skip.
    assert resets == [False]


def _report(**kwargs: object) -> repair.RepairReport:
    settled = {
        "checked": 4,
        "unsupported": 2,
        "deleted": 2,
        "applied": True,
        "paths": 7,
        "edges_left": 3,
    }
    return repair.RepairReport(**{**settled, **kwargs})  # type: ignore[arg-type]


class TestWhatCountsAsAFinishedRepair:
    """A partial repair looks exactly like a whole one, so it has to say so.

    The edges that survive a short delete are the unsupported ones, and the
    next pass finds them again and reports the same count. Nothing raises --
    the deletes that landed are committed and worth keeping -- so the exit
    code is the only thing that can stop a scripted run.
    """

    def test_a_report_only_pass_never_complains(self) -> None:
        # It changed nothing, so there is nothing for it to have half-done.
        assert _report(applied=False, deleted=0, paths=0).incomplete == ""

    def test_a_whole_repair_is_silent(self) -> None:
        assert _report().incomplete == ""

    def test_a_short_delete_says_how_short(self) -> None:
        problem = _report(unsupported=5, deleted=2).incomplete
        assert "2 edge row(s) of 5" in problem

    def test_an_emptied_index_is_caught_while_edges_remain(self) -> None:
        assert "path route" in _report(paths=0).incomplete

    def test_an_empty_index_is_fine_once_the_edges_are_gone(self) -> None:
        # The case repair exists for: the last unsupported edge was the only
        # edge. Nothing to index is not a failure to index.
        assert _report(paths=0, edges_left=0).incomplete == ""


def test_the_command_exits_non_zero_on_a_partial_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["repair", "--database-name", "beam", "--apply", "2"]
    )
    monkeypatch.setattr(repair, "repair_stored_graph", lambda **_: _report(deleted=1))

    assert repair.main() == 1


def test_the_command_exits_zero_when_the_repair_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["repair", "--database-name", "beam", "--apply", "2"]
    )
    monkeypatch.setattr(repair, "repair_stored_graph", lambda **_: _report())

    assert repair.main() == 0
