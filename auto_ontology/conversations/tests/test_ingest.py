# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.conversations.ingest`.

The store and the embed endpoint are both stubbed: what is under test is the
contract between the steps -- that every turn is upserted under the database,
that the ids come back on the frame the embed step reads, and that the
pgvector reset cannot fire before there is something to write.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import replace
from typing import Any, Iterator
from unittest.mock import patch

import pandas as pd
import pytest

from auto_ontology.catalog.constants import Labels
from auto_ontology.conversations.ingest import (
    ingest_conversation,
    only_adds_turns,
    run_conversation_ingest,
)
from auto_ontology.conversations.model import Conversation, Turn


@contextlib.contextmanager
def _no_transaction() -> Iterator[None]:
    yield


def _conversation(n: int = 2) -> Conversation:
    return Conversation(
        conversation_id="42",
        turns=tuple(
            Turn(
                question=f"q{i}",
                answer=f"a{i}",
                index=i,
                session_index=0,
                time_anchor="March-15-2024",
            )
            for i in range(n)
        ),
        source="chat",
    )


@pytest.fixture
def upserts() -> Iterator[list[tuple[Any, ...]]]:
    """Record every upsert, returning a distinct id per call."""
    calls: list[tuple[Any, ...]] = []

    def _upsert(label: str, match: dict, values: dict, **kwargs: Any) -> str:
        calls.append((label, match, values, kwargs))
        if label == Labels.DB:
            return "db-1"
        return f"turn-{match['turn_index']}"

    with (
        patch("auto_ontology.conversations.ingest.upsert_row", side_effect=_upsert),
        patch("auto_ontology.conversations.ingest.write_transaction", _no_transaction),
        patch(
            "auto_ontology.conversations.ingest._delete_turns_not_in",
            return_value=[],
        ),
        patch(
            "auto_ontology.conversations.ingest._indexable_turn_ids",
            side_effect=lambda database_name, conversation_id: [
                f"turn-{match['turn_index']}"
                for label, match, values, _ in calls
                if label == Labels.CONVERSATION
                and (values["question"].strip() or values["answer"].strip())
            ],
        ),
        patch("auto_ontology.conversations.ingest._stored_turns", return_value={}),
        patch("auto_ontology.conversations.ingest._delete_notes"),
    ):
        yield calls


def _stored(conversation: Conversation) -> dict:
    return {
        t.index: (t.index, t.session_index, t.question, t.answer, t.time_anchor)
        for t in conversation.turns
    }


def test_an_edited_transcript_loses_its_notes(upserts: list) -> None:
    edited = _conversation(2)
    with (
        patch(
            "auto_ontology.conversations.ingest._stored_turns",
            return_value=_stored(_conversation(3)),
        ),
        patch("auto_ontology.conversations.ingest._delete_notes") as delete,
    ):
        ingest_conversation(edited, database_name="beam_42")

    delete.assert_called_once_with("db-1", "42")


def test_turns_only_appended_keep_the_notes(upserts: list) -> None:
    with (
        patch(
            "auto_ontology.conversations.ingest._stored_turns",
            return_value=_stored(_conversation(2)),
        ),
        patch("auto_ontology.conversations.ingest._delete_notes") as delete,
    ):
        ingest_conversation(_conversation(4), database_name="slack")

    delete.assert_not_called()


def test_the_same_transcript_again_keeps_its_notes(upserts: list) -> None:
    same = _conversation(2)
    with (
        patch(
            "auto_ontology.conversations.ingest._stored_turns",
            return_value=_stored(same),
        ),
        patch("auto_ontology.conversations.ingest._delete_notes") as delete,
    ):
        ingest_conversation(same, database_name="beam_42")

    delete.assert_not_called()


def test_a_turn_put_between_stored_ones_loses_the_notes(upserts: list) -> None:
    """Every stored turn is unchanged, and the note on the stretch is not."""
    stored = _stored(_conversation(3))
    del stored[1]
    with (
        patch("auto_ontology.conversations.ingest._stored_turns", return_value=stored),
        patch("auto_ontology.conversations.ingest._delete_notes") as delete,
    ):
        ingest_conversation(_conversation(3), database_name="beam_42")

    delete.assert_called_once_with("db-1", "42")


def test_the_first_turns_of_a_transcript_lose_any_notes_already_there(
    upserts: list,
) -> None:
    with (
        patch("auto_ontology.conversations.ingest._stored_turns", return_value={}),
        patch("auto_ontology.conversations.ingest._delete_notes") as delete,
    ):
        ingest_conversation(_conversation(3), database_name="beam_42")

    delete.assert_called_once_with("db-1", "42")


@pytest.mark.parametrize(
    ("stored", "added_only"), [(2, True), (4, True), (5, False), (0, False)]
)
def test_only_turns_past_the_stored_ones_are_an_addition(
    stored: int, added_only: bool
) -> None:
    """No stored turns is not one: nothing says what a leftover graph was built on."""
    with (
        patch("auto_ontology.conversations.ingest.resolve_id", return_value="db-1"),
        patch(
            "auto_ontology.conversations.ingest._stored_turns",
            return_value=_stored(_conversation(stored)),
        ),
    ):
        assert only_adds_turns("beam_42", "42", _conversation(4).turns) is added_only


def test_turns_for_a_database_that_is_not_there_are_not_an_addition() -> None:
    with patch("auto_ontology.conversations.ingest.resolve_id", return_value=None):
        assert not only_adds_turns("gone", "42", _conversation(1).turns)


def test_turns_the_new_transcript_lacks_are_deleted(upserts: list) -> None:
    """A shorter re-ingest must not leave the old tail behind."""
    with patch(
        "auto_ontology.conversations.ingest._delete_turns_not_in", return_value=[]
    ) as delete:
        ingest_conversation(_conversation(2), database_name="beam_42")

    assert delete.call_args.kwargs == {
        "database_id": "db-1",
        "conversation_id": "42",
        "keep": [0, 1],
    }


def test_the_vectors_of_deleted_turns_are_dropped(upserts: list) -> None:
    vdb = _FakeVdb()
    with (
        patch(
            "auto_ontology.conversations.ingest._delete_turns_not_in",
            return_value=["turn-2", "turn-3"],
        ),
        patch(
            "auto_ontology.conversations.ingest.get_conversation_vdb",
            return_value=vdb,
        ) as get_vdb,
    ):
        ingest_conversation(_conversation(2), database_name="shared")

    # The store is not bound to a database; scoping is per call.
    get_vdb.assert_called_with()
    assert vdb.deleted == ["turn-2", "turn-3"]


def test_nothing_removed_leaves_the_vectors_alone(upserts: list) -> None:
    with patch("auto_ontology.conversations.ingest.get_conversation_vdb") as get_vdb:
        ingest_conversation(_conversation(2), database_name="shared")

    get_vdb.assert_not_called()


def test_writes_the_database_then_every_turn(upserts: list) -> None:
    frame = ingest_conversation(_conversation(2), database_name="beam_42")

    assert [call[0] for call in upserts] == [
        Labels.DB,
        Labels.CONVERSATION,
        Labels.CONVERSATION,
    ]
    assert list(frame["id"]) == ["turn-0", "turn-1"]
    assert list(frame["question"]) == ["q0", "q1"]


def test_every_turn_records_the_format_it_was_read_from(upserts: list) -> None:
    conversation = replace(_conversation(2), source="slack")

    ingest_conversation(conversation, database_name="slack_v1_qa")

    turns = [call for call in upserts if call[0] == Labels.CONVERSATION]
    assert [values["source"] for _l, _m, values, _k in turns] == ["slack", "slack"]
    # Also on a re-ingest, or a turn stored as one format stays that format.
    assert all(kwargs["on_match"]["source"] == "slack" for *_, kwargs in turns)


def test_the_database_row_is_not_marked_with_the_format(upserts: list) -> None:
    # A database can hold transcripts of both formats, and a dialect on an
    # upload scope would keep it from being cleaned up once emptied.
    ingest_conversation(_conversation(1), database_name="beam_42")

    label, _match, values, _kwargs = upserts[0]
    assert label == Labels.DB
    assert values == {"name": "beam_42"}


def test_a_conversation_with_no_source_is_refused(upserts: list) -> None:
    with pytest.raises(ValueError, match="no source"):
        ingest_conversation(
            replace(_conversation(1), source=None), database_name="beam_42"
        )

    assert upserts == []


def test_every_turn_hangs_off_the_database(upserts: list) -> None:
    """Without the parent id the row fails its NOT NULL, not its test."""
    ingest_conversation(_conversation(2), database_name="beam_42")

    for label, _match, _values, kwargs in upserts:
        if label == Labels.CONVERSATION:
            assert kwargs["parent_id"] == "db-1"


def test_upsert_is_keyed_on_the_turn_position(upserts: list) -> None:
    ingest_conversation(_conversation(1), database_name="beam_42")

    _label, match, _values, _kwargs = upserts[1]
    assert match == {"conversation_id": "42", "turn_index": 0}


def test_an_existing_turn_is_updated_not_left_alone(upserts: list) -> None:
    """An edited transcript must change the stored text, not just resolve it."""
    ingest_conversation(_conversation(1), database_name="beam_42")

    _label, _match, values, kwargs = upserts[1]
    assert kwargs["on_match"] == values
    assert values["question"] == "q0"


def test_a_conversation_with_no_turns_writes_nothing(upserts: list) -> None:
    frame = ingest_conversation(
        Conversation(conversation_id="42"), database_name="beam_42"
    )

    assert upserts == []
    assert frame.empty
    assert "question" in frame.columns


def test_run_ingest_embeds_and_writes(upserts: list) -> None:
    vdb = _FakeVdb(written=3)
    with _embedding([pd.DataFrame([{"text": "t"}])], vdb) as get_vdb:
        written = run_conversation_ingest(_conversation(2), database_name="beam_42")

    assert written == 3
    # The store is not bound to a database; scoping is per call.
    get_vdb.assert_called_with()
    # Under each turn's id, so a re-ingest replaces rather than adds a copy.
    assert vdb.upserts == [True]


def test_reset_clears_only_this_conversation(upserts: list) -> None:
    """Others sharing the database keep their vectors."""
    vdb = _FakeVdb()
    with _embedding([pd.DataFrame([{"text": "t"}])], vdb):
        run_conversation_ingest(_conversation(1), database_name="shared")

    assert [(db, conv) for db, conv, _keep in vdb.cleared] == [("shared", "42")]


def test_reset_runs_after_every_write(upserts: list) -> None:
    """#967: clearing first left nothing if a write failed in between."""
    vdb = _FakeVdb()
    chunks = [pd.DataFrame([{"text": "t"}]), pd.DataFrame([{"text": "u"}])]
    with _embedding(chunks, vdb):
        run_conversation_ingest(_conversation(2), database_name="shared")

    assert vdb.calls == ["write", "write", "clear"]


def test_a_refused_turn_keeps_its_previous_vector(upserts: list) -> None:
    """#967: only ids that are not current turns are cleared.

    A turn the endpoint refused gets no new record, but it is still one of the
    conversation's turns, so its stored vector is spared.
    """
    vdb = _FakeVdb()
    # Three turns, and the chunk comes back with records for only some of them.
    with _embedding([pd.DataFrame([{"text": "t"}])], vdb, records=["r0", "r2"]):
        run_conversation_ingest(_conversation(3), database_name="shared")

    assert vdb.cleared == [("shared", "42", ["turn-0", "turn-1", "turn-2"])]


def test_an_emptied_turn_loses_its_vector(upserts: list) -> None:
    """A turn with nothing said gets no row, so its old vector is not kept."""
    conversation = Conversation(
        conversation_id="42",
        source="chat",
        turns=(
            Turn(question="q0", answer="a0", index=0, session_index=0),
            Turn(question="", answer="", index=1, session_index=0),
        ),
    )
    vdb = _FakeVdb()
    with _embedding([pd.DataFrame([{"text": "t"}])], vdb):
        run_conversation_ingest(conversation, database_name="shared")

    assert vdb.cleared == [("shared", "42", ["turn-0"])]


def test_reset_keeps_the_turns_the_store_has_now(upserts: list) -> None:
    """Not this run's own snapshot: an attempt that outlived its lease and was
    replaced by a longer upload must not delete the newer turns' vectors."""
    vdb = _FakeVdb()
    newer = ["turn-0", "turn-1", "turn-2", "turn-3"]
    with (
        _embedding([pd.DataFrame([{"text": "t"}])], vdb),
        patch(
            "auto_ontology.conversations.ingest._indexable_turn_ids",
            return_value=newer,
        ) as indexable,
    ):
        run_conversation_ingest(_conversation(3), database_name="shared")

    indexable.assert_called_once_with("shared", "42")
    assert vdb.cleared == [("shared", "42", newer)]


def test_a_failed_prune_still_reports_the_writes(
    upserts: list, caplog: pytest.LogCaptureFixture
) -> None:
    """Every turn is indexed before the prune, so a failed keep-list read logs
    and leaves the stale vectors for the next reset instead of failing."""
    vdb = _FakeVdb(written=1)
    with (
        _embedding([pd.DataFrame([{"text": "t"}])], vdb),
        patch(
            "auto_ontology.conversations.ingest._indexable_turn_ids",
            side_effect=RuntimeError("store down"),
        ),
        caplog.at_level(logging.ERROR, logger="auto_ontology.conversations.ingest"),
    ):
        written = run_conversation_ingest(_conversation(1), database_name="shared")

    assert written == 1
    assert vdb.cleared == []
    assert "Could not prune the stale vectors" in caplog.text


def test_reset_can_be_turned_off(upserts: list) -> None:
    vdb = _FakeVdb()
    with _embedding([pd.DataFrame([{"text": "t"}])], vdb):
        run_conversation_ingest(_conversation(1), database_name="shared", reset=False)

    assert vdb.cleared == []
    assert vdb.upserts == [True]


def test_pgvector_is_untouched_when_nothing_embeds(upserts: list) -> None:
    """Resetting before the first usable chunk would delete the live index."""
    with _embedding([pd.DataFrame([{"text": "t"}])], _FakeVdb(), records=[]) as get_vdb:
        written = run_conversation_ingest(_conversation(2), database_name="beam_42")

    assert written == 0
    get_vdb.assert_not_called()


def test_a_blank_database_name_is_refused(upserts: list) -> None:
    with pytest.raises(ValueError, match="database_name"):
        run_conversation_ingest(_conversation(1), database_name="   ")


class _FakeVdb:
    def __init__(self, written: int = 0) -> None:
        self._written = written
        self.deleted: list[str] = []
        self.cleared: list[tuple[str, str, list[str] | None]] = []
        self.upserts: list[bool] = []
        self.calls: list[str] = []

    def run(self, records: Any, *, upsert: bool = False) -> int:
        self.upserts.append(upsert)
        self.calls.append("write")
        return self._written

    def delete_by_conversation(
        self,
        database_name: str,
        conversation_id: str,
        *,
        keep_ids: list[str] | None = None,
    ) -> int:
        self.cleared.append((database_name, conversation_id, keep_ids))
        self.calls.append("clear")
        return 1

    def delete_by_id(self, node_id: str) -> int:
        self.deleted.append(node_id)
        return 1


@contextlib.contextmanager
def _embedding(
    chunks: list[pd.DataFrame], vdb: _FakeVdb, records: Any = ("r",)
) -> Iterator[Any]:
    with (
        patch("auto_ontology.conversations.ingest.get_embed_params"),
        patch(
            "auto_ontology.conversations.ingest.batch_embed_chunks",
            return_value=iter(chunks),
        ),
        patch(
            "auto_ontology.conversations.ingest.to_vdb_records",
            return_value=list(records),
        ),
        patch(
            "auto_ontology.conversations.ingest.get_conversation_vdb", return_value=vdb
        ) as get_vdb,
    ):
        yield get_vdb
