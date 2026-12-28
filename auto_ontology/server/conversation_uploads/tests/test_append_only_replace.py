# SPDX-FileCopyrightText: Copyright (c) 2026 deepinsight coder
# SPDX-License-Identifier: Apache-2.0

"""What replacing a transcript keeps, on Postgres, from the upload to the build.

A transcript that only grew keeps the graph and notes it had until the build
replaces them, and that build asks the model only for the notes whose turns
are new. Any other change drops both before the turns are written, and every
note is written again.

The store and the queue are real. The model, the embedder and the vector store
are not: the graph's stages are replaced by one node per build, and a note says
which call wrote it.

Needs a migrated database and skips without one.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import groupby
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import delete, select, update  # noqa: E402

from auto_ontology.conversations import Conversation, Turn, ingest  # noqa: E402
from auto_ontology.conversations.ingest import ingest_conversation  # noqa: E402
from auto_ontology.conversations.semantic import digest, pipeline  # noqa: E402
from auto_ontology.conversations.semantic.extract import (  # noqa: E402
    GraphDraft,
    NodeDraft,
)
from auto_ontology.conversations.sources.app import (  # noqa: E402
    turns_from_app_messages,
)
from auto_ontology.dal import conversation_uploads as dal  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store, write_transaction  # noqa: E402
from auto_ontology.infra import feature_flags  # noqa: E402
from auto_ontology.ingestion_service.conversation_graph_scheduler import (  # noqa: E402
    GraphNotIndexedError,
    build_graph,
)
from auto_ontology.server.conversation_uploads import service  # noqa: E402

logger = logging.getLogger(__name__)


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM conversation_upload LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        logger.exception("The conversation_upload schema probe failed")
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture
def scope() -> Iterator[str]:
    value = f"ap_{uuid.uuid4().hex[:8]}"
    yield value
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name == value)
    )


@pytest.fixture
def cleared(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The transcripts whose graph vectors a replace cleared; nothing is embedded."""
    names: list[str] = []

    def store_turns(conversation: Conversation, *, database_name: str) -> int:
        return len(ingest_conversation(conversation, database_name=database_name))

    monkeypatch.setattr(service, "run_conversation_ingest", store_turns)
    monkeypatch.setattr(
        service, "_forget_vectors", lambda _db, name, **_kw: names.append(name)
    )
    monkeypatch.setattr(
        service.ingestion, "trigger_conversation_graph_build", lambda: None
    )
    return names


@pytest.fixture
def noted(monkeypatch: pytest.MonkeyPatch, cleared: list[str]) -> list[tuple[int, int]]:
    """The turns of each note the model was asked for, first and last."""
    calls: list[tuple[int, int]] = []
    builds: list[int] = []

    def write(span: digest.Span) -> digest.Digest:
        calls.append((span.first_turn, span.last_turn))
        return digest.Digest(
            conversation_id=span.conversation_id,
            session_index=span.session_index,
            first_turn=span.first_turn,
            last_turn=span.last_turn,
            time_anchor=span.time_anchor,
            note=f"call {len(calls)}: {' '.join(t['answer'] for t in span.turns)}",
            until_anchor=span.until_anchor,
        )

    def extract(_windows: Any) -> GraphDraft:
        builds.append(1)
        name = f"build {len(builds)}"
        return GraphDraft(
            nodes=[
                NodeDraft(name=name, type="Thing", kinds=["object"], turn_indexes={0})
            ]
        )

    monkeypatch.setattr(digest, "_write_note", write)
    monkeypatch.setattr(pipeline, "extract_graph", extract)
    monkeypatch.setattr(pipeline, "_settle_names", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "_choose_subjects", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "_reconcile_draft_keys", lambda _graph: 0)
    monkeypatch.setattr(pipeline, "_clear_vectors", lambda *_a, **_k: 0)
    monkeypatch.setattr(pipeline, "_embed", lambda **_k: 1)
    monkeypatch.setattr(pipeline, "_embed_paths", lambda **_k: 0)
    monkeypatch.setattr(feature_flags, "is_flag_enabled", lambda _key: False)
    monkeypatch.setattr(feature_flags, "is_conversation_briefing_enabled", lambda: True)
    return calls


def _turns(count: int, per_session: int | None = 2) -> list[Turn]:
    return [
        Turn(
            question=f"q{i}",
            answer=f"a{i}",
            index=i,
            session_index=None if per_session is None else i // per_session,
            time_anchor=f"2026-12-{1 + i // (per_session or 100):02d}",
        )
        for i in range(count)
    ]


def _remember(scope: str, turns: list[Turn], transcript: str = "c1") -> dict[str, Any]:
    return service.remember_conversation(
        turns,
        scope=scope,
        transcript=transcript,
        label="App chat 1",
        origin="app",
        owner="user-1",
    )


def _build(scope: str) -> dict[str, Any]:
    """Claim and build the scope's upload as the scheduler does."""
    claimed = dal.claim_next_build()
    assert claimed is not None and claimed["database_name"] == scope
    build_graph(claimed)
    built = dal.finish_build(claimed)
    assert built is not None
    return built


def _nodes(scope: str) -> list[str]:
    n = s.conversation_node
    return [
        row["name"]
        for row in store().query_read(
            select(n.c.name)
            .select_from(
                n.join(s.catalog_database, s.catalog_database.c.id == n.c.database_id)
            )
            .where(s.catalog_database.c.name == scope)
            .order_by(n.c.name)
        )
    ]


def _notes(scope: str) -> dict[tuple[int, int], str]:
    return {
        (d.first_turn, d.last_turn): d.note
        for d in digest.fetch_digests(scope, owner="user-1")
    }


def test_turns_only_added_keep_the_graph_and_notes_until_the_build(
    scope: str, noted: list[tuple[int, int]], cleared: list[str]
) -> None:
    _remember(scope, _turns(4))
    _build(scope)
    before = _notes(scope)

    waiting = _remember(scope, _turns(6))

    assert waiting["status"] == "ingested"
    assert _nodes(scope) == ["build 1"]
    assert _notes(scope) == before and len(before) == 2
    assert cleared == []

    _build(scope)

    assert _nodes(scope) == ["build 2"]
    assert list(_notes(scope)) == [(0, 1), (2, 3), (4, 5)]


def test_a_build_after_an_append_asks_only_for_notes_on_new_turns(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    _remember(scope, _turns(4))
    _build(scope)
    before = _notes(scope)
    noted.clear()

    _remember(scope, _turns(5))
    _build(scope)

    assert noted == [(4, 4)]
    after = _notes(scope)
    assert {span: after[span] for span in before} == before

    # The last span grew, so its note is on turns it did not have.
    noted.clear()
    _remember(scope, _turns(7))
    _build(scope)

    assert sorted(noted) == [(4, 5), (6, 6)]


def test_a_growing_flat_transcript_rewrites_only_its_last_span(
    scope: str, noted: list[tuple[int, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no sessions, spans are cut by size from the start, so all but the
    last stay as they were."""
    monkeypatch.setattr(digest.spans_of, "__defaults__", (8,))
    _remember(scope, _turns(5, per_session=None))
    _build(scope)
    assert sorted(noted) == [(0, 1), (2, 3), (4, 4)]
    noted.clear()

    _remember(scope, _turns(6, per_session=None))
    _build(scope)

    assert noted == [(4, 5)]


def test_a_growing_app_chat_keeps_its_graph_and_rewrites_its_one_note(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    """An app chat has no sessions, so one under the size of a span is one note."""

    def chat(count: int) -> list[Turn]:
        day = datetime(2026, 12, 1, tzinfo=UTC)
        return turns_from_app_messages(
            [
                {
                    "role": role,
                    "content": f"{role} {i}",
                    "created_at": day + timedelta(days=i),
                    "target_db": "sales" if role == "assistant" else None,
                }
                for i in range(count)
                for role in ("user", "assistant")
            ],
            database_name="sales",
        )

    _remember(scope, chat(5))
    _build(scope)
    noted.clear()

    _remember(scope, chat(6))
    assert _nodes(scope) == ["build 1"] and list(_notes(scope)) == [(0, 4)]
    _build(scope)

    assert noted == [(0, 5)]


def test_the_same_transcript_again_keeps_everything_and_asks_for_no_note(
    scope: str, noted: list[tuple[int, int]], cleared: list[str]
) -> None:
    _remember(scope, _turns(4))
    _build(scope)
    before = _notes(scope)
    noted.clear()

    _remember(scope, _turns(4))
    assert _nodes(scope) == ["build 1"]
    _build(scope)

    assert noted == [] and cleared == []
    assert _notes(scope) == before


def _edited(turns: list[Turn]) -> list[Turn]:
    return [replace(turns[0], answer="redacted"), *turns[1:]]


def _swapped(turns: list[Turn]) -> list[Turn]:
    first, second, *rest = turns
    return [replace(second, index=0), replace(first, index=1), *rest]


CHANGES: dict[str, Callable[[list[Turn]], list[Turn]]] = {
    "edited": _edited,
    "edited and longer": lambda _t: _edited(_turns(6)),
    "last answer extended": lambda t: [*t[:-1], replace(t[-1], answer="a3\n\nmore")],
    "whitespace": lambda t: [replace(t[0], question="q0  "), *t[1:]],
    "sides swapped": lambda t: [replace(t[0], question="a0", answer="q0"), *t[1:]],
    "redated": lambda t: [replace(t[0], time_anchor="2026-11-30"), *t[1:]],
    "shorter": lambda t: t[:-1],
    "first turn dropped": lambda t: [
        replace(turn, index=i) for i, turn in enumerate(t[1:])
    ],
    "reordered": _swapped,
    "split into other sessions": lambda t: [
        replace(turn, session_index=i // 3) for i, turn in enumerate(t)
    ],
}


@pytest.mark.parametrize("change", CHANGES)
def test_any_other_change_drops_the_graph_and_writes_every_note_again(
    scope: str, noted: list[tuple[int, int]], cleared: list[str], change: str
) -> None:
    _remember(scope, _turns(4))
    _build(scope)
    noted.clear()

    changed = CHANGES[change](_turns(4))
    _remember(scope, changed)

    assert _nodes(scope) == [] and _notes(scope) == {}
    assert cleared == ["c1"]

    _build(scope)

    assert len(noted) == len(_notes(scope)) == len({t.session_index for t in changed})


def test_a_rebuild_asked_for_writes_every_note_again(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    """It is how notes from an older model or prompt are replaced."""
    _remember(scope, _turns(4))
    ready = _build(scope)
    noted.clear()

    service.rebuild_conversation_graph(ready["id"])
    assert _nodes(scope) == ["build 1"]
    _build(scope)

    assert sorted(noted) == [(0, 1), (2, 3)]


def test_a_rebuild_asked_for_after_a_failed_build_keeps_the_notes_that_hold(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    """It retries the append's build: the row has no finished build to redo."""
    _remember(scope, _turns(4))
    _build(scope)
    _remember(scope, _turns(5))
    claimed = dal.claim_next_build()
    assert claimed is not None
    dal.fail_build(claimed, error="model down")
    assert _nodes(scope) == ["build 1"]
    noted.clear()

    service.rebuild_conversation_graph(claimed["id"])
    _build(scope)

    assert noted == [(4, 4)]


def test_a_rebuild_asked_for_again_after_it_failed_writes_every_note_again(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    _remember(scope, _turns(4))
    ready = _build(scope)
    service.rebuild_conversation_graph(ready["id"])
    claimed = dal.claim_next_build()
    assert claimed is not None
    dal.fail_build(claimed, error="model down")
    noted.clear()

    service.rebuild_conversation_graph(ready["id"])
    _build(scope)

    assert sorted(noted) == [(0, 1), (2, 3)]


def test_a_rebuild_asked_for_while_an_append_waits_is_the_appends_build(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    _remember(scope, _turns(4))
    _build(scope)
    waiting = _remember(scope, _turns(5))
    noted.clear()

    asked = service.rebuild_conversation_graph(waiting["id"])
    _build(scope)

    assert asked is not None and asked["status"] == "ingested"
    assert noted == [(4, 4)]


def test_the_old_vectors_go_with_the_old_graph_and_not_at_the_embed(
    scope: str, noted: list[tuple[int, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The embed can fail, and a vector whose row is gone takes the place of
    another transcript's in every search until one succeeds."""
    _remember(scope, _turns(4))
    _build(scope)
    _remember(scope, _turns(6))
    steps: list[tuple[str, list[str]]] = []

    def clear(_get_vdb: Any, what: str, **_kw: Any) -> None:
        steps.append((f"clear {what}", _nodes(scope)))

    monkeypatch.setattr(pipeline, "_clear_vectors", clear)
    monkeypatch.setattr(
        pipeline, "_embed", lambda **_k: steps.append(("embed", _nodes(scope)))
    )
    claimed = dal.claim_next_build()
    assert claimed is not None

    with pytest.raises(GraphNotIndexedError):
        build_graph(claimed)

    # Once the new graph is in place: a write that fails keeps the old one.
    assert steps == [
        (step, ["build 2"]) for step in ("clear node", "clear path", "embed")
    ]


def test_two_appends_before_a_build_are_built_once(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    _remember(scope, _turns(4))
    _build(scope)
    noted.clear()

    _remember(scope, _turns(5))
    _remember(scope, _turns(8))
    assert _nodes(scope) == ["build 1"]
    _build(scope)

    assert sorted(noted) == [(4, 5), (6, 7)]


def test_an_append_then_an_edit_before_the_build_drops_the_graph(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    _remember(scope, _turns(4))
    _build(scope)

    _remember(scope, _turns(6))
    _remember(scope, _edited(_turns(6)))

    assert _nodes(scope) == [] and _notes(scope) == {}


def test_an_append_waits_for_the_build_that_is_running(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    _remember(scope, _turns(4))
    claimed = dal.claim_next_build()
    assert claimed is not None

    with pytest.raises(service.UploadInProgressError):
        _remember(scope, _turns(6))

    build_graph(claimed)
    assert dal.finish_build(claimed) is not None


def test_an_append_over_a_dead_build_stops_it_and_keeps_the_graph(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    _remember(scope, _turns(4))
    _build(scope)
    _remember(scope, _turns(5))
    dead = dal.claim_next_build()
    assert dead is not None
    store().query_write(
        update(s.conversation_upload)
        .where(s.conversation_upload.c.id == dead["id"])
        .values(
            build_heartbeat_at=dead["build_heartbeat_at"]
            - dal.BUILD_LEASE
            - timedelta(minutes=1)
        )
    )

    _remember(scope, _turns(6))

    with write_transaction():
        assert not dal.holds_build(dead)
    with pytest.raises(dal.BuildSupersededError):
        build_graph(dead)
    assert _nodes(scope) == ["build 1"]


def test_an_owner_is_the_only_one_who_reads_what_an_append_keeps(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    _remember(scope, _turns(4))
    _build(scope)
    _remember(scope, _turns(6))

    assert digest.fetch_digests(scope, owner="user-2") == []
    assert len(digest.fetch_digests(scope, owner="user-1")) == 2


def test_the_listing_names_no_transcript_of_another_user(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    _remember(scope, _turns(4))
    _build(scope)
    service.remember_conversation(
        _turns(4),
        scope=scope,
        transcript="theirs",
        label="App chat 2",
        origin="app",
        owner="user-2",
    )

    for database in (scope, None):
        assert "theirs" not in digest.digest_listing(database, 10_000, owner="user-1")


@pytest.mark.parametrize(
    ("meanwhile", "stored"), [(_edited(_turns(4)), 0), (_turns(6), 2)]
)
def test_notes_on_turns_changed_while_they_were_written_are_not_stored(
    scope: str,
    noted: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
    meanwhile: list[Turn],
    stored: int,
) -> None:
    """The digest command line holds no claim on the upload, so a replace can
    land while it runs. Stored, notes on the old text would be reused by every
    later append; turns only added leave them true."""
    _remember(scope, _turns(4))
    _build(scope)
    write = digest._write_note

    def replaced_meanwhile(span: digest.Span) -> digest.Digest:
        if span.first_turn == 0:
            _remember(scope, meanwhile)
        return write(span)

    monkeypatch.setattr(digest, "_write_note", replaced_meanwhile)

    assert digest.build_digests(scope) == stored == len(_notes(scope))


def test_only_the_transcripts_changed_meanwhile_are_left_out(
    scope: str, noted: list[tuple[int, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command line covers a whole database, and most of it did not change."""
    for transcript in ("c1", "c2"):
        _remember(scope, _turns(4), transcript)
        _build(scope)
    noted.clear()
    write = digest._write_note
    started: list[bool] = []

    def others_meanwhile(span: digest.Span) -> digest.Digest:
        if not started:
            started.append(True)
            _remember(scope, _turns(2), "c3")
            _build(scope)
            _remember(scope, _edited(_turns(4)), "c1")
        return write(span)

    monkeypatch.setattr(digest, "_write_note", others_meanwhile)

    assert digest.build_digests(scope, workers=1) == 2

    notes = [
        (d.conversation_id, d.first_turn, d.note)
        for d in digest.fetch_digests(scope, owner="user-1")
    ]
    assert notes == [
        ("c2", 0, "call 4: a0 a1"),
        ("c2", 2, "call 5: a2 a3"),
        ("c3", 0, "call 1: a0 a1"),
    ]


@pytest.mark.parametrize("built", [False, True])
def test_a_level_above_notes_that_went_meanwhile_is_not_stored(
    scope: str,
    noted: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
    built: bool,
) -> None:
    """``--levels-only`` holds no claim either. Condensed from the old notes, a
    level would repeat the text an edit removed, and the next append keep it."""
    for transcript in ("c1", "c2"):
        _remember(scope, _turns(4), transcript)
        _build(scope)
    edited: list[bool] = []

    def condense(notes: list[digest.Digest], **_kw: Any) -> list[digest.Digest]:
        if not edited:
            edited.append(True)
            _remember(scope, _edited(_turns(4)), "c1")
            if built:
                _build(scope)
        return [
            digest.Digest(c, None, 0, 3, None, " ".join(d.note for d in on), level=1)
            for c, on in groupby(notes, lambda d: d.conversation_id)
        ]

    monkeypatch.setattr(digest, "levels_above", condense)

    assert digest.build_levels(scope) == 1

    notes = digest.fetch_digests(scope, owner="user-1")
    above = [d.conversation_id for d in notes if d.level == 1]
    assert above == (["c1", "c2"] if built else ["c2"])
    assert not any("a0" in d.note for d in notes if d.conversation_id == "c1")


@pytest.mark.parametrize("paused", ["before its notes go", "after its notes went"])
def test_an_edit_not_yet_committed_leaves_no_note_on_the_old_text(
    scope: str,
    noted: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
    paused: str,
) -> None:
    """The check on the turns cannot see it, so the two wait for each other.

    Stored, a note on the old text would be kept by the edit's own build and
    by every append after it.
    """
    _remember(scope, _turns(4))
    _build(scope)
    editing, stored = threading.Event(), threading.Event()
    delete_notes, write, put = ingest._delete_notes, digest._write_note, digest._store
    edits: list[Future[dict[str, Any]]] = []

    def pausing(*args: str) -> None:
        if paused == "after its notes went":
            delete_notes(*args)
        editing.set()
        # Set once the notes are stored, or not at all while that waits on this.
        stored.wait(1)
        if paused == "before its notes go":
            delete_notes(*args)

    def put_then_tell(*args: Any, **kwargs: Any) -> bool:
        try:
            return put(*args, **kwargs)
        finally:
            stored.set()

    with ThreadPoolExecutor(max_workers=1) as pool:

        def edited_meanwhile(span: digest.Span) -> digest.Digest:
            if not edits:
                edits.append(pool.submit(_remember, scope, _edited(_turns(4))))
                assert editing.wait(20)
            return write(span)

        monkeypatch.setattr(ingest, "_delete_notes", pausing)
        monkeypatch.setattr(digest, "_store", put_then_tell)
        monkeypatch.setattr(digest, "_write_note", edited_meanwhile)
        digest.build_digests(scope, workers=1)
        edits[0].result(timeout=20)

    assert _notes(scope) == {}
    _build(scope)
    assert _notes(scope)[(0, 1)].endswith(": redacted a1")


def test_notes_a_deleted_transcript_left_are_not_reused(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    """A delete can land while notes on the same turns are being stored."""
    _remember(scope, _turns(4))
    _build(scope)
    noted.clear()
    database = select(s.catalog_database.c.id).where(s.catalog_database.c.name == scope)
    for table in (s.conversation, s.conversation_upload):
        store().query_write(delete(table).where(table.c.database_id.in_(database)))

    _remember(scope, _turns(4))
    assert _notes(scope) == {}
    _build(scope)

    assert sorted(noted) == [(0, 1), (2, 3)]


def test_the_command_line_writes_every_note_again(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    _remember(scope, _turns(4))
    _build(scope)
    noted.clear()

    digest.main([scope])

    assert sorted(noted) == [(0, 1), (2, 3)]


def test_an_append_that_died_before_it_was_recorded_is_finished_by_the_next(
    scope: str, noted: list[tuple[int, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its turns are stored, so the next upload is compared with those."""
    _remember(scope, _turns(4))
    _build(scope)
    noted.clear()

    def die(*_a: Any, **_k: Any) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as dying:
        dying.setattr(dal, "finish_ingest", die)
        with pytest.raises(KeyboardInterrupt):
            _remember(scope, _turns(5))
    assert _nodes(scope) == ["build 1"]
    row = next(u for u in dal.list_uploads() if u["database_name"] == scope)
    assert row["status"] == "ingesting"
    store().query_write(
        update(s.conversation_upload)
        .where(s.conversation_upload.c.id == row["id"])
        .values(uploaded_at=row["uploaded_at"] - dal.INGEST_LEASE - timedelta(hours=1))
    )

    _remember(scope, _turns(6))
    assert _nodes(scope) == ["build 1"]
    _build(scope)

    assert noted == [(4, 5)]


def test_a_failed_append_leaves_nothing_of_what_it_kept(
    scope: str, noted: list[tuple[int, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed ingest is undone whole, the graph kept for it included."""
    monkeypatch.setattr(dal, "has_secret", lambda _name: False)
    _remember(scope, _turns(4))
    _build(scope)
    monkeypatch.setattr(service, "run_conversation_ingest", lambda *_a, **_k: 0)

    with pytest.raises(service.IngestFailedError):
        _remember(scope, _turns(6))

    assert _nodes(scope) == [] and _notes(scope) == {}
    assert dal.find_database_name(scope) is None


def test_the_notes_an_append_keeps_say_where_they_stop(
    scope: str, noted: list[tuple[int, int]]
) -> None:
    """The agent is told the notes cover everything, and for now they do not."""
    _remember(scope, _turns(4))
    _build(scope)
    _remember(scope, _turns(6))

    here = digest.digest_listing(scope, 10_000, owner="user-1")
    everywhere = digest.digest_listing(None, 10_000, owner="user-1")

    assert "No notes are written yet on the turns after turn 3." in here
    assert "after turn 3" in everywhere

    _build(scope)

    assert "No notes are written yet" not in digest.digest_listing(
        scope, 10_000, owner="user-1"
    )
