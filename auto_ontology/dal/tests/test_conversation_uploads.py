# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uploaded transcripts on Postgres: the row, its scope, and what a delete takes.

Concentrated on the two places this module decides something a plain row
does not.

The first is a second upload of the same transcript. It takes over the row
rather than failing on the unique constraint, and the row it leaves describes
the new file -- a status, error and turn count carried over from the previous
attempt would report that attempt's outcome as this one's.

The second is the scope. Removing an upload removes its turns and graph, and
the scope's database with them when nothing else needs it. "Nothing else" is
pinned case by case, because each is a way to lose something that was not
uploaded: another transcript in the scope, an ingested schema, a connection
stored on the row, and a connection held in Vault, which leaves the row's
``connection`` null and so looks exactly like a scope made for an upload.

Needs a migrated database and skips without one.
"""

from __future__ import annotations

import os
import uuid

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import func, select  # noqa: E402

from auto_ontology.dal import conversation_uploads as dal  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM conversation_upload LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture(autouse=True)
def no_vault(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dal, "read_secret", lambda _name: "")


@pytest.fixture
def scope():
    """A scope name unique to this test; every database it names is removed after."""
    value = f"cu_{uuid.uuid4().hex[:8]}"
    yield value
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name.like(f"{value}%"))
    )


def _start(scope: str, conversation_id: str = "c1", **values) -> dict:
    return dal.start_upload(
        database_name=scope,
        conversation_id=conversation_id,
        file_name=values.get("file_name", f"{conversation_id}.json"),
        size_bytes=values.get("size_bytes", 10),
        uploaded_by=values.get("uploaded_by", "admin-1"),
    )


def _database_id(name: str) -> str | None:
    rows = store().query_read(
        select(s.catalog_database.c.id).where(s.catalog_database.c.name == name)
    )
    return str(rows[0]["id"]) if rows else None


def _add_turn(scope: str, conversation_id: str, index: int = 0) -> None:
    store().query_write(
        s.conversation.insert().values(
            database_id=_database_id(scope),
            conversation_id=conversation_id,
            turn_index=index,
            question="q",
            answer="a",
        )
    )


def _add_graph(scope: str, conversation_id: str) -> None:
    """Two nodes and an edge between them."""
    database_id = _database_id(scope)
    ids = [
        store().query_write(
            s.conversation_node.insert()
            .values(
                database_id=database_id,
                conversation_id=conversation_id,
                name=name,
                normalized_name=name,
                type="Thing",
                kinds=["object"],
            )
            .returning(s.conversation_node.c.id)
        )[0]["id"]
        for name in ("alpha", "beta")
    ]
    store().query_write(
        s.conversation_edge.insert().values(
            source_id=ids[0], target_id=ids[1], type="knowledge", role="uses"
        )
    )


def _count(table, scope: str, conversation_id: str | None = None) -> int:
    query = (
        select(func.count().label("n"))
        .select_from(table)
        .where(table.c.database_id == _database_id(scope))
    )
    if conversation_id is not None:
        query = query.where(table.c.conversation_id == conversation_id)
    return int(store().query_read(query)[0]["n"])


def _edges(scope: str) -> int:
    nodes = select(s.conversation_node.c.id).where(
        s.conversation_node.c.database_id == _database_id(scope)
    )
    return int(
        store().query_read(
            select(func.count().label("n"))
            .select_from(s.conversation_edge)
            .where(s.conversation_edge.c.source_id.in_(nodes))
        )[0]["n"]
    )


# -- the row ------------------------------------------------------------------


def test_an_upload_creates_its_scope_and_starts_ingesting(scope: str) -> None:
    upload = _start(scope)

    assert _database_id(scope) is not None
    assert upload["database_name"] == scope
    assert upload["status"] == "ingesting"
    assert upload["turns"] == 0
    assert upload["uploaded_by"] == "admin-1"
    assert dal.get_upload(upload["id"]) == upload


def test_an_upload_into_an_existing_database_reuses_it(scope: str) -> None:
    store().query_write(s.catalog_database.insert().values(name=scope))
    before = _database_id(scope)

    _start(scope)

    assert _database_id(scope) == before


def test_a_second_upload_takes_over_the_row_and_describes_the_new_file(
    scope: str,
) -> None:
    first = _start(scope, file_name="old.json", size_bytes=10)
    dal.fail_upload(first["id"], error="embedding failed")

    second = _start(scope, file_name="new.json", size_bytes=99, uploaded_by="admin-2")

    assert second["id"] == first["id"]
    assert second["file_name"] == "new.json"
    assert second["size_bytes"] == 99
    assert second["uploaded_by"] == "admin-2"
    assert second["status"] == "ingesting"
    assert second["error"] is None
    assert second["uploaded_at"] >= first["uploaded_at"]


def test_status_moves_to_ingested_or_failed(scope: str) -> None:
    upload = _start(scope)

    failed = dal.fail_upload(upload["id"], error="boom")
    assert (failed["status"], failed["error"]) == ("failed", "boom")

    done = dal.finish_ingest(upload["id"], turns=7)
    assert (done["status"], done["turns"], done["error"]) == ("ingested", 7, None)


def test_uploads_are_listed_newest_first(scope: str) -> None:
    first = _start(scope, "c1")
    second = _start(scope, "c2")

    listed = [u["id"] for u in dal.list_uploads() if u["database_name"] == scope]

    assert listed == [second["id"], first["id"]]


def test_a_database_name_is_found_ignoring_case(scope: str) -> None:
    store().query_write(s.catalog_database.insert().values(name=f"{scope}_Sales"))

    assert dal.find_database_name(f"  {scope.upper()}_SALES ") == f"{scope}_Sales"
    assert dal.find_database_name(f"{scope}_missing") is None


def test_a_conversation_exists_by_its_upload_or_by_turns_alone(scope: str) -> None:
    assert not dal.conversation_exists(scope, "c1")

    _start(scope, "c1")
    assert dal.conversation_exists(scope, "c1")

    # Ingested outside the app: turns, and no upload row.
    _add_turn(scope, "from_cli")
    assert dal.conversation_exists(scope, "from_cli")
    assert not dal.conversation_exists(scope, "c2")


def test_dropping_a_graph_leaves_other_transcripts_and_the_turns(scope: str) -> None:
    _start(scope, "c1")
    _add_turn(scope, "c1")
    _add_graph(scope, "c1")
    _add_graph(scope, "c2")

    assert dal.delete_conversation_graph(scope, "c1") == 2

    assert _count(s.conversation_node, scope, "c1") == 0
    assert _count(s.conversation_node, scope, "c2") == 2
    assert _edges(scope) == 1
    assert _count(s.conversation, scope, "c1") == 1


# -- delete -------------------------------------------------------------------


def test_deleting_the_last_upload_removes_its_turns_graph_and_scope(
    scope: str,
) -> None:
    upload = _start(scope)
    _add_turn(scope, "c1")
    _add_graph(scope, "c1")

    deleted = dal.delete_upload(upload["id"])

    assert deleted == dal.DeletedUpload(
        database_name=scope, conversation_id="c1", scope_removed=True
    )
    assert _database_id(scope) is None
    assert dal.get_upload(upload["id"]) is None


def test_a_scope_with_another_transcript_is_kept(scope: str) -> None:
    upload = _start(scope, "c1")
    _add_turn(scope, "c1")
    _add_graph(scope, "c1")
    _add_turn(scope, "c2")

    deleted = dal.delete_upload(upload["id"])

    assert deleted is not None and not deleted.scope_removed
    assert _count(s.conversation, scope, "c1") == 0
    assert _count(s.conversation_node, scope, "c1") == 0
    assert _edges(scope) == 0
    assert _count(s.conversation, scope, "c2") == 1


def test_a_database_with_a_schema_is_kept(scope: str) -> None:
    upload = _start(scope)
    store().query_write(
        s.catalog_schema.insert().values(database_id=_database_id(scope), name="public")
    )

    assert not dal.delete_upload(upload["id"]).scope_removed
    assert _database_id(scope) is not None


def test_a_database_with_a_stored_connection_is_kept(scope: str) -> None:
    upload = _start(scope)
    store().query_write(
        s.catalog_database.update()
        .where(s.catalog_database.c.name == scope)
        .values(connection={"type": "postgres"})
    )

    assert not dal.delete_upload(upload["id"]).scope_removed
    assert _database_id(scope) is not None


def test_a_database_whose_connection_is_in_vault_is_kept(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = _start(scope)
    monkeypatch.setattr(
        dal, "read_secret", lambda name: {"type": "postgres"} if name == scope else ""
    )

    assert not dal.delete_upload(upload["id"]).scope_removed
    assert _database_id(scope) is not None


def test_deleting_a_missing_upload_returns_none() -> None:
    assert dal.delete_upload(str(uuid.uuid4())) is None
