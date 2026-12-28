# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Slack connections, chosen channels and the thread cache on Postgres.

Concentrated on what a plain row would not do: a repeated connection is
refused, choosing a channel again keeps its watermark and threads, and a
channel's threads and watermark move together or not at all.

Needs a migrated database and skips without one.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import select  # noqa: E402

from auto_ontology.dal import connections as connections_dal  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal import slack as dal  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402

logger = logging.getLogger(__name__)

_NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM slack_thread LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        logger.exception("The slack schema probe failed")
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture
def tag() -> Iterator[str]:
    """A name unique to this test; everything it names is removed after."""
    value = f"sl_{uuid.uuid4().hex[:8]}"
    yield value
    store().query_write(
        s.slack_connection.delete().where(s.slack_connection.c.name.like(f"{value}%"))
    )
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name.like(f"{value}%"))
    )


def _database(name: str) -> str:
    rows = store().query_write(
        s.catalog_database.insert().values(name=name).returning(s.catalog_database.c.id)
    )
    return str(rows[0]["id"])


def _connection(tag: str, *, team_id: str | None = None) -> dict[str, Any]:
    return dal.add_connection(
        name=tag,
        team_id=team_id or f"T{uuid.uuid4().hex[:8]}",
        team_name="NVIDIA",
        bot_user_id="UBOT",
        workspace_url="https://nvidia.slack.com/",
        created_by="admin-1",
    )


def _channel(
    tag: str, connection: dict[str, Any], channel_id: str = "C1"
) -> dict[str, Any]:
    return dal.add_channel(
        connection_id=connection["id"],
        channel_id=channel_id,
        channel_name="general",
        is_private=False,
        database_id=_database(f"{tag}_db_{channel_id}"),
        created_by="user-1",
    )


def _thread(ts: str, latest: str | None = None, text: str = "hi") -> dict[str, Any]:
    return {
        "thread_ts": ts,
        "latest_reply_ts": latest or ts,
        "messages": [{"ts": ts, "author": "Ada", "text": text, "is_reply": False}],
    }


def test_a_connection_is_listed_and_found_by_name(tag: str) -> None:
    connection = _connection(tag)
    assert dal.get_connection(connection["id"])["team_name"] == "NVIDIA"
    assert dal.get_connection_by_name(tag)["id"] == connection["id"]
    assert connection["id"] in [row["id"] for row in dal.list_connections()]


def test_a_token_on_the_row_is_read_back_only_by_read_token(tag: str) -> None:
    connection = _connection(tag)
    assert connection["token_in_database"] is False
    dal.set_token(tag, "xoxb-secret")
    listed = next(r for r in dal.list_connections() if r["id"] == connection["id"])
    for row in (
        listed,
        dal.get_connection(connection["id"]),
        dal.get_connection_by_name(tag),
    ):
        assert row is not None
        assert "token" not in row
        assert row["token_in_database"] is True
    assert dal.read_token(tag) == "xoxb-secret"
    dal.set_token(tag, None)
    assert dal.read_token(tag) is None
    assert dal.get_connection(connection["id"])["token_in_database"] is False


def test_a_repeated_name_or_workspace_is_refused(tag: str) -> None:
    first = _connection(tag, team_id="T-DUP-" + tag)
    with pytest.raises(dal.SlackConnectionExistsError):
        dal.add_connection(
            name=tag,
            team_id="T-OTHER-" + tag,
            team_name="",
            bot_user_id="",
            workspace_url="",
            created_by=None,
        )
    with pytest.raises(dal.SlackConnectionExistsError):
        dal.add_connection(
            name=tag + "_b",
            team_id=first["team_id"],
            team_name="",
            bot_user_id="",
            workspace_url="",
            created_by=None,
        )


def test_a_channel_carries_the_name_of_its_scope(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    found = dal.get_channel(channel["id"])
    assert found["database_name"] == f"{tag}_db_C1"
    assert found["connection_name"] == tag
    assert found["status"] == "idle" and found["enabled"] is True


def test_choosing_a_channel_again_keeps_its_watermark_and_threads(tag: str) -> None:
    connection = _connection(tag)
    channel = _channel(tag, connection)
    dal.store_threads(channel["id"], [_thread("1.1")], oldest_ts="1.1", now=_NOW)
    again = dal.add_channel(
        connection_id=connection["id"],
        channel_id="C1",
        channel_name="renamed",
        is_private=True,
        database_id=channel["database_id"],
        created_by="user-2",
    )
    assert again["id"] == channel["id"]
    assert (again["channel_name"], again["is_private"]) == ("renamed", True)
    assert again["oldest_ts"] == "1.1"
    assert len(dal.channel_threads(channel["id"])) == 1


def test_choosing_a_channel_again_starts_its_unreadable_grace_over(tag: str) -> None:
    connection = _connection(tag)
    channel = _channel(tag, connection)
    dal.record_sync(
        channel["id"], status="needs_invite", now=_NOW, unreadable_since=_NOW
    )
    dal.set_channel_enabled(channel["id"], False)
    again = dal.add_channel(
        connection_id=connection["id"],
        channel_id="C1",
        channel_name="general",
        is_private=False,
        database_id=channel["database_id"],
        created_by="user-1",
    )
    assert again["enabled"] is True and again["unreadable_since"] is None


def test_threads_and_the_watermark_move_together(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    total = dal.store_threads(
        channel["id"], [_thread("1.1"), _thread("2.1")], oldest_ts="2.1", now=_NOW
    )
    assert total == 2
    found = dal.get_channel(channel["id"])
    assert (found["oldest_ts"], found["threads"]) == ("2.1", 2)


def test_a_failed_store_leaves_the_watermark_where_it_was(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.store_threads(channel["id"], [_thread("1.1")], oldest_ts="1.1", now=_NOW)
    bad = {"thread_ts": "2.1", "latest_reply_ts": "2.1"}  # no messages
    with pytest.raises(KeyError):
        dal.store_threads(
            channel["id"], [_thread("3.1"), bad], oldest_ts="3.1", now=_NOW
        )
    found = dal.get_channel(channel["id"])
    assert found["oldest_ts"] == "1.1"
    assert [t["thread_ts"] for t in dal.channel_threads(channel["id"])] == ["1.1"]


def test_a_stored_thread_is_replaced_not_duplicated(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.store_threads(
        channel["id"], [_thread("1.1", text="old")], oldest_ts=None, now=_NOW
    )
    dal.store_threads(
        channel["id"], [_thread("1.1", "9.9", text="new")], oldest_ts=None, now=_NOW
    )
    [row] = dal.channel_threads(channel["id"])
    assert row["latest_reply_ts"] == "9.9"
    assert row["messages"][0]["text"] == "new"
    assert dal.known_latest_replies(channel["id"]) == {"1.1": "9.9"}


def test_threads_come_oldest_first(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.store_threads(
        channel["id"],
        [_thread("3.1"), _thread("1.1"), _thread("2.1")],
        oldest_ts=None,
        now=_NOW,
    )
    assert [t["thread_ts"] for t in dal.channel_threads(channel["id"])] == [
        "1.1",
        "2.1",
        "3.1",
    ]


def test_deleting_threads_reports_how_many_went(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.store_threads(
        channel["id"], [_thread("1.1"), _thread("2.1")], oldest_ts=None, now=_NOW
    )
    later = _NOW + timedelta(hours=1)
    assert dal.delete_threads(channel["id"], ["1.1", "9.9"], now=later) == 1
    assert dal.delete_threads(channel["id"], [], now=later) == 0


def test_deleting_a_thread_moves_the_cache_version(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.store_threads(
        channel["id"], [_thread("1.1"), _thread("2.1")], oldest_ts=None, now=_NOW
    )
    later = _NOW + timedelta(hours=1)
    dal.delete_threads(channel["id"], ["9.9"], now=later)
    assert dal.latest_fetch(channel["id"]) == _NOW
    dal.delete_threads(channel["id"], ["1.1"], now=later)
    assert dal.latest_fetch(channel["id"]) == later
    dal.delete_threads(channel["id"], ["2.1"], now=later)
    assert dal.latest_fetch(channel["id"]) is None


def test_a_channel_is_synced_by_one_pass_at_a_time(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    with dal.sync_lock(channel["id"]) as first:
        with dal.sync_lock(channel["id"]) as second:
            assert (first, second) == (True, False)
    with dal.sync_lock(channel["id"]) as again:
        assert again is True


def test_a_connection_lock_is_held_until_the_block_ends(tag: str) -> None:
    name = f"lock-{tag}"
    with dal.connection_lock(name):
        with dal._advisory(
            f"auto_ontology.slack_connection:{name}", wait=False
        ) as other:
            assert other is False
    with dal._advisory(f"auto_ontology.slack_connection:{name}", wait=False) as free:
        assert free is True


def test_a_sync_records_its_outcome_and_keeps_the_watermark_on_failure(
    tag: str,
) -> None:
    channel = _channel(tag, _connection(tag))
    dal.store_threads(channel["id"], [_thread("1.1")], oldest_ts="1.1", now=_NOW)
    dal.record_sync(channel["id"], status="failed", now=_NOW, error="boom")
    failed = dal.get_channel(channel["id"])
    assert (failed["status"], failed["error"], failed["oldest_ts"]) == (
        "failed",
        "boom",
        "1.1",
    )
    assert failed["last_success_at"] is None
    dal.record_sync(channel["id"], status="ok", now=_NOW, oldest_ts="5.5")
    ok = dal.get_channel(channel["id"])
    assert (ok["status"], ok["error"], ok["oldest_ts"]) == ("ok", None, "5.5")
    assert ok["last_success_at"] == _NOW


def test_unreadable_since_is_set_cleared_and_otherwise_left(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.record_sync(
        channel["id"], status="needs_invite", now=_NOW, unreadable_since=_NOW
    )
    assert dal.get_channel(channel["id"])["unreadable_since"] == _NOW
    dal.record_sync(channel["id"], status="needs_invite", now=_NOW)
    assert dal.get_channel(channel["id"])["unreadable_since"] == _NOW
    dal.record_sync(channel["id"], status="ok", now=_NOW, unreadable_since=None)
    assert dal.get_channel(channel["id"])["unreadable_since"] is None


def test_an_unknown_status_is_refused(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    with pytest.raises(Exception, match="status_value"):
        dal.record_sync(channel["id"], status="weird", now=_NOW)


def test_disabling_a_channel_keeps_its_threads(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.store_threads(channel["id"], [_thread("1.1")], oldest_ts=None, now=_NOW)
    assert dal.set_channel_enabled(channel["id"], False)["enabled"] is False
    assert len(dal.channel_threads(channel["id"])) == 1
    assert dal.set_channel_enabled("missing", True) is None


def test_enabling_a_channel_starts_its_unreadable_grace_again(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.record_sync(
        channel["id"], status="needs_invite", now=_NOW, unreadable_since=_NOW
    )
    assert dal.set_channel_enabled(channel["id"], False)["unreadable_since"] == _NOW
    assert dal.set_channel_enabled(channel["id"], True)["unreadable_since"] is None


def test_deleting_a_connection_takes_its_channels_and_threads(tag: str) -> None:
    connection = _connection(tag)
    channel = _channel(tag, connection)
    dal.store_threads(channel["id"], [_thread("1.1")], oldest_ts=None, now=_NOW)
    assert dal.delete_connection(connection["id"]) is True
    assert dal.get_channel(channel["id"]) is None
    rows = store().query_read(
        select(s.slack_thread.c.id).where(
            s.slack_thread.c.channel_sync_id == channel["id"]
        )
    )
    assert rows == []
    assert dal.delete_connection(connection["id"]) is False


def test_deleting_the_scope_database_takes_the_channel(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    store().query_write(
        s.catalog_database.delete().where(
            s.catalog_database.c.id == channel["database_id"]
        )
    )
    assert dal.get_channel(channel["id"]) is None


def test_a_channels_readers_are_replaced_whole(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.set_channel_readers(channel["id"], ["ada", "grace", "ada"])
    assert dal.channel_readers(channel["id"]) == {"ada", "grace"}
    dal.set_channel_readers(channel["id"], ["grace"])
    assert dal.channel_readers(channel["id"]) == {"grace"}
    dal.set_channel_readers(channel["id"], [])
    assert dal.channel_readers(channel["id"]) == set()


def test_turning_a_channel_off_clears_its_readers_and_on_keeps_them(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.set_channel_readers(channel["id"], ["ada"])
    dal.set_channel_enabled(channel["id"], True)
    assert dal.channel_readers(channel["id"]) == {"ada"}
    assert dal.set_channel_enabled(channel["id"], False)["enabled"] is False
    assert dal.channel_readers(channel["id"]) == set()


def test_only_a_channel_still_unreadable_is_turned_off(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    before = _NOW - timedelta(days=7)
    dal.set_channel_readers(channel["id"], ["ada"])
    dal.record_sync(
        channel["id"], status="needs_invite", now=_NOW, unreadable_since=_NOW
    )
    assert not dal.turn_off_unreadable(channel["id"], before=before)
    dal.record_sync(
        channel["id"],
        status="needs_invite",
        now=_NOW,
        unreadable_since=before - timedelta(days=1),
    )
    assert dal.turn_off_unreadable(channel["id"], before=before)
    assert dal.get_channel(channel["id"])["enabled"] is False
    assert dal.channel_readers(channel["id"]) == set()
    assert not dal.turn_off_unreadable(channel["id"], before=before)


def test_a_channel_that_is_off_gets_no_readers(tag: str) -> None:
    channel = _channel(tag, _connection(tag))
    dal.set_channel_enabled(channel["id"], False)
    dal.set_channel_readers(channel["id"], ["ada"])
    assert dal.channel_readers(channel["id"]) == set()
    dal.set_channel_readers(str(uuid.uuid4()), ["ada"])


def test_a_database_is_found_by_name_ignoring_case(tag: str) -> None:
    _database(f"{tag}_DB")
    assert dal.database_exists(f"{tag.upper()}_db")
    assert not dal.database_exists(f"{tag}_other")


def test_only_a_bare_database_row_is_not_a_catalog(tag: str) -> None:
    bare = dal.ensure_database(f"{tag}_bare")
    connected = f"{tag}_connected"
    store().query_write(
        s.catalog_database.insert().values(name=connected, connection={"x": 1})
    )
    ingested = dal.ensure_database(f"{tag}_ingested")
    store().query_write(
        s.catalog_schema.insert().values(database_id=ingested, name="public")
    )
    assert bare and not dal.database_is_catalog(f"{tag}_bare")
    assert dal.database_is_catalog(connected)
    assert dal.database_is_catalog(f"{tag}_ingested")
    assert not dal.database_is_catalog(f"{tag}_missing")

    connections_dal.clear_connection(database_name=connected)
    assert not dal.database_is_catalog(connected)


def test_a_user_link_is_kept_and_replaced_per_workspace(tag: str) -> None:
    connection = _connection(tag)
    dal.set_user_link(
        connection["id"],
        "ada",
        email="ada@nvidia.com",
        slack_user_id=None,
        checked_at=_NOW,
    )
    dal.set_user_link(
        connection["id"],
        "ada",
        email="ada@nvidia.com",
        slack_user_id="U1",
        checked_at=_NOW,
    )
    [link] = dal.user_links(connection["id"]).values()
    assert (link["user_id"], link["slack_user_id"]) == ("ada", "U1")
    assert dal.user_links(_connection(f"{tag}_other")["id"]) == {}


def test_verified_users_reads_without_failing() -> None:
    assert all({"id", "email"} == set(user) for user in dal.verified_users())
