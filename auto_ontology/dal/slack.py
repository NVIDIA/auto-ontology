# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connected Slack workspaces, the channels chosen from them, and their threads.

Three tables, in the order a channel reaches memory:

* ``slack_connection`` -- one row per workspace. The bot token is in Vault;
  only without Vault is it kept here, and it is never read back but by
  :func:`read_token`.
* ``slack_channel_sync`` -- a channel chosen for sync, the scope its memory is
  filed under, and the watermark and status of its last sync.
* ``slack_thread`` -- what a sync fetched, redacted, kept so the transcript can
  be written whole without reading the channel's history again.

Beside them, who may recall a channel: ``slack_user_link`` (which Slack user
each verified app user is) and ``slack_channel_reader`` (the app users among a
channel's members, as of its last sync).

Writes that must agree with each other (a channel's threads and its watermark)
are one transaction, so a sync that dies part way leaves both as they were.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import psycopg
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import get_engine, store, write_transaction
from auto_ontology.infra.postgres import (
    FRONTEND_SCHEMA,
    get_postgres_connection_string,
)

__all__ = [
    "SlackConnectionExistsError",
    "add_connection",
    "add_channel",
    "channel_readers",
    "channel_threads",
    "connection_lock",
    "database_exists",
    "database_is_catalog",
    "delete_channel",
    "delete_connection",
    "delete_threads",
    "ensure_database",
    "get_channel",
    "get_connection",
    "get_connection_by_name",
    "known_latest_replies",
    "latest_fetch",
    "list_channels",
    "list_connections",
    "read_token",
    "record_sync",
    "set_channel_enabled",
    "set_channel_readers",
    "set_token",
    "set_user_link",
    "store_threads",
    "sync_lock",
    "turn_off_unreadable",
    "user_links",
    "verified_users",
]


class SlackConnectionExistsError(Exception):
    """A connection with this name, or to this workspace, already exists."""


#: Distinguishes "leave it as it is" from ``None``, which clears a column.
_UNSET: Any = object()

_CONNECTION = s.slack_connection
_CHANNEL = s.slack_channel_sync
_THREAD = s.slack_thread
_USER_LINK = s.slack_user_link
_READER = s.slack_channel_reader

#: A connection as callers see it: every column but the token, and whether the
#: row holds one.
_CONNECTION_COLUMNS = (
    *(column for column in _CONNECTION.c if column.name != "token"),
    _CONNECTION.c.token.is_not(None).label("token_in_database"),
)


# -- connections -----------------------------------------------------------


def add_connection(
    *,
    name: str,
    team_id: str,
    team_name: str,
    bot_user_id: str,
    workspace_url: str,
    created_by: str | None,
) -> dict[str, Any]:
    """Record a workspace. Raises :class:`SlackConnectionExistsError` on a repeat."""
    try:
        rows = store().query_write(
            insert(_CONNECTION)
            .values(
                name=name,
                team_id=team_id,
                team_name=team_name,
                bot_user_id=bot_user_id,
                workspace_url=workspace_url,
                created_by=created_by,
            )
            .returning(*_CONNECTION_COLUMNS)
        )
    except IntegrityError as exc:
        raise SlackConnectionExistsError(
            f"A Slack connection named {name!r}, or to workspace {team_id}, exists"
        ) from exc
    return dict(rows[0])


def list_connections() -> list[dict[str, Any]]:
    """Every connection, oldest first."""
    return [
        dict(row)
        for row in store().query_read(
            select(*_CONNECTION_COLUMNS).order_by(
                _CONNECTION.c.created_at, _CONNECTION.c.name
            )
        )
    ]


def get_connection(connection_id: str) -> dict[str, Any] | None:
    rows = store().query_read(
        select(*_CONNECTION_COLUMNS).where(_CONNECTION.c.id == connection_id)
    )
    return dict(rows[0]) if rows else None


def get_connection_by_name(name: str) -> dict[str, Any] | None:
    rows = store().query_read(
        select(*_CONNECTION_COLUMNS).where(_CONNECTION.c.name == name)
    )
    return dict(rows[0]) if rows else None


def set_token(name: str, token: str | None) -> None:
    """Keep *token* on the connection *name*, or clear it with ``None``."""
    store().query_write(
        update(_CONNECTION).where(_CONNECTION.c.name == name).values(token=token)
    )


def read_token(name: str) -> str | None:
    """The token kept on the connection *name*, if any."""
    rows = store().query_read(
        select(_CONNECTION.c.token).where(_CONNECTION.c.name == name)
    )
    return rows[0]["token"] if rows else None


def delete_connection(connection_id: str) -> bool:
    """Delete a connection; its channels and cached threads go with it.

    The memory a channel wrote (turns, graph, upload row) is not here: removing
    it is the service's, which knows the scope and holds the lease.
    """
    rows = store().query_write(
        delete(_CONNECTION)
        .where(_CONNECTION.c.id == connection_id)
        .returning(_CONNECTION.c.id)
    )
    return bool(rows)


# -- channels --------------------------------------------------------------


def add_channel(
    *,
    connection_id: str,
    channel_id: str,
    channel_name: str,
    is_private: bool,
    database_id: str,
    created_by: str | None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Choose a channel for sync, or choose one already chosen again.

    A repeat updates the channel's name, privacy and enabled state, and starts
    its unreadable grace over, as turning it on does. It keeps the scope and
    who first chose it, and the watermark and cached threads: choosing a
    channel again is not a reason to read its history again.
    """
    statement = insert(_CHANNEL).values(
        connection_id=connection_id,
        channel_id=channel_id,
        channel_name=channel_name,
        is_private=is_private,
        database_id=database_id,
        created_by=created_by,
        enabled=enabled,
    )
    rows = store().query_write(
        statement.on_conflict_do_update(
            constraint="uq_slack_channel_sync_connection_channel",
            set_={
                "channel_name": statement.excluded.channel_name,
                "is_private": statement.excluded.is_private,
                "enabled": statement.excluded.enabled,
                "unreadable_since": None,
            },
        ).returning(_CHANNEL)
    )
    return dict(rows[0])


def _channels() -> Any:
    """Channels with the name of their scope, which is how callers refer to it."""
    return select(
        _CHANNEL,
        s.catalog_database.c.name.label("database_name"),
        _CONNECTION.c.name.label("connection_name"),
    ).select_from(
        _CHANNEL.join(_CONNECTION, _CONNECTION.c.id == _CHANNEL.c.connection_id).join(
            s.catalog_database, s.catalog_database.c.id == _CHANNEL.c.database_id
        )
    )


def list_channels(connection_id: str | None = None) -> list[dict[str, Any]]:
    """Channels chosen for sync, by connection then name."""
    statement = _channels().order_by(_CONNECTION.c.name, _CHANNEL.c.channel_name)
    if connection_id is not None:
        statement = statement.where(_CHANNEL.c.connection_id == connection_id)
    return [dict(row) for row in store().query_read(statement)]


def get_channel(channel_sync_id: str) -> dict[str, Any] | None:
    rows = store().query_read(_channels().where(_CHANNEL.c.id == channel_sync_id))
    return dict(rows[0]) if rows else None


def set_channel_enabled(channel_sync_id: str, enabled: bool) -> dict[str, Any] | None:
    """Turn a channel's sync on or off, keeping what it has synced.

    Turning it off clears its readers: membership is no longer checked, so
    nobody recalls it until a sync after it is turned on again. Turning it on
    starts its unreadable grace again: a channel turned off for staying
    unreadable would otherwise be turned off by the very next pass.
    """
    values: dict[str, Any] = {"enabled": enabled}
    if enabled:
        values["unreadable_since"] = None
    with write_transaction():
        rows = store().query_write(
            update(_CHANNEL)
            .where(_CHANNEL.c.id == channel_sync_id)
            .values(**values)
            .returning(_CHANNEL.c.id)
        )
        if rows and not enabled:
            store().query_write(
                delete(_READER).where(_READER.c.channel_sync_id == channel_sync_id)
            )
    return get_channel(str(rows[0]["id"])) if rows else None


def turn_off_unreadable(channel_sync_id: str, *, before: datetime) -> bool:
    """Turn off a channel unreadable since *before*, clearing its readers.

    Returns whether it did. Only while it is still on and still unreadable
    since then: turning it on or choosing it again in between restarts its
    grace, and it is not turned off on what an earlier read saw.
    """
    with write_transaction():
        rows = store().query_write(
            update(_CHANNEL)
            .where(
                _CHANNEL.c.id == channel_sync_id,
                _CHANNEL.c.enabled.is_(True),
                _CHANNEL.c.unreadable_since <= before,
            )
            .values(enabled=False)
            .returning(_CHANNEL.c.id)
        )
        if rows:
            store().query_write(
                delete(_READER).where(_READER.c.channel_sync_id == channel_sync_id)
            )
    return bool(rows)


def delete_channel(channel_sync_id: str) -> bool:
    """Stop syncing a channel. Its cached threads go with it."""
    rows = store().query_write(
        delete(_CHANNEL)
        .where(_CHANNEL.c.id == channel_sync_id)
        .returning(_CHANNEL.c.id)
    )
    return bool(rows)


def record_sync(
    channel_sync_id: str,
    *,
    status: str,
    now: datetime,
    error: str | None = None,
    oldest_ts: str | None = None,
    unreadable_since: datetime | None = _UNSET,
) -> None:
    """Record how a sync of the channel ended.

    *oldest_ts* moves the watermark and is given only for a sync whose threads
    are stored; leaving it out keeps the old one, so a failed run restarts from
    the same point. *unreadable_since* is left alone unless given, ``None``
    clearing it.
    """
    values: dict[str, Any] = {
        "status": status,
        "error": error,
        "last_run_at": now,
    }
    if status == "ok":
        values["last_success_at"] = now
    if oldest_ts is not None:
        values["oldest_ts"] = oldest_ts
    if unreadable_since is not _UNSET:
        values["unreadable_since"] = unreadable_since
    store().query_write(
        update(_CHANNEL).where(_CHANNEL.c.id == channel_sync_id).values(**values)
    )


# -- the thread cache ------------------------------------------------------


def known_latest_replies(channel_sync_id: str) -> dict[str, str]:
    """Thread ``ts`` to the ``latest_reply`` stored for it."""
    rows = store().query_read(
        select(_THREAD.c.thread_ts, _THREAD.c.latest_reply_ts).where(
            _THREAD.c.channel_sync_id == channel_sync_id
        )
    )
    return {str(row["thread_ts"]): str(row["latest_reply_ts"]) for row in rows}


def store_threads(
    channel_sync_id: str,
    threads: Sequence[Mapping[str, Any]],
    *,
    oldest_ts: str | None,
    now: datetime,
) -> int:
    """Keep *threads* and move the watermark, in one transaction.

    Each thread is ``{"thread_ts", "latest_reply_ts", "messages"}`` and replaces
    the stored copy of that thread. The watermark moves only with them, so a
    crash between the two cannot record progress for threads that were not kept.
    """
    with write_transaction():
        for thread in threads:
            statement = insert(_THREAD).values(
                channel_sync_id=channel_sync_id,
                thread_ts=thread["thread_ts"],
                latest_reply_ts=thread["latest_reply_ts"],
                messages=list(thread["messages"]),
                fetched_at=now,
            )
            store().query_write(
                statement.on_conflict_do_update(
                    constraint="uq_slack_thread_channel_thread",
                    set_={
                        "latest_reply_ts": statement.excluded.latest_reply_ts,
                        "messages": statement.excluded.messages,
                        "fetched_at": statement.excluded.fetched_at,
                    },
                )
            )
        if oldest_ts is not None:
            store().query_write(
                update(_CHANNEL)
                .where(_CHANNEL.c.id == channel_sync_id)
                .values(oldest_ts=oldest_ts)
            )
        count = store().query_read(
            select(func.count().label("total"))
            .select_from(_THREAD)
            .where(_THREAD.c.channel_sync_id == channel_sync_id)
        )
        total = int(count[0]["total"])
        store().query_write(
            update(_CHANNEL)
            .where(_CHANNEL.c.id == channel_sync_id)
            .values(threads=total)
        )
    return total


def latest_fetch(channel_sync_id: str) -> datetime | None:
    """When a channel's cache last changed, or ``None`` if it holds nothing.

    The version of the transcript written from it: a transcript made from the
    cache as of this time holds everything up to it.
    """
    rows = store().query_read(
        select(func.max(_THREAD.c.fetched_at).label("latest")).where(
            _THREAD.c.channel_sync_id == channel_sync_id
        )
    )
    return rows[0]["latest"] if rows else None


def channel_threads(channel_sync_id: str) -> list[dict[str, Any]]:
    """Every cached thread of a channel, oldest root first."""
    return [
        dict(row)
        for row in store().query_read(
            select(_THREAD)
            .where(_THREAD.c.channel_sync_id == channel_sync_id)
            .order_by(_THREAD.c.thread_ts)
        )
    ]


def delete_threads(
    channel_sync_id: str, thread_ts: Sequence[str], *, now: datetime
) -> int:
    """Forget threads Slack no longer has. Returns how many were deleted.

    The threads left are stamped *now*, so :func:`latest_fetch` moves and the
    transcript, which still holds the deleted ones, is written again.
    """
    if not thread_ts:
        return 0
    with write_transaction():
        rows = store().query_write(
            delete(_THREAD)
            .where(
                _THREAD.c.channel_sync_id == channel_sync_id,
                _THREAD.c.thread_ts.in_(list(thread_ts)),
            )
            .returning(_THREAD.c.id)
        )
        if rows:
            store().query_write(
                update(_THREAD)
                .where(_THREAD.c.channel_sync_id == channel_sync_id)
                .values(fetched_at=now)
            )
    return len(rows)


@contextmanager
def _advisory(key: str, *, wait: bool) -> Iterator[bool]:
    """Hold the session advisory lock *key*; yields whether it was taken."""
    if get_engine().dialect.name != "postgresql":
        yield True
        return
    take = "pg_advisory_lock" if wait else "pg_try_advisory_lock"
    with psycopg.connect(
        get_postgres_connection_string(), autocommit=True, connect_timeout=3
    ) as conn:
        row = conn.execute(
            f"SELECT {take}(hashtextextended(%s, 0))::text", (key,)
        ).fetchone()
        # Closing the connection releases the lock.
        yield wait or bool(row and row[0] == "true")


@contextmanager
def sync_lock(channel_sync_id: str, *, wait: bool = False) -> Iterator[bool]:
    """Hold a channel for one sync; yields whether it was free.

    Two passes over one channel (the timer's and a "Sync now") would each move
    the watermark and overwrite the other's threads with what it read earlier.
    With *wait* it waits for the other pass instead, and is always taken.
    """
    with _advisory(f"auto_ontology.slack_sync:{channel_sync_id}", wait=wait) as free:
        yield free


@contextmanager
def connection_lock(name: str) -> Iterator[None]:
    """Hold a connection name while its token is stored, moved or deleted.

    The token is keyed by name, so a move to Vault that read the row before a
    disconnect would otherwise write it back after, or over the token of a
    connection made since under the same name.
    """
    with _advisory(f"auto_ontology.slack_connection:{name}", wait=True):
        yield


# -- readers ---------------------------------------------------------------

#: App users whose email is theirs: signed in through SSO, or marked verified
#: (the bootstrap admin, an accepted invite). Anyone else could have been given
#: any address by an admin, and an address is what makes them a channel member.
_VERIFIED_USERS_SQL = f"""
SELECT u.id, u.email
  FROM {FRONTEND_SCHEMA}."user" AS u
 WHERE COALESCE(u.banned, false) = false
   AND (u."emailVerified"
        OR EXISTS (SELECT 1 FROM {FRONTEND_SCHEMA}.account AS a
                    WHERE a."userId" = u.id AND a."providerId" <> 'credential'))
 ORDER BY u.id
"""


def verified_users() -> list[dict[str, str]]:
    """Every app user whose email can be trusted, as ``{"id", "email"}``.

    Empty before the frontend has created its tables.
    """
    installed = store().query_read(
        select(
            func.to_regclass(f'{FRONTEND_SCHEMA}."user"').is_not(None).label("exists")
        )
    )
    if not (installed and installed[0]["exists"]):
        return []
    return [
        {"id": str(row["id"]), "email": str(row["email"])}
        for row in store().query_read(text(_VERIFIED_USERS_SQL))
    ]


def user_links(connection_id: str) -> dict[str, dict[str, Any]]:
    """Each app user's Slack user in a workspace, by app user id."""
    return {
        str(row["user_id"]): dict(row)
        for row in store().query_read(
            select(_USER_LINK).where(_USER_LINK.c.connection_id == connection_id)
        )
    }


def set_user_link(
    connection_id: str,
    user_id: str,
    *,
    email: str,
    slack_user_id: str | None,
    checked_at: datetime,
) -> None:
    """Record which Slack user *user_id* is, ``None`` for no one."""
    statement = insert(_USER_LINK).values(
        connection_id=connection_id,
        user_id=user_id,
        email=email,
        slack_user_id=slack_user_id,
        checked_at=checked_at,
    )
    store().query_write(
        statement.on_conflict_do_update(
            index_elements=[_USER_LINK.c.connection_id, _USER_LINK.c.user_id],
            set_={
                "email": statement.excluded.email,
                "slack_user_id": statement.excluded.slack_user_id,
                "checked_at": statement.excluded.checked_at,
            },
        )
    )


def set_channel_readers(channel_sync_id: str, user_ids: Sequence[str]) -> None:
    """Make *user_ids* the app users who may recall a channel, and no one else.

    A channel that is off gets none. Its row is locked first, so a sync that
    listed members before the channel was turned off either commits before
    the turn-off clears them, or waits for it and then finds the channel off.
    """
    with write_transaction():
        enabled = store().query_read(
            select(_CHANNEL.c.enabled)
            .where(_CHANNEL.c.id == channel_sync_id)
            .with_for_update()
        )
        if not (enabled and enabled[0]["enabled"]):
            user_ids = []
        store().query_write(
            delete(_READER).where(_READER.c.channel_sync_id == channel_sync_id)
        )
        if user_ids:
            store().query_write(
                insert(_READER)
                .values(
                    [
                        {"channel_sync_id": channel_sync_id, "user_id": user_id}
                        for user_id in sorted(set(user_ids))
                    ]
                )
                .on_conflict_do_nothing()
            )


def channel_readers(channel_sync_id: str) -> set[str]:
    """The app users who may recall a channel."""
    return {
        str(row["user_id"])
        for row in store().query_read(
            select(_READER.c.user_id).where(
                _READER.c.channel_sync_id == channel_sync_id
            )
        )
    }


# -- scopes ----------------------------------------------------------------


def ensure_database(name: str) -> str:
    """The id of the catalog database called *name*, created if absent.

    A chosen channel needs its scope to exist before its first sync, because the
    channel row points at it.
    """
    store().query_write(
        insert(s.catalog_database)
        .values(name=name)
        .on_conflict_do_nothing(index_elements=[s.catalog_database.c.name])
    )
    rows = store().query_read(
        select(s.catalog_database.c.id).where(s.catalog_database.c.name == name)
    )
    return str(rows[0]["id"])


def database_is_catalog(name: str) -> bool:
    """Whether the catalog database called *name* holds a connection or a schema.

    Slack memory is filed under a bare database row; one with either is a
    database connection, which a reset or delete would take the memory with.
    """
    database = s.catalog_database
    has_schema = (
        select(s.catalog_schema.c.id)
        .where(s.catalog_schema.c.database_id == database.c.id)
        .exists()
    )
    rows = store().query_read(
        select(database.c.id).where(
            database.c.name == name,
            # A cleared connection is JSON null, not SQL NULL.
            (
                database.c.connection.is_not(None)
                & (func.jsonb_typeof(database.c.connection) != "null")
            )
            | has_schema,
        )
    )
    return bool(rows)


def database_exists(name: str) -> bool:
    """Whether a catalog database is called *name*, ignoring case."""
    rows = store().query_read(
        select(s.catalog_database.c.id).where(
            func.lower(s.catalog_database.c.name) == name.lower()
        )
    )
    return bool(rows)
