# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every subject one transcript's graph holds, by name.

A search can only find what someone thought to look for, and a reader with no
list cannot think of a subject it has not already seen. The ``retrieve`` tool
answers this halfway: its result opens with "Things this conversation is
about", but only for the subgraph that already matched, which is the subgraph
it was going to return anyway. Asked to summarise a project's security work,
the agent searched Argon2, CSRF and session handling, never searched "account
lockout", and said nothing about it -- although ``Account lockout`` and
``Redis`` were both extracted at ingest and sitting in the graph.

This is the same block made global, and it is the cheap half of the problem:
two columns that are already stored, joined, with no model call and no new
row. What it deliberately does not carry is content. A name says a subject was
discussed; what was said about it stays behind a search, where the superseding
and contradiction edges come with it.

Only the ``object`` kind is listed, which is the kind marking a thing rather
than a statement about one. The statement kinds are whole sentences -- they are
the transcript's content, they are what the retriever exists to deliver, and
including them would turn a list of search terms into a second, worse copy of
the graph. Bare timestamps go for the same reason: a date is not a subject to
search for.
"""

from __future__ import annotations

import logging

from sqlalchemy import any_, literal, select

from auto_ontology.conversations.store import Owner, in_memory, owned_by
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store

logger = logging.getLogger(__name__)

__all__ = ["conversation_inventory", "inventory_listing"]


def conversation_inventory(
    database_name: str | None, *, owner: Owner
) -> tuple[str, ...]:
    """The subjects *owner*'s transcripts in *database_name* hold, alphabetically.

    *database_name* of ``None`` lists every memory's. Empty when the database has no conversation graph, which is the common
    case and not an error: most databases have no conversation memory at all.
    A failure to read is also empty rather than raised -- this answers one
    optional tool call, and an episode that can still search must not die
    because the listing behind it could not be built.
    """
    n, db = s.conversation_node, s.catalog_database
    query = in_memory(
        select(n.c.name)
        .distinct()
        .select_from(n.join(db, db.c.id == n.c.database_id))
        .where(
            literal("object") == any_(n.c.kinds),
            n.c.type != "Timestamp",
            owned_by(owner, n),
        )
        .order_by(n.c.name),
        database_name,
    )
    try:
        rows = store().query_read(query)
    except Exception:  # noqa: BLE001 - a prompt section is never worth an episode
        logger.exception("Could not read the inventory for %s", database_name)
        return ()
    return tuple(str(row["name"]) for row in rows)


def inventory_listing(database_name: str | None, limit: int, *, owner: Owner) -> str:
    """:func:`conversation_inventory` as one tool observation of at most *limit*.

    An observation rather than a section of the system prompt, which is where
    this started. As a preamble the list is paid for on every question and
    read by a model that did not ask for it, and a question about one thing
    arrives with ninety other subjects already in front of it. As a tool it
    costs nothing until a model decides its question is broad enough to want
    it, and the deciding is done from the question -- which is the same
    judgement the model already makes about what to search for.

    Over *limit* the list is cut at a name and says so, so the model knows to
    search for a subject it does not see.
    """
    names = conversation_inventory(database_name, owner=owner)
    if not names:
        return (
            "No subjects are recorded for this database's past conversations. "
            "There may be no transcripts, or none may be indexed."
        )
    heading = (
        f"Every subject these transcripts record ({len(names)}). A name says "
        "the subject was discussed and nothing about what was said, which "
        "only a conversation search returns.\n\n"
    )
    text = heading + ", ".join(names)
    if len(text) <= limit:
        return text
    cut = (
        f"\n\nThe list is incomplete: {{}} of {len(names)} subjects fit. Search "
        "with purpose=conversation for a subject not shown."
    )
    room = limit - len(heading) - len(cut.format(len(names)))
    shown: list[str] = []
    size = 0
    for name in names:
        if size + len(name) + 2 > room:
            break
        shown.append(name)
        size += len(name) + 2
    return (heading + ", ".join(shown) + cut.format(len(shown)))[:limit]
