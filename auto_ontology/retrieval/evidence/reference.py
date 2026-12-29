# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One way to name a piece of evidence, whatever kind of source it is in.

An answering agent does two things with a retrieval hit it cares about: it
opens it to read the part the preview left out, and it cites it so the answer
can be checked. Both need to say *which* piece of evidence, and they have to
say it the same way -- a citation that cannot be opened is not checkable, and
an opened thing that cannot be cited leaves the answer unsupported.

:class:`Reference` is that one way of saying it, and the only thing the shared
path here understands. What is inside ``locator`` is the reader's business:
a turn number to a transcript, a verbatim quote to a web page, an offset to a
log, a JSON Pointer to a record. Nothing in this module parses it, which is
what lets a second kind of source arrive without touching the agent, the
submission check, or the citation format.

    from auto_ontology.retrieval.evidence import Reference, resolve

    excerpt = resolve(
        Reference("conversation", "h2h_documents", "3"),
        scope=database_name,
        owner=user_id,
    )
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Reference:
    """Where a piece of evidence is, said so that it can be read or cited.

    Frozen because it is used as a set member: an episode keeps the references
    it was actually shown, and a submitted citation is checked against that
    set. A mutable reference could be changed after it was recorded, which is
    the one thing a record of what was seen must not allow.

    *revision* is which version of the source the reference was taken from,
    for sources that have versions -- a content hash for a fetched page, say.
    It is ``None`` for sources that do not: a stored transcript turn is
    written once and never rewritten, so there is no other version of it to
    confuse with this one. Where it is set, a reader that cannot produce that
    revision reports the reference unavailable rather than returning what the
    source says now.
    """

    kind: str
    source_id: str
    locator: str
    revision: str | None = None


@dataclass(frozen=True)
class Excerpt:
    """What a reader returns for a reference: the evidence, and how to name it.

    Separate from :class:`Reference` because they travel differently. The
    reference is written down -- kept as what the episode received, carried in
    the answer as a citation -- and the excerpt is read once and dropped. An
    excerpt that was stored would be a second copy of the source, going stale
    against it; re-resolving the reference costs a lookup and cannot.

    *label* is how the evidence is named to a reader of the answer ("turn 3 of
    h2h_documents, said 2025-02-21"), and each source kind words it its own
    way. *text* is what the source actually says, as the agent was shown it.

    *truncated* says the reader returned less than the source holds. It
    matters for what an agent may conclude: the absence of a fact in a clipped
    excerpt is not evidence that the source lacks it.
    """

    label: str
    text: str
    truncated: bool = False


@dataclass(frozen=True)
class Citations:
    """What an answer said it rests on, against what the episode was shown.

    Kept as the strings the answer wrote rather than as references, because
    the point of the record is to be read back against the answer: a citation
    that parsed into nothing has no reference to name it by, and is exactly
    the case worth seeing.

    The four groups are disjoint and cover *cited*. A citation is *read*
    when the words behind it reached the model, *noted* when they did not but
    a summary the model did read stated what that source said and named it,
    *unread* when the source was named to the model but nothing it said was
    -- a turn shown by its question alone -- and *unseen* when this episode
    never mentioned it, which is also where an entry that means nothing at all
    lands. The first two are support; the third is the failure this record
    exists to count.
    """

    cited: tuple[str, ...] = ()
    read: tuple[str, ...] = ()
    unread: tuple[str, ...] = ()
    unseen: tuple[str, ...] = ()
    noted: tuple[str, ...] = ()


# Keep in sync with the standalone MCP chat parser. Unknown sources are
# allowed, so this bounds each opaque locator, not what its source ID means.
_MAX_CITATION_CHARS = 512


def _is_locator(item: object) -> bool:
    if (
        type(item) is not str
        or len(item) > _MAX_CITATION_CHARS
        or not item.isprintable()
    ):
        return False
    if item.lower() == "note":
        return True
    # Like _cited_reference, split at the last #; IDs may contain spaces and #.
    source, _, turn = item.rpartition("#")
    return bool(source.strip()) and turn.isdecimal()


def _locators(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    # The episode resolves a stripped locator. Normalize every bucket alike.
    return [
        item.strip() for item in raw if type(item) is str and _is_locator(item.strip())
    ]


def serialize_citations(
    raw: Citations | Mapping[str, Any] | None,
) -> dict[str, list[str]] | None:
    """Convert checked citations into a sanitized JSON-ready receipt, or ``None``.

    Keep only conversation locators in the five reference buckets (``cited``,
    ``read``, ``noted``, ``unread``, ``unseen``). Fail closed toward lower-trust
    buckets (``unseen`` > ``unread`` > ``noted`` > ``read``) and place any
    unclassified entry from ``cited`` into ``unseen``, so a model-supplied or
    unseen locator is never promoted to evidence.
    """
    if raw is None:
        return None
    if isinstance(raw, Citations):
        mapping: Mapping[str, Any] = {
            "cited": raw.cited,
            "read": raw.read,
            "noted": raw.noted,
            "unread": raw.unread,
            "unseen": raw.unseen,
        }
    elif isinstance(raw, Mapping):
        mapping = raw
    else:
        return None

    cited = _locators(mapping.get("cited"))
    if not cited:
        return None

    remaining = Counter(cited)

    def _take(key: str) -> list[str]:
        kept: list[str] = []
        for item in _locators(mapping.get(key)):
            if remaining[item] > 0:
                kept.append(item)
                remaining[item] -= 1
        return kept

    unseen = _take("unseen")
    unread = _take("unread")
    noted = _take("noted")
    read = _take("read")
    for item in cited:
        if remaining[item] > 0:
            unseen.append(item)
            remaining[item] -= 1

    return {
        "cited": cited,
        "read": read,
        "noted": noted,
        "unread": unread,
        "unseen": unseen,
    }


#: Reads one reference, within *scope* and *owner*, or returns ``None``.
#:
#: *scope* and *owner* are the caller's authorization, not hints: a reader is
#: given them so that it can refuse a reference outside them, and resolving
#: one is the only way evidence is reached. For conversations *scope* is the
#: database whose memory the episode is answering from, or ``None`` when it
#: answers from every one, and *owner* is the user it answers for: a reader of
#: a source with owners returns only theirs, and nothing for ``None``.
Reader = Callable[
    ["Reference", "str | tuple[str, ...] | None", "str | None"], "Excerpt | None"
]

#: Reader per source kind, which each source registers as it is imported.
#:
#: Mutable and global, which is how a kind that this module has never heard of
#: becomes readable without this module changing. The cost is that a kind is
#: only resolvable once something has imported its reader; an unregistered
#: kind reports unavailable rather than raising, since to a caller the two are
#: the same answer -- no evidence came back.
READERS: dict[str, Reader] = {}


def resolve(
    reference: Reference, scope: str | tuple[str, ...] | None, owner: str | None
) -> Excerpt | None:
    """The evidence *reference* names, or ``None`` when it cannot be read.

    One ``None`` for every way of not reading it -- no reader for the kind, no
    such source, outside *scope* or *owner*, or a revision the reader cannot produce --
    because the caller does the same thing in all four cases: it has no
    evidence, and must not cite what it did not receive. Distinguishing them
    would invite the opposite, a caller that treats some of them as nearly
    having read it.
    """
    read = READERS.get(reference.kind)
    return read(reference, scope, owner) if read is not None else None
