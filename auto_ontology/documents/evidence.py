# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opening a citation of an uploaded document.

A citation is ``Reference("document", document_key, "<ordinal>", content_hash)``.
The key is the same for every version of the document, so a citation outlives
an update; the hash says which text was cited, so an update cannot put other
words behind it.

Registered in :data:`~auto_ontology.retrieval.evidence.READERS` on import.
:mod:`auto_ontology.documents.search` imports this module, so whatever can
find a passage can also open it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from auto_ontology.dal import documents as dal
from auto_ontology.dal.schema import DocumentStatus
from auto_ontology.documents.model import Locator
from auto_ontology.retrieval.evidence import READERS, Excerpt, Reference

__all__ = ["CHANGED", "DOCUMENT", "chunk_label"]

#: The kind of source a document's chunk is, in an evidence reference.
DOCUMENT = "document"

#: Ends the label of a citation whose text is no longer in the document.
CHANGED = "changed since cited"

#: The largest ordinal the integer column holds.
_MAX_ORDINAL = 2**31 - 1


def chunk_label(file_name: str, chunk: Mapping[str, Any]) -> str:
    """How a chunk is named to a reader: ``Q3 Review.pptx, slide 2``."""
    locator = Locator.from_json(chunk["locator"])
    if locator.slide is not None:
        place = f"slide {locator.slide}"
    elif locator.page is not None:
        place = f"page {locator.page}"
    elif locator.json_path:
        place = locator.json_path
    elif locator.section_path:
        place = f"section {' > '.join(locator.section_path)}"
    else:
        # Plain text with no headings: its position is all there is.
        place = f"passage {chunk['ordinal'] + 1}"
    return f"{file_name}, {place}"


def _storable(text: str) -> bool:
    """Whether Postgres can hold *text*; it raises on being asked for the rest."""
    try:
        text.encode()
    except UnicodeEncodeError:
        return False
    return "\0" not in text


def _current(document_key: str, scope: str) -> dict[str, Any] | None:
    """The version *scope* can read now, or ``None``."""
    document = dal.get_current_by_key(document_key)
    if (
        document is None
        or document["database_name"] != scope
        or document["status"] != DocumentStatus.READY.value
    ):
        return None
    return document


def _stored_chunk(
    reference: Reference, scope: str | None, owner: str | None
) -> Excerpt | None:
    """Read one cited chunk for the shared evidence path.

    When the cited text is gone the excerpt is empty and ``truncated``, and its
    label says so and names what is at that position now. The new text is never
    returned: the answer was not based on it.

    *owner* is not used, as a document belongs to its database and not to the
    user who uploaded it. That leaves *scope* as the only authorization, so
    with none nothing is read. A reference with no *revision* does not say
    which text it cites, and is refused too, as is one no chunk could have: an
    answer writes these, and a query for such a value raises.
    """
    if scope is None or reference.revision is None:
        return None
    try:
        ordinal = int(reference.locator)
    except (TypeError, ValueError):
        return None
    if not 0 <= ordinal <= _MAX_ORDINAL:
        return None
    if not (_storable(reference.source_id) and _storable(reference.revision)):
        return None

    document = _current(reference.source_id, scope)
    while document is not None:
        there = dal.get_chunk_at(document["id"], ordinal)
        # The cited position first, for a document that repeats the text.
        if there is not None and there["content_hash"] == reference.revision:
            cited = there
        else:
            cited = dal.find_chunk(document["id"], reference.revision)
        if cited is not None:
            return Excerpt(
                label=chunk_label(document["file_name"], cited), text=cited["content"]
            )
        # An update that took over between these reads deleted the chunks they
        # looked for, which says nothing about whether the text changed.
        latest = _current(reference.source_id, scope)
        if latest is not None and latest["id"] == document["id"]:
            name = document["file_name"]
            label = chunk_label(name, there) if there is not None else name
            return Excerpt(label=f"{label} ({CHANGED})", text="", truncated=True)
        document = latest
    return None


READERS[DOCUMENT] = _stored_chunk
