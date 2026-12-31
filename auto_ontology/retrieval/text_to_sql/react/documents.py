# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``retrieve(purpose="document")``: what the uploaded documents say.

A fourth source, for what neither the data nor the catalog records: a policy,
an agreed definition, how a process works, the threshold a rule sets.

Each passage is shown with a short id, and the id is what an answer cites. The
reference behind it is kept here rather than shown: a model asked to copy a key
and a hash gets them wrong, and an id that was never handed out cannot pass for
a passage that was read.
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from typing import Any

from auto_ontology.documents.evidence import DOCUMENT
from auto_ontology.documents.search import (
    DocumentHit,
    ready_document_names,
    retrieve_documents,
)
from auto_ontology.retrieval.evidence import Reference
from auto_ontology.retrieval.text_to_sql.react import config, prompts
from auto_ontology.retrieval.text_to_sql.react.context import (
    DocumentPassage,
    ToolContext,
)
from auto_ontology.retrieval.text_to_sql.react.information import _cut

_PASSAGE = "document_passage"
_NOTE = "document_note"
_LIST = "document_list"

#: What the model writes to cite the list of the documents.
LIST_CITATION = "list"

#: What citing it names. Never a source the user is shown: there is no text
#: behind it to open.
_LISTING = Reference(_LIST, LIST_CITATION, "")

#: Any spelling of the tags below inside a passage. A document is an untrusted
#: file: a closing tag in it would let the rest read as something else, and an
#: opening one would pass its own words off as another document's.
_TAG = re.compile(rf"<(?=\s*/?\s*(?:{_PASSAGE}|{_NOTE}|{_LIST})\b)", re.IGNORECASE)


#: What the user is told instead of an answer from documents that names no
#: passage, even after it was sent back for one. Worded to be true as well when
#: the documents simply do not cover the question.
UNVERIFIED = "I couldn't find an answer in the uploaded documents that I can verify."

#: Most of a passage's label its tag carries: a heading can be a whole paragraph.
_MAX_SOURCE_CHARS = 500

#: Said under a passage that was cut, so the model does not spend a submission
#: on citing it. There is no tool that opens the rest.
_CUT = (
    "That passage was cut, so it cannot be cited. Do not answer from it: use "
    "another passage, or say the documents could not be read in full."
)


def _fence(tag: str, attributes: str, body: str, room: int) -> str:
    """*body* inside ``<tag>``, cut so that the whole block fits in *room*."""
    head, tail = f"<{tag}{attributes}>\n", f"\n</{tag}>"
    body = _TAG.sub("<\\\\", body)
    space = room - len(head) - len(tail)
    if len(body) > space:
        body = _cut(body, max(space, 1))
    return head + body + tail


def _passage_id(ctx: ToolContext, reference: Reference) -> str:
    """The id *reference* is shown under: the one it already has, or the next."""
    for passage_id, passage in ctx.document_passages.items():
        if passage.reference == reference:
            return passage_id
    return f"d{len(ctx.document_passages) + 1}"


def _reference(hit: DocumentHit) -> Reference:
    return Reference(DOCUMENT, hit.document_key, str(hit.ordinal), hit.content_hash)


def _listing(ctx: ToolContext) -> str:
    """The name of every document that can be searched, as many as fit."""
    names = [" ".join(name.split()) for name in ready_document_names()]
    ctx.document_retrieved = True
    if not names:
        return "There are no uploaded documents."
    room = config.max_document_observation_chars() - 200
    shown: list[str] = []
    for name in names:
        room -= len(name) + 3
        if shown and room < 0:
            break
        shown.append(f"- {name}")
    head = f"Uploaded documents ({len(names)}), by file name:\n"
    listed = head + _fence(_LIST, f' id="{LIST_CITATION}"', "\n".join(shown), 10**9)
    ctx.shown.add(_LISTING)
    ctx.received.add(_LISTING)
    if rest := len(names) - len(shown):
        listed += f"\n… {rest} more not shown."
    return listed


def documents(ctx: ToolContext, query: str) -> str:
    """The passages of the uploaded documents nearest *query*.

    An empty *query* lists the documents instead, since no search can say which
    ones there are.

    Sets ``ctx.document_retrieved`` once the search has returned, including when
    it found nothing, as a conversation search does. Only a passage that was
    shown gets an id, so one there was no room for cannot be cited.
    """
    query = (query or "").strip()
    if not query:
        return _listing(ctx)
    found = retrieve_documents(query)
    ctx.document_retrieved = True
    if not found.passages and not found.note:
        return (
            f"The uploaded documents hold nothing on {query!r}. The answer is not here."
        )

    room = config.max_document_observation_chars() - 200
    blocks: list[str] = []
    if ctx.recorded_cutoff is not None:
        blocks.append(
            "Documents have no recorded date, so the limit "
            f"{ctx.recorded_cutoff.phrase()} was not applied to these."
        )
    if found.note:
        blocks.append(_fence(_NOTE, "", found.note, room // 2))
    room -= sum(len(block) + 2 for block in blocks)

    shown = 0
    for hit in found.passages:
        reference = _reference(hit)
        passage_id = _passage_id(ctx, reference)
        # A file name is the uploader's text too.
        source = html.escape(" ".join(hit.label.split()), quote=True)
        source = source[:_MAX_SOURCE_CHARS]
        attributes = f' id="{passage_id}" source="{source}"'
        whole = _fence(_PASSAGE, attributes, hit.content, 10**9)
        cut = len(whole) > room
        if cut:
            if shown:
                break
            # The first is shown whatever its length: a narrower query would
            # find the same passage and could not make it shorter.
            whole = _fence(_PASSAGE, attributes, hit.content, room - len(_CUT) - 2)
        blocks.append(whole)
        room -= len(whole) + 2
        shown += 1
        ctx.document_passages[passage_id] = DocumentPassage(
            reference, hit.label, hit.content
        )
        ctx.shown.add(reference)
        if cut:
            # Shown, but not read: what an answer needs may be in the rest.
            blocks.append(_CUT)
            room = 0
        else:
            ctx.received.add(reference)
    if rest := len(found.passages) - shown:
        blocks.append(
            f"… {rest} more passages not shown; narrow the query to see them."
        )
    return "\n\n".join(blocks)


def listing_reference(text: str) -> Reference | None:
    """What *text* cites when it cites the list of the documents."""
    return _LISTING if text.strip().lower() == LIST_CITATION else None


def _cites_listing(ctx: ToolContext) -> bool:
    """Whether the submission says it rests on a list of the documents it was shown."""
    return ctx.citations is not None and any(
        listing_reference(text) for text in ctx.citations.read
    )


def named_citations(cited: Sequence[str] | str) -> list[str]:
    """*cited* without :data:`prompts.NO_CITATION`, which names no source.

    It is a claim all the same: an answer that says it used none of the passages
    is not asked which one it used, as an answer that says nothing is.
    """
    cited = [cited] if isinstance(cited, str) else cited
    return [text for text in cited if str(text).strip().lower() != prompts.NO_CITATION]


def cited_passages(ctx: ToolContext) -> list[DocumentPassage]:
    """The passages the submission cited, each once, in the order cited."""
    cited: dict[Reference, DocumentPassage] = {}
    for text in ctx.citations.read if ctx.citations is not None else ():
        passage = ctx.document_passages.get(text.strip().lower())
        if passage is not None:
            cited.setdefault(passage.reference, passage)
    return list(cited.values())


def unnamed_sources_note(ctx: ToolContext, answer: str) -> str:
    """A line naming the cited documents *answer* does not name, or ``""``.

    A document counts as named by its file name or by the words of it:
    "the rental policy" names ``rental-policy.md``.
    """

    def words(text: str) -> str:
        return " ".join(re.findall(r"\w+", text.replace("_", " ").casefold()))

    said = f" {words(answer)} "
    files = dict.fromkeys(
        passage.label.split(", ", 1)[0] for passage in cited_passages(ctx)
    )
    missing = [
        name
        for name in files
        if f" {words(name.rpartition('.')[0] or name)} " not in said
    ]
    return f"This answer also uses: {', '.join(missing)}." if missing else ""


def document_citations(ctx: ToolContext) -> list[dict[str, Any]]:
    """The passages the submission cited, as the answer carries them.

    Only ones the model was shown, each once, in the order cited. What is kept
    is where the text is and its hash, never the text: opening a citation reads
    the document as it is then.
    """
    return [
        {
            "document_key": passage.reference.source_id,
            "ordinal": int(passage.reference.locator),
            "content_hash": passage.reference.revision,
            "label": passage.label,
        }
        for passage in cited_passages(ctx)
    ]


def unsourced_answer(ctx: ToolContext) -> bool:
    """Whether an answer in words would rest on documents and name no passage.

    Only when documents are the one source searched and passages were shown.
    An answer that had the catalog, a conversation or a query as well may rest
    on that. One that rests on the list of the documents has no passage to cite,
    and says so by citing the list: that the list was shown is not enough, since
    the answer may be from a passage all the same. An id that was never shown, or
    a passage that was cut, is no source.
    """
    return (
        bool(ctx.document_passages)
        and not (
            ctx.information_retrieved
            or ctx.conversation_retrieved
            or ctx.other_source_searched
            or ctx.sql_runs
        )
        and not document_citations(ctx)
        and not _cites_listing(ctx)
    )


def uncited_refusal(ctx: ToolContext, unsourced: bool = False) -> str | None:
    """Why ``submit`` sends back an answer that names no passage; ``None`` to accept.

    Once, and never on the last attempt. Any other answer may well rest on
    none of them, so its second submission is taken as it comes. An *unsourced*
    one (:func:`unsourced_answer`) can rest on nothing else, so after this
    ``submit`` replaces it with :data:`UNVERIFIED`.
    """
    if not ctx.document_passages or ctx.citation_asked or ctx.last_answer_attempt:
        return None
    if ctx.citations is not None and not unsourced:
        return None
    ctx.citation_asked = True
    if unsourced:
        listed = (
            f"If it says only which documents there are, cite {LIST_CITATION}. "
            if _LISTING in ctx.received
            else ""
        )
        return (
            "Not accepted yet. You searched only the documents and cite no "
            "passage you were shown. Submit again with the id of each passage "
            "the answer uses in cited, searching again first if you need to. "
            f"{listed}"
            "Never cite one that does not support the answer: with none, the "
            "user is told that no answer could be verified."
        )
    return (
        "Not accepted yet. You were shown document passages and cite none. If "
        "the answer or its query uses anything from one, submit again with its "
        "id in cited. If it uses none of them, submit the same answer again with "
        f"cited set to {prompts.NO_CITATION}."
    )
