# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Split a parsed document into chunks that can each be cited and embedded.

A chunk follows the document's own boundaries: a pdf page, a slide, a heading
section, a JSON subtree. Only one that is too large for the embedder is split
further. Neighbouring small sections are not merged, although that would make
fewer chunks: an edit would then move every boundary after it, and the vectors
of text nobody touched could not be reused. Small JSON siblings are, as a file
can hold thousands of them, but in runs whose ends an edit does not move.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import groupby, islice

from auto_ontology.documents import limits
from auto_ontology.documents.embedding_rows import (
    MAX_BYTES,
    MAX_TOKENS,
    build_chunk_text,
    cut,
    measure,
)
from auto_ontology.documents.errors import InvalidFileError
from auto_ontology.documents.model import (
    Chunk,
    ChunkKind,
    Element,
    ElementKind,
    FileType,
    Locator,
    ParsedDocument,
)
from auto_ontology.utils.embedding import _no_inline_images

__all__ = ["TOO_LARGE", "chunk_document"]

TOO_LARGE = (
    "Too large to index: split the file. Record data belongs in a tabular connector."
)

_HEADING_TOKENS = 40
_JSON_PATH_TOKENS = 160
#: A JSON child is small, and shares a chunk, below this part of one.
_SMALL_PART = 4
#: One key in this many ends a run of small children.
_RUN_LENGTH = 32
_SEPARATOR = "\n\n"
_SEPARATOR_TOKENS = 1

_FROM_IMAGE = "[Read from an image]\n"
_NOTES = "Speaker notes:\n"

_TABLE_RULE_CELL = re.compile(r"\s*:?-+:?\s*")
_JSON_STEP = re.compile(
    r"""\.[^.\[]+|\[\d+\]|\["(?:[^"\\]|\\.)*"\]|\['(?:[^'\\]|\\.)*'\]"""
)

#: Where in a JSON document an element is: ``("$", ".orders", "[3]")``.
_Steps = tuple[str, ...]


def chunk_document(document: ParsedDocument, *, title: str) -> list[Chunk]:
    """The chunks of *document*, in reading order. *title* is the stored name.

    Raises :class:`InvalidFileError` once there are more than
    :func:`limits.max_chunks` of them.
    """
    elements = [_cleaned(element) for element in document.elements]
    chunks = _Chunks(document.file_type, title)
    if document.file_type is FileType.PPTX:
        _by_number(chunks, elements, lambda locator: Locator(slide=locator.slide))
    elif document.file_type is FileType.PDF:
        _by_number(chunks, elements, lambda locator: Locator(page=locator.page))
    elif document.file_type is FileType.JSON:
        _by_json_path(
            chunks,
            [
                (_json_steps(element.locator.json_path), element)
                for element in elements
                # An object's name is already in the path of what it holds.
                if element.text and element.kind is not ElementKind.HEADING
            ],
        )
    else:
        _by_section(chunks, elements)
    return chunks.items


def _clean(text: str) -> str:
    """*text* as it will be stored, hashed and embedded.

    Postgres stores neither a NUL nor half a surrogate pair, which a JSON
    escape can produce. An inline image is dropped here as the embedder would
    drop it, so that its base64 is not counted and not split across chunks.
    """
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.encode("utf-8", "replace").decode("utf-8")
    return _no_inline_images(text).strip()


def _one_line(text: str) -> str:
    return " ".join(_clean(text).split())


def _cleaned(element: Element) -> Element:
    where = element.locator
    return replace(
        element,
        text=_clean(element.text),
        locator=replace(
            where,
            section_path=tuple(_one_line(part) for part in where.section_path),
            json_path=None if where.json_path is None else _clean(where.json_path),
        ),
    )


# ── Boundaries, by format ────────────────────────────────────────────────────


def _by_number(
    chunks: _Chunks, elements: list[Element], place: Callable[[Locator], Locator]
) -> None:
    """One group per page or slide, speaker notes last."""
    groups: dict[Locator, list[Element]] = {}
    for element in elements:
        groups.setdefault(place(element.locator), []).append(element)
    for locator, group in groups.items():
        group.sort(key=lambda element: element.kind is ElementKind.NOTES)
        chunks.add(locator, map(_block, group))


@dataclass
class _Section:
    path: tuple[str, ...]
    heading: Element | None
    body: list[Element]


def _by_section(chunks: _Chunks, elements: list[Element]) -> None:
    """One group per heading section, its path in the locator."""
    sections = _sections(elements)
    for index, section in enumerate(sections):
        path = tuple(cut(part, _HEADING_TOKENS) for part in section.path)
        body = section.body
        if section.heading is not None:
            following = sections[index + 1].path if index + 1 < len(sections) else ()
            if path[-1:] != (_one_line(section.heading.text),):
                # Cut in the path, so this is the only place that has all of it.
                body = [section.heading, *body]
            elif not body and following[: len(section.path)] != section.path:
                # Nothing under it, and no subsection whose path carries it.
                body = [section.heading]
        chunks.add(Locator(section_path=path), map(_block, body))


def _sections(elements: list[Element]) -> list[_Section]:
    """The elements by section, as the parser placed them.

    A heading always opens one, so two sections of the same name stay two.
    """
    sections: list[_Section] = []
    for element in elements:
        if not element.text:
            continue
        path = element.locator.section_path
        if element.kind is ElementKind.HEADING:
            sections.append(_Section(path, element, []))
            continue
        if not sections or sections[-1].path != path:
            sections.append(_Section(path, None, []))
        sections[-1].body.append(element)
    return sections


def _json_steps(path: str | None) -> _Steps:
    if not path or path == "$":
        return ("$",)
    steps = tuple(_JSON_STEP.findall(path))
    # A spelling this does not know stays whole: a place of its own.
    return ("$", *steps) if "$" + "".join(steps) == path else ("$", path)


def _json_path(steps: _Steps) -> str:
    if len(steps) > 1 and steps[1].startswith("$"):
        return steps[1]
    return "".join(steps)


def _by_json_path(chunks: _Chunks, items: list[tuple[_Steps, Element]]) -> None:
    """One group per subtree that fits; a larger one is split at its children.

    Small children that follow each other share a chunk, which then has their
    parent's path.
    """
    if not items:
        return
    first, last = min(steps for steps, _ in items), max(steps for steps, _ in items)
    depth = 0
    while depth < min(len(first), len(last)) and first[depth] == last[depth]:
        depth += 1
    here = first[:depth]
    locator = Locator(json_path=cut(_json_path(here), _JSON_PATH_TOKENS))
    if first == last or chunks.fits_one(locator, _json_blocks(items, here)):
        chunks.add(locator, _json_blocks(items, here))
        return
    for run in _json_runs(items, here, chunks.room(locator)):
        _by_json_path(chunks, run)


def _json_blocks(items: list[tuple[_Steps, Element]], here: _Steps) -> Iterator[_Block]:
    for steps, element in items:
        block = _block(element)
        if steps != here:
            # Deeper than the chunk's own path, so it has to name itself.
            path = cut(_json_path(steps), _JSON_PATH_TOKENS)
            block = replace(block, prefix=f"{path}\n{block.prefix}")
        yield block


def _json_runs(
    items: list[tuple[_Steps, Element]], here: _Steps, room: _Room
) -> Iterator[list[tuple[_Steps, Element]]]:
    """The children of *here*: a large one alone, small ones together.

    A run also ends after a key picked by its own name. A key added or removed
    then changes the runs only up to the next such key, not to the end.
    """
    small = _Room(room.tokens // _SMALL_PART, room.bytes // _SMALL_PART)
    run: list[tuple[_Steps, Element]] = []
    left = room
    depth = len(here)
    for step, group in groupby(items, key=lambda item: item[0][depth : depth + 1]):
        child = list(group)
        if _room_after(_json_blocks(child, here), small) is None:
            if run:
                yield run
            yield child
            run, left = [], room
            continue
        after = _room_after(
            _json_blocks(child, here), left.after_separator() if run else left
        )
        if after is None:
            yield run
            run, after = [], _room_after(_json_blocks(child, here), room)
            if after is None:
                raise AssertionError("a small JSON child is larger than a chunk")
        run += child
        left = after
        if zlib.crc32("".join(step).encode("utf-8")) % _RUN_LENGTH == 0:
            yield run
            run, left = [], room
    if run:
        yield run


# ── Packing ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Block:
    """An element's text. *prefix* is repeated on every piece it is split into."""

    kind: ElementKind
    text: str
    prefix: str = ""


@dataclass(frozen=True)
class _Room:
    tokens: int
    bytes: int

    def without(self, text: str) -> _Room | None:
        """What is left after *text*, or ``None`` when it does not fit."""
        end, used, used_bytes = measure(text, tokens=self.tokens, max_bytes=self.bytes)
        if end < len(text):
            return None
        return _Room(self.tokens - used, self.bytes - used_bytes)

    def after_separator(self) -> _Room:
        return _Room(self.tokens - _SEPARATOR_TOKENS, self.bytes - len(_SEPARATOR))


def _block(element: Element) -> _Block:
    prefix = ""
    if element.from_image:
        prefix = _FROM_IMAGE
    elif element.kind is ElementKind.NOTES:
        prefix = _NOTES
    text = element.text
    if element.kind is ElementKind.TABLE:
        lines = text.split("\n", 2)
        if len(lines) == 3 and _is_table_rule(lines[1]):
            prefix += f"{lines[0]}\n{lines[1]}\n"
            text = lines[2]
    return _Block(element.kind, text, prefix)


def _is_table_rule(line: str) -> bool:
    """Whether *line* is the ``|---|---|`` under a markdown table's header."""
    cells = line.strip().strip("|").split("|")
    return all(_TABLE_RULE_CELL.fullmatch(cell) for cell in cells)


def _pack(
    blocks: Iterable[_Block], room: _Room
) -> Iterator[tuple[str, set[ElementKind]]]:
    """Fill chunks of at most *room* in order, splitting only what must be."""
    parts: list[str] = []
    kinds: set[ElementKind] = set()
    left = room
    for block in blocks:
        if not block.text:
            continue
        whole = block.prefix + block.text
        after = (left.after_separator() if parts else left).without(whole)
        if after is None:
            if parts:
                yield _SEPARATOR.join(parts), kinds
                parts, kinds = [], set()
            # One piece at a time, so that the chunk limit stops a huge file
            # early. The last one stays open for what follows to join.
            pieces = _split(block, room)
            whole = next(pieces)
            for piece in pieces:
                yield whole, {block.kind}
                whole = piece
            after = room.without(whole)
            if after is None:
                raise AssertionError("a split piece is larger than its chunk")
        parts.append(whole)
        kinds.add(block.kind)
        left = after
    if parts:
        yield _SEPARATOR.join(parts), kinds


def _room_after(blocks: Iterable[_Block], room: _Room) -> _Room | None:
    """What *blocks* leave of *room*, counted as :func:`_pack` counts them."""
    left: _Room | None = room
    for index, block in enumerate(block for block in blocks if block.text):
        if index:
            left = left.after_separator()
        left = left.without(block.prefix + block.text)
        if left is None:
            return None
    return left


def _split(block: _Block, room: _Room) -> Iterator[str]:
    """*block* in pieces that fit *room*, each starting with its prefix."""
    prefix, text = block.prefix, block.text
    inner = room.without(prefix)
    if (
        inner is None
        or inner.tokens < room.tokens // 2
        or inner.bytes < room.bytes // 2
    ):
        # A header row this wide would be most of every piece.
        prefix, text, inner = "", prefix + text, room
    start = 0
    while start < len(text):
        end, _, _ = measure(
            text, tokens=inner.tokens, max_bytes=inner.bytes, start=start
        )
        if end < len(text):
            end = _boundary(text, start, end, table=block.kind is ElementKind.TABLE)
        if piece := text[start:end].strip():
            yield prefix + piece
        start = end


def _boundary(text: str, start: int, end: int, *, table: bool) -> int:
    """The best place to cut ``text[start:end]``, not far from *end*."""
    if table and (row := text.rfind("\n", start, end)) >= 0:
        return row + 1
    for separator in ("\n\n", "\n", ". ", " "):
        found = text.rfind(separator, start + (end - start) // 2, end)
        if found >= 0:
            return found + len(separator)
    return end


class _Chunks:
    """The chunks made so far, refusing the first one over the limit."""

    def __init__(self, file_type: FileType, title: str) -> None:
        self.items: list[Chunk] = []
        self._file_type = file_type
        self._title = title
        self._limit = limits.max_chunks()

    def fits_one(self, locator: Locator, blocks: Iterable[_Block]) -> bool:
        return len(list(islice(_pack(blocks, self.room(locator)), 2))) < 2

    def add(self, locator: Locator, blocks: Iterable[_Block]) -> None:
        for content, kinds in _pack(blocks, self.room(locator)):
            if len(self.items) >= self._limit:
                raise InvalidFileError(TOO_LARGE)
            text = build_chunk_text(title=self._title, locator=locator, content=content)
            self.items.append(
                Chunk(
                    ordinal=len(self.items),
                    kind=self._kind(kinds),
                    content=content,
                    locator=locator,
                    content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                )
            )

    def room(self, locator: Locator) -> _Room:
        header = build_chunk_text(title=self._title, locator=locator, content="")
        room = _Room(MAX_TOKENS, MAX_BYTES).without(header + _SEPARATOR)
        if room is None:
            raise AssertionError("a chunk header is larger than a chunk")
        return room

    def _kind(self, kinds: set[ElementKind]) -> ChunkKind:
        if kinds == {ElementKind.NOTES}:
            return ChunkKind.NOTES
        if self._file_type is FileType.PPTX:
            return ChunkKind.SLIDE
        if kinds == {ElementKind.TABLE}:
            return ChunkKind.TABLE
        if kinds == {ElementKind.FIGURE}:
            return ChunkKind.FIGURE
        return ChunkKind.TEXT
