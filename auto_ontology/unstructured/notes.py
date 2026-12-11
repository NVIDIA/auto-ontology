# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read Markdown notes, frontmatter properties, wikilinks, and canonical names."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import PurePosixPath

from auto_ontology.unstructured.ontology import _normalized
from auto_ontology.unstructured.sources import (
    FRONTMATTER,
    MARKDOWN_SUFFIXES,
    Passage,
    _markdown_structure,
    frontmatter,
)

# Not an ![[embed]], and not an index such as df[[col]] or a shell [[ -f x ]].
_WIKILINK = re.compile(
    r"(?<![\w!])\[\[(?!\s)([^\[\]|#\n]+?)(?:(?:#[^\[\]|\n]*?)?(?:\\?\|[^\[\]\n]*)?)?\]\]"
)
_INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)(?:[^\n]|\n(?![ \t]*\n))+?(?<!`)\1(?!`)")
_LOCATOR_SPAN = re.compile(r"@(\d+):(\d+)$")
_DELIMITER_LINE = re.compile(r"^(?:---|\.\.\.)[ \t]*$")
NAME_KEYS = {"title", "aliases", "alias"}
_SCALARS = (str, int, float, date)


def _strip_md_suffix(target: str) -> str:
    target = target.strip()
    suffix = PurePosixPath(target).suffix.lower()
    return target[: -len(suffix)] if suffix in MARKDOWN_SUFFIXES else target


def _link_key(target: str) -> str:
    """Normalize a link target or note name, ignoring a Markdown extension."""
    return _normalized(_strip_md_suffix(target))


def _as_names(value: object) -> list[str]:
    items = value if isinstance(value, list) else [value]
    return [
        s[:160]
        for x in items
        if isinstance(x, _SCALARS) and not isinstance(x, bool) and (s := str(x).strip())
    ]


def _attribute_value(value: object) -> str | None:
    items = value if isinstance(value, list) else [value]
    if not items or not all(isinstance(x, (*_SCALARS, bool)) for x in items):
        return None
    return ", ".join(str(x) for x in items)


def _property_quote(key: str, text: str) -> str | None:
    """The frontmatter lines that state *key*, including indented or list values."""
    m = re.search(
        rf"^([\"']?){re.escape(key)}\1[ \t]*:.*(?:\n(?:[ \t]+\S|-[ \t]).*)*",
        text,
        re.MULTILINE,
    )
    return m.group(0) if m else None


def _mask_code(text: str, body: int = 0) -> str:
    """Replace fenced and inline code spans with spaces, preserving offsets."""
    _, fences = _markdown_structure(text, body=body)
    if fences:
        out, cursor = [], 0
        for start, end in fences:
            out.extend((text[cursor:start], " " * (end - start)))
            cursor = end
        text = "".join((*out, text[cursor:]))
    return _INLINE_CODE.sub(lambda m: " " * len(m.group(0)), text)


def _file_links(
    parts: list[Passage], header: Passage | None
) -> list[tuple[Passage, str, str]]:
    """Extract [[links]] at file level with one fence mask, mapped to passages."""
    spans: list[tuple[int, int]] = []
    for p in parts:
        m = _LOCATOR_SPAN.search(p.reference.locator)
        if not m:
            spans = []
            break
        s, e = int(m.group(1)), int(m.group(2))
        if e - s != len(p.text) or (spans and s < spans[-1][1]):
            spans = []
            break
        spans.append((s, e))

    chunks: list[str] = []
    cursor = 0
    if spans:
        for p, (s, e) in zip(parts, spans, strict=True):
            chunks.extend(("\n" * (s - cursor), p.text))
            cursor = e
    else:
        for p in parts:
            spans.append((cursor, cursor + len(p.text)))
            chunks.append(p.text)
            cursor += len(p.text)

    body = spans[parts.index(header)][1] if header is not None else 0
    text = "".join(chunks)
    masked = _mask_code(text, body)
    starts = [s for s, _ in spans]
    links: list[tuple[Passage, str, str]] = []
    for m in _WIKILINK.finditer(masked):
        idx = bisect_right(starts, m.start()) - 1
        if idx < 0 or m.end() > spans[idx][1]:
            continue
        clean = _strip_md_suffix(m.group(1))
        if clean and len(clean) <= 160:
            # Locate links in the masked text, but quote the source as written.
            links.append((parts[idx], text[m.start() : m.end()], clean))
    return links


@dataclass
class _Note:
    """A Markdown file read as a concept: its names, properties and links."""

    name: str
    # Names that a [[link]] or an extracted term may use for this note.
    keys: list[str]
    aliases: list[str]
    first: Passage
    header: Passage | None
    body: Passage | None
    properties: dict[str, object]
    links: list[tuple[Passage, str, str]]


def _first_content_line(text: str, *, skip_delimiters: bool = True) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and (
            not skip_delimiters or not _DELIMITER_LINE.fullmatch(stripped)
        ):
            return stripped
    return None


def _note_quote(note: _Note) -> tuple[Passage, str]:
    """Select the anchor passage and non-delimiter quote for a Markdown note."""
    if note.header is not None and (
        title := _property_quote("title", note.header.text)
    ):
        return note.header, title
    if note.body is not None:
        headings, _ = _markdown_structure(note.body.text)
        if headings:
            start = headings[0][0]
            end = note.body.text.find("\n", start)
            return note.body, note.body.text[start : None if end < 0 else end].strip()
        if line := _first_content_line(note.body.text):
            return note.body, line
    if note.header is not None and (line := _first_content_line(note.header.text)):
        return note.header, line
    anchor = note.header or note.first
    return anchor, _first_content_line(anchor.text, skip_delimiters=False) or ""


def _markdown_notes(passages: Iterable[Passage]) -> list[_Note]:
    """Read frontmatter and [[links]] from Markdown files, without a model call."""
    files: dict[str, list[Passage]] = defaultdict(list)
    for p in passages:
        if (
            p.reference.kind == "document"
            and PurePosixPath(p.reference.source_id).suffix.lower() in MARKDOWN_SUFFIXES
        ):
            files[p.reference.source_id].append(p)
    stems = Counter(_normalized(PurePosixPath(s).stem) for s in files)
    notes: list[_Note] = []
    for source_id in sorted(files):
        parts = files[source_id]
        header = next((p for p in parts if p.section == FRONTMATTER), None)
        body = next((p for p in parts if p is not header), None)
        props = frontmatter(header.text)[0] if header else {}
        path = PurePosixPath(source_id)
        unique = stems[_normalized(path.stem)] == 1
        bare = path.with_suffix("").as_posix()
        titles = _as_names(props.get("title"))
        name = titles[0] if titles else (path.stem if unique else bare)[:160]
        aliases = _as_names(props.get("aliases")) + _as_names(props.get("alias"))
        keys = [name, *aliases, bare, *([path.stem] if unique else [])]
        notes.append(
            _Note(
                name,
                keys,
                aliases,
                parts[0],
                header,
                body,
                props,
                _file_links(parts, header),
            )
        )
    targets = {_link_key(t) for n in notes for _, _, t in n.links}
    return [
        n
        for n in notes
        if n.properties or n.links or any(_link_key(k) in targets for k in n.keys)
    ]


def canonical_note_names(notes: Iterable[_Note]) -> dict[str, str]:
    """Map unambiguous note keys to their canonical note names.

    Primary note titles take precedence over aliases, and a secondary key
    canonicalizes only when a single note claims it.
    """
    primary: dict[str, dict[str, str]] = defaultdict(dict)
    secondary: dict[str, dict[str, str]] = defaultdict(dict)
    for note in notes:
        norm = _normalized(note.name)
        primary[_link_key(note.name)].setdefault(norm, note.name)
        for key in note.keys[1:]:
            secondary[_link_key(key)].setdefault(norm, note.name)
    canonical = {k: next(iter(v.values())) for k, v in primary.items() if len(v) == 1}
    for k, v in secondary.items():
        if k not in primary and len(v) == 1:
            canonical[k] = next(iter(v.values()))
    return canonical
