# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain text and markdown, and the markdown pieces the other parsers share."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from auto_ontology.documents.errors import InvalidFileError
from auto_ontology.documents.model import (
    Element,
    ElementKind,
    FileType,
    Locator,
    ParsedDocument,
)

__all__ = ["SectionStack", "TextParser", "markdown_table"]

_HEADING = re.compile(r" {0,3}(#{1,6})(?=[ \t]|$)")
_UNDERLINE = re.compile(r" {0,3}(=+|-+)")
#: Backticks after opening ones make the line inline code, not a fence. The
#: run is possessive: giving backticks back only to scan the rest of the line
#: again would take minutes on a long run.
_FENCE = re.compile(r" {0,3}(`{3,}+(?!.*`)|~{3,})")
_TABLE_RULE_CELL = re.compile(r":?-+:?")
#: A line that opens a list item, a quote or a table row: a rule under it is a
#: divider, not a heading's underline.
_BLOCK_START = re.compile(r" {0,3}(?:[-*+>|]|\d+[.)])(?:\s|$)| {4}|\t")
#: A line that starts a value in YAML front matter. The key may have a colon in
#: it, as ``og:title`` does: only one before a space ends it.
_YAML_KEY = re.compile(r"""(?:"[^"]*"|'[^']*'|[\w$][\w .:/$@+-]*):(?:\s|$)""")


class SectionStack:
    """The headings open at a point in a document, as a section path."""

    def __init__(self) -> None:
        self._open: list[tuple[int, str]] = []

    @property
    def path(self) -> tuple[str, ...]:
        return tuple(text for _, text in self._open)

    def enter(self, rank: int, text: str) -> Element:
        """Open the section *text* heads, closing those of its rank and below.

        The heading's own path ends with itself. Its level is its depth in the
        path, so a document that starts at, or skips to, a low rank still
        counts from 1.
        """
        while self._open and self._open[-1][0] >= rank:
            self._open.pop()
        self._open.append((rank, text))
        return Element(
            ElementKind.HEADING,
            text,
            Locator(section_path=self.path),
            level=len(self._open),
        )


def markdown_table(rows: Iterable[Sequence[str]]) -> str:
    """*rows* as a markdown table, the first of them its header."""
    lines = []
    for row in rows:
        cells = (" ".join(cell.split()).replace("|", "\\|") for cell in row)
        lines.append(f"| {' | '.join(cells)} |")
        if len(lines) == 1:
            lines.append("|" + " --- |" * len(row))
    return "\n".join(lines)


class TextParser:
    """Reads ``.txt`` as paragraphs, and ``.md`` with its headings and tables."""

    def __init__(self, file_type: FileType) -> None:
        self._file_type = file_type

    def parse(self, path: Path) -> ParsedDocument:
        try:
            text = path.read_bytes().decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidFileError("The file is not UTF-8 text.") from exc
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if self._file_type is FileType.MD:
            elements = _read_markdown(lines)
        else:
            elements = _read_plain(lines)
        title = next((e.text for e in elements if e.kind is ElementKind.HEADING), None)
        return ParsedDocument(
            file_type=self._file_type,
            elements=tuple(elements),
            parser="text",
            parser_version="1",
            title=title,
        )


def _read_plain(lines: list[str]) -> list[Element]:
    elements: list[Element] = []
    block: list[str] = []
    for line in [*lines, ""]:
        if line.strip():
            block.append(line.rstrip())
        elif block:
            elements.append(Element(ElementKind.PARAGRAPH, "\n".join(block)))
            block = []
    return elements


def _read_markdown(lines: list[str]) -> list[Element]:
    elements: list[Element] = []
    sections = SectionStack()
    block: list[str] = []

    def flush(kind: ElementKind = ElementKind.PARAGRAPH) -> None:
        if block:
            locator = Locator(section_path=sections.path)
            elements.append(Element(kind, "\n".join(block), locator))
            block.clear()

    at = _front_matter_end(lines)
    block.extend(line.rstrip() for line in lines[:at])
    flush()
    while at < len(lines):
        line = lines[at].rstrip()
        at += 1
        if not line.strip():
            flush()
        elif fence := _FENCE.match(line):
            # Whole, blank lines included: a # inside is a comment, not a heading.
            block.append(line)
            while at < len(lines):
                block.append(lines[at].rstrip())
                at += 1
                if _closes(block[-1], fence[1]):
                    break
            flush()
        elif heading := _HEADING.match(line):
            flush()
            if text := _heading_text(line[heading.end() :]):
                elements.append(sections.enter(len(heading[1]), text))
        elif underline := _UNDERLINE.fullmatch(line):
            if block and not any(map(_BLOCK_START.match, block)):
                text = " ".join(part.strip() for part in block)
                block.clear()
                rank = 1 if underline[1][0] == "=" else 2
                elements.append(sections.enter(rank, text))
            else:
                flush()
        elif "|" in line and at < len(lines) and _is_table_rule(lines[at]):
            flush()
            block.append(line)
            while at < len(lines) and "|" in lines[at]:
                block.append(lines[at].rstrip())
                at += 1
            flush(ElementKind.TABLE)
        else:
            block.append(line)
    flush()
    return elements


def _front_matter_end(lines: list[str]) -> int:
    """Lines of YAML front matter, whose closing ``---`` underlines no heading.

    0 when there is none: a file can also open with a divider, and then what
    follows, up to the next divider, is its text.

    A ``#`` line with a blank one after it can be a comment or a heading. The
    end tells them apart: a divider needs a blank line before it, or it would
    underline the text above.
    """
    if lines[0].rstrip() != "---" or not "".join(lines[1:2]).strip():
        return 0
    has_key = has_heading = False
    for at, line in enumerate(lines[1:], start=1):
        if line.rstrip() == "---":
            if has_heading and not lines[at - 1].strip():
                return 0
            return at + 1 if has_key else 0
        if _YAML_KEY.match(line):
            has_key = True
        elif line.startswith("#"):
            if not "".join(lines[at + 1 : at + 2]).strip():
                has_heading = True
        elif line.strip() and not line.startswith((" ", "\t", "- ", "]", "}")):
            return 0
    return 0


def _closes(line: str, fence: str) -> bool:
    mark = line.strip()
    return len(mark) >= len(fence) and set(mark) == {fence[0]}


def _heading_text(rest: str) -> str:
    """What follows a heading's ``#``, without the ``#`` that may close it."""
    text = rest.strip()
    unclosed = text.rstrip("#")
    return text if unclosed and not unclosed[-1].isspace() else unclosed.strip()


def _is_table_rule(line: str) -> bool:
    cells = line.strip().removeprefix("|").removesuffix("|").split("|")
    return "|" in line and all(_TABLE_RULE_CELL.fullmatch(c.strip()) for c in cells)
