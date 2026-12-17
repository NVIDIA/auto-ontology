# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Split source code in any tree-sitter language into AST-aligned regions.

This follows the cAST algorithm used by NVIDIA's CodeCopilot indexer: walk the
syntax tree, greedily pack sibling nodes into windows bounded by a
non-whitespace character budget, recurse into any node too large for one
window, and merge adjacent windows of the same parent while they fit. Small
functions therefore share a passage, and a large class is split between its
methods rather than mid-statement.

Two things differ from a chunk list. The regions partition the whole file, so
text between nodes and an oversized leaf are never dropped, and every region
can be cited by character offset. And each region names the definitions it
holds, read from any grammar's ``name`` or ``declarator`` fields rather than
from Python node types, so the extraction model can cite a code symbol in Go,
Java, or TypeScript as well as Python.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import PurePosixPath

import numpy as np

# Grammars the language pack would pick for files read as documents instead.
_DOCUMENT_LANGUAGES = {"markdown", "markdown_inline", "vimdoc", "text"}
_DEFINITION = re.compile(
    r"class|function|method|struct|interface|enum|trait|impl|module|namespace"
    r"|protocol|record|constructor|object_declaration|type_spec|type_alias|union"
    r"|mod_item|type_item|create_table|create_view|create_function"
)
_NOT_DEFINITION = re.compile(
    r"call|parameter|argument|body|_list|type_identifier|modifier|reference"
    r"|declarator|expression"
)
_BODY_SPECIFIERS = frozenset(
    "struct_specifier enum_specifier union_specifier class_specifier".split()
)
_DECLARATOR_NAME_TYPES = {"name", "destructor_name", "operator_name"}
_SQL_CREATES = {"create_table", "create_view", "create_function"}
# Named bindings outside functions: module constants, class fields, globals.
_BINDING = re.compile(
    r"^(assignment|const_spec|var_spec|variable_declarator|const_item|static_item"
    r"|init_declarator|field_declaration|property_declaration|constant_declaration)$"
)
_FUNCTION = re.compile(r"function|method|lambda|closure")
_MAX_SYMBOLS = 64
# A smaller region, such as a decorator or class header left before its body,
# is folded into its neighbor rather than sent to the models on its own.
_MIN_REGION_VISIBLE = 64


@dataclass(frozen=True)
class Region:
    """A span of the source, in characters, and the definitions inside it."""

    start: int
    end: int
    # The definition this region is about, qualified by its enclosing ones.
    symbol: str | None
    symbols: tuple[str, ...]


def language_for(path: str) -> str | None:
    """The tree-sitter grammar for a source path, or None for documents."""
    from tree_sitter_language_pack import detect_language

    suffix = PurePosixPath(path).suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        return None
    language = detect_language(path)
    return None if language in _DOCUMENT_LANGUAGES else language


@cache
def _language(language: str) -> object:
    from tree_sitter_language_pack import get_language

    # Downloads and verifies the grammar on first use, then reads the cache.
    return get_language(language)


def _parser(language: str) -> object:
    from tree_sitter import Parser

    # Build a fresh stateful Parser per call so concurrent callers do not race.
    return Parser(_language(language))


def _go_receiver(node: object) -> str | None:
    """The receiver type name of a Go method_declaration, if present."""
    if (receiver := node.child_by_field_name("receiver")) is None:
        return None
    param = next(
        (c for c in receiver.children if c.type == "parameter_declaration"), None
    )
    typ = param.child_by_field_name("type") if param is not None else None
    while typ is not None:
        if typ.type == "type_identifier":
            text = typ.text.decode("utf-8", "replace").strip() if typ.text else ""
            return text if text and "\n" not in text else None
        if typ.type == "pointer_type":
            typ = next((c for c in typ.children if c.is_named), None)
        elif typ.type in {"generic_type", "type_instantiation_expression"}:
            typ = typ.child_by_field_name("type")
        else:
            return None
    return None


def _name(node: object) -> str | None:
    """The declared name of a definition node, if the grammar exposes one."""
    if not _DEFINITION.search(node.type) or _NOT_DEFINITION.search(node.type):
        return None
    if node.type in _BODY_SPECIFIERS and node.child_by_field_name("body") is None:
        return None
    named, decl = (
        node.child_by_field_name("name"),
        node.child_by_field_name("declarator"),
    )
    # C-family definitions name themselves through nested declarators.
    while named is None and decl is not None:
        if decl.type.endswith("identifier") or decl.type in _DECLARATOR_NAME_TYPES:
            named = decl
        else:
            nxt = decl.child_by_field_name("declarator") or decl.child_by_field_name(
                "name"
            )
            if nxt is None and decl.type == "parenthesized_declarator":
                nxt = next((c for c in decl.children if c.is_named), None)
            decl = nxt
    if named is None and "impl" in node.type:
        named = node.child_by_field_name("type")
    if named is None and node.type in _SQL_CREATES:
        named = next((c for c in node.children if c.type == "object_reference"), None)
    if named is None or named.text is None:
        return None
    text = named.text.decode("utf-8", "replace").strip()
    if not text or "\n" in text:
        return None
    if node.type == "method_declaration" and (receiver := _go_receiver(node)):
        text = f"{receiver}.{text}"
    return text[:160]


def _binding(node: object) -> str | None:
    """The name a binding such as ``LIMIT = 20`` or ``const Limit = 20`` declares."""
    if not _BINDING.match(node.type):
        return None
    target = (
        node.child_by_field_name("left")
        or node.child_by_field_name("name")
        or node.child_by_field_name("declarator")
    )
    if target is None or not (
        target.type.endswith("identifier") or target.type == "name"
    ):
        return None
    text = target.text.decode("utf-8", "replace") if target.text else ""
    return text if 0 < len(text) <= 80 else None


def _definitions(
    node: object, prefix: tuple[str, ...], local: bool = False
) -> Iterator[tuple[tuple[str, ...], bool]]:
    """Qualified names under *node* with whether each is a definition (vs binding)."""
    stack: list[tuple[object, tuple[str, ...], bool]] = [(node, prefix, local)]
    while stack:
        current, cur_prefix, cur_local = stack.pop()
        if name := _name(current):
            cur_prefix = (*cur_prefix, name)
            yield (cur_prefix, True)
            cur_local = cur_local or bool(_FUNCTION.search(current.type))
        elif not cur_local and (binding := _binding(current)):
            yield ((*cur_prefix, binding), False)
        stack.extend((c, cur_prefix, cur_local) for c in reversed(current.children))


@dataclass(frozen=True)
class _Item:
    node: object
    # Names of the definitions enclosing this node.
    owners: tuple[str, ...]
    # Whether this node is inside a function, where bindings are locals.
    local: bool = False


@dataclass
class _Window:
    items: list[_Item]
    weight: int


@dataclass
class _Frame:
    nodes: list[object]
    index: int
    owners: tuple[str, ...]
    local: bool
    cur_items: list[_Item]
    cur_weight: int


def _windows(root: object, nws: np.ndarray, budget: int) -> list[_Window]:
    def size(node: object) -> int:
        return int(nws[node.end_byte] - nws[node.start_byte])

    root_weight = size(root)
    if root_weight <= budget or not root.children:
        return [_Window([_Item(root, (), False)], root_weight)]

    windows: list[_Window] = []
    stack: list[_Frame] = [_Frame(list(root.children), 0, (), False, [], 0)]

    def emit(items: list[_Item], weight: int) -> None:
        # Merge adjacent windows on size alone, as in CodeCopilot's cAST builder.
        if windows and windows[-1].weight + weight <= budget:
            windows[-1].items.extend(items)
            windows[-1].weight += weight
        else:
            windows.append(_Window(items, weight))

    def flush(frame: _Frame) -> None:
        if frame.cur_items:
            emit(frame.cur_items, frame.cur_weight)
            frame.cur_items, frame.cur_weight = [], 0

    while stack:
        frame = stack[-1]
        if frame.index >= len(frame.nodes):
            flush(frame)
            stack.pop()
            continue
        node = frame.nodes[frame.index]
        frame.index += 1
        weight = size(node)
        if weight > budget:
            flush(frame)
            if node.children:
                name = _name(node)
                inner = (*frame.owners, name) if name else frame.owners
                inside = frame.local or bool(name and _FUNCTION.search(node.type))
                stack.append(_Frame(list(node.children), 0, inner, inside, [], 0))
            else:
                # An oversized leaf stays whole here and is split by lines later.
                emit([_Item(node, frame.owners, frame.local)], weight)
        else:
            if frame.cur_weight + weight > budget:
                flush(frame)
            frame.cur_items.append(_Item(node, frame.owners, frame.local))
            frame.cur_weight += weight
    return windows


def _coalesce_tiny_groups(
    groups: list[tuple[int, int, list[_Window]]], nws: np.ndarray, floor: int
) -> list[tuple[int, int, list[_Window]]]:
    """Fold each region under *floor* visible characters into the next one.

    The last region folds into the previous one instead.
    """
    merged: list[tuple[int, int, list[_Window]]] = []
    pending: tuple[int, list[_Window]] | None = None
    for start, end, held in groups:
        if pending is not None:
            start, held = pending[0], [*pending[1], *held]
            pending = None
        if int(nws[end] - nws[start]) < floor:
            pending = (start, held)
        else:
            merged.append((start, end, held))
    if pending is not None:
        if merged:
            first, _, held = merged.pop()
            merged.append((first, groups[-1][1], [*held, *pending[1]]))
        else:
            merged.append((pending[0], groups[-1][1], pending[1]))
    return merged


def code_regions(text: str, language: str, budget: int) -> list[Region]:
    """Partition *text* into regions of at most about *budget* visible characters."""
    if budget < 1:
        raise ValueError("budget must be positive")
    data = text.encode("utf-8")
    tree = _parser(language).parse(data)
    visible = np.frombuffer(data, dtype=np.uint8)
    nws = np.concatenate([[0], np.cumsum(~np.isin(visible, list(b" \t\n\r\x0b\x0c")))])
    windows = _windows(tree.root_node, nws, budget)
    # Byte offset of each character, to cite regions by character offset.
    widths = np.fromiter(
        (len(char.encode("utf-8")) for char in text), dtype=np.int64, count=len(text)
    )
    byte_of_char = np.concatenate([[0], np.cumsum(widths)])

    # Each window starts a region; one that cannot advance joins the previous.
    raw_groups: list[tuple[int, list[_Window]]] = [(0, [windows[0]])]
    for window in windows[1:]:
        start = window.items[0].node.start_byte
        line = data.rfind(b"\n", 0, start) + 1
        # Start at the line when only indentation precedes the node.
        if not data[line:start].strip():
            start = line
        if start > raw_groups[-1][0]:
            raw_groups.append((start, [window]))
        else:
            raw_groups[-1][1].append(window)

    ends = [start for start, _ in raw_groups[1:]] + [len(data)]
    groups = _coalesce_tiny_groups(
        [
            (start, end, held)
            for (start, held), end in zip(raw_groups, ends, strict=True)
        ],
        nws,
        min(_MIN_REGION_VISIBLE, budget // 8),
    )

    regions: list[Region] = []
    for start, end, held in groups:
        names: list[tuple[str, ...]] = []
        outer: list[tuple[str, ...]] = []
        owners: list[str] = []
        for item in (it for w in held for it in w.items):
            if item.owners:
                owners.append(".".join(item.owners))
            found = list(_definitions(item.node, item.owners, item.local))
            names.extend(n for n, _ in found)
            # The region is about a definition, not a constant beside it.
            defined = [n for n, is_def in found if is_def]
            depth = min((len(n) for n in defined), default=0)
            outer.extend(n for n in defined if len(n) == depth)
        symbol = (
            ".".join(outer[0]) if len(outer) == 1 else (owners[0] if owners else None)
        )
        qualified = ([symbol] if symbol else []) + owners + [".".join(n) for n in names]
        regions.append(
            Region(
                start=int(np.searchsorted(byte_of_char, start)),
                end=int(np.searchsorted(byte_of_char, end)),
                symbol=symbol,
                symbols=tuple(dict.fromkeys(qualified))[:_MAX_SYMBOLS],
            )
        )
    return regions
