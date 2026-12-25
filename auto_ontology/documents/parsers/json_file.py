# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""JSON that is a document: a config, an API response, a small export.

An object is a section, named by its path. Its plain values are ``key: value``
lines, so a chunk keeps the names that give the values meaning, and an array of
like objects is a table.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_ontology.documents.errors import InvalidFileError
from auto_ontology.documents.model import (
    Element,
    ElementKind,
    FileType,
    Locator,
    ParsedDocument,
)
from auto_ontology.documents.parsers.text import markdown_table

__all__ = ["JsonParser", "load_json"]

_MAX_DEPTH = 64
_MAX_VALUES = 500_000
_MAX_STRING_CHARS = 1_000_000

_TOO_DEEP = "The JSON is nested too deeply to read."

_PLAIN_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")


class _NotANumber(ValueError):
    pass


class _Literal(str):
    """A number as the file spells it, which a float would round."""


def load_json(raw: bytes) -> Any:
    """*raw* parsed, or :class:`InvalidFileError` saying what is wrong with it."""
    return _load(raw, _finite)


def _load(raw: bytes, parse_float: Callable[[str], Any]) -> Any:
    try:
        return json.loads(
            raw.decode("utf-8-sig"),
            parse_float=parse_float,
            parse_constant=_refuse_constant,
        )
    except UnicodeDecodeError as exc:
        raise InvalidFileError("The file is not UTF-8 text.") from exc
    except json.JSONDecodeError as exc:
        raise InvalidFileError(
            f"The file is not valid JSON: {exc.msg} "
            f"(line {exc.lineno}, column {exc.colno})."
        ) from exc
    except _NotANumber as exc:
        raise InvalidFileError(f"The file is not valid JSON: {exc}.") from exc
    except RecursionError as exc:
        raise InvalidFileError(_TOO_DEEP) from exc
    except ValueError as exc:
        # Also raised by Python, for an integer of thousands of digits.
        raise InvalidFileError("The JSON holds a number too large to read.") from exc


def _finite(literal: str) -> float:
    number = float(literal)
    if math.isinf(number):
        raise ValueError("out of range")
    return number


def _literal(literal: str) -> _Literal:
    _finite(literal)
    return _Literal(literal)


def _refuse_constant(name: str) -> Any:
    raise _NotANumber(f"{name} is not a JSON value")


class JsonParser:
    """Reads any JSON value as sections, lines and record tables."""

    def __init__(self, file_type: FileType) -> None:
        self._file_type = file_type

    def parse(self, path: Path) -> ParsedDocument:
        payload = _load(path.read_bytes(), _literal)
        _check_size(payload)
        elements: list[Element] = []
        _read(payload, "$", (), elements)
        return ParsedDocument(
            file_type=self._file_type,
            elements=tuple(elements),
            parser="json",
            parser_version="1",
        )


def _check_size(payload: Any) -> None:
    """Refuse what the walk could not finish. Iterative, as depth is unchecked."""
    values = 0
    level = [payload]
    depth = 0
    while level:
        depth += 1
        if depth > _MAX_DEPTH:
            raise InvalidFileError(_TOO_DEEP)
        values += len(level)
        if values > _MAX_VALUES:
            raise InvalidFileError(
                "The JSON holds too many values to index. Record data belongs in "
                "a tabular connector."
            )
        below: list[Any] = []
        for value in level:
            if isinstance(value, dict):
                _check_strings(value)
                below.extend(value.values())
            elif isinstance(value, list):
                below.extend(value)
            else:
                _check_strings([value])
        level = below


def _check_strings(values: Any) -> None:
    if any(isinstance(v, str) and len(v) > _MAX_STRING_CHARS for v in values):
        raise InvalidFileError("The JSON holds a text value too long to index.")


def _read(
    value: Any, path: str, section: tuple[str, ...], elements: list[Element]
) -> None:
    """Append *value*'s elements: its own lines, then what is nested in it."""

    def add(kind: ElementKind, text: str) -> None:
        locator = Locator(section_path=section, json_path=path)
        elements.append(Element(kind, text, locator))

    if _is_records(value):
        add(ElementKind.TABLE, _record_table(value))
        return
    if (line := _line(value)) is not None:
        if line:
            add(ElementKind.PARAGRAPH, line)
        return

    if isinstance(value, dict):
        members = [
            (_clean(key), _member_path(path, key), v) for key, v in value.items()
        ]
    else:
        members = [(f"[{i}]", f"{path}[{i}]", v) for i, v in enumerate(value)]
    lines: list[str] = []
    nested: list[tuple[str, str, Any]] = []
    for name, member_path, member in members:
        if (line := _line(member)) is None:
            nested.append((name, member_path, member))
        else:
            lines.append(f"{name}: {line}")
    if lines:
        add(ElementKind.PARAGRAPH, "\n".join(lines))
    for name, member_path, member in nested:
        _read(member, member_path, (*section, name), elements)


def _line(value: Any) -> str | None:
    """*value* on one line, or ``None`` when it has a structure of its own."""
    if isinstance(value, dict):
        return None if value else "{}"
    if isinstance(value, list):
        if not value:
            return "[]"
        if any(isinstance(item, (dict, list)) for item in value):
            return None
        return ", ".join(map(_scalar, value))
    return _scalar(value)


def _scalar(value: Any) -> str:
    return _clean(value) if isinstance(value, str) else json.dumps(value)


def _is_records(value: Any) -> bool:
    """Whether *value* is several objects sharing most of their keys."""
    if (
        not isinstance(value, list)
        or len(value) < 2
        or not all(isinstance(item, dict) for item in value)
    ):
        return False
    columns = {key for item in value for key in item}
    filled = sum(map(len, value))
    return bool(columns) and filled * 2 > len(columns) * len(value)


def _record_table(records: list[dict[str, Any]]) -> str:
    columns = list(dict.fromkeys(key for record in records for key in record))
    rows = [[_clean(column) for column in columns]]
    for record in records:
        rows.append([_cell(record[c]) if c in record else "" for c in columns])
    return markdown_table(rows)


def _cell(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return _clean(_compact(value))
    return _scalar(value)


def _compact(value: Any) -> str:
    """*value* as JSON on one line, its numbers as the file spells them."""
    if isinstance(value, dict):
        members = (f"{_compact(key)}:{_compact(v)}" for key, v in value.items())
        return f"{{{','.join(members)}}}"
    if isinstance(value, list):
        return f"[{','.join(map(_compact, value))}]"
    if isinstance(value, _Literal):
        return value
    return json.dumps(value, ensure_ascii=False)


def _member_path(path: str, key: str) -> str:
    if _PLAIN_KEY.fullmatch(key):
        return f"{path}.{key}"
    return f"{path}[{_clean(json.dumps(key, ensure_ascii=False))}]"


def _clean(text: str) -> str:
    # JSON can escape a NUL or half a surrogate pair; Postgres stores neither.
    return text.replace("\0", "").encode("utf-8", "replace").decode("utf-8")
