# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.documents.errors import InvalidFileError
from auto_ontology.documents.model import Element, FileType
from auto_ontology.documents.parsers import create_parser, json_file
from auto_ontology.documents.parsers.json_file import load_json


@pytest.fixture
def read(tmp_path: Path):
    def parse(payload: Any) -> tuple[Element, ...]:
        path = tmp_path / "upload"
        path.write_text(json.dumps(payload))
        return create_parser(FileType.JSON).parse(path).elements

    return parse


def _outline(elements: tuple[Element, ...]) -> list[tuple[str | None, str]]:
    return [(e.locator.json_path, e.text) for e in elements]


def test_an_object_is_a_section_of_key_value_lines(read) -> None:
    elements = read(
        {
            "name": "acme",
            "policy": {
                "retention": {
                    "period_days": 90,
                    "applies_to": ["invoices", "receipts"],
                    "strict": True,
                    "until": None,
                }
            },
            "tags": [],
        }
    )
    assert _outline(elements) == [
        ("$", "name: acme\ntags: []"),
        (
            "$.policy.retention",
            "period_days: 90\napplies_to: invoices, receipts\nstrict: true\n"
            "until: null",
        ),
    ]
    assert elements[1].locator.section_path == ("policy", "retention")


def test_records_are_a_table(read) -> None:
    (table,) = read(
        {
            "orders": [
                {"id": 1, "who": {"name": "A|b"}},
                {"id": 2, "who": 3, "note": "x"},
            ]
        }
    )
    assert table.kind.value == "table"
    assert table.locator.json_path == "$.orders"
    assert table.text == (
        "| id | who | note |\n| --- | --- | --- |\n"
        '| 1 | {"name":"A\\|b"} |  |\n| 2 | 3 | x |'
    )


def test_unlike_objects_are_sections_of_their_own(read) -> None:
    elements = read([{"a": 1}, {"b": {"c d": {"e": 2}}}, "x"])
    assert _outline(elements) == [
        ("$", "[2]: x"),
        ("$[0]", "a: 1"),
        ('$[1].b["c d"]', "e: 2"),
    ]


@pytest.mark.parametrize(
    ("payload", "text"), [(5, "5"), ("x", "x"), ([1, "a"], "1, a"), ({}, "{}")]
)
def test_a_bare_value_is_read(read, payload: Any, text: str) -> None:
    assert _outline(read(payload)) == [("$", text)]


def test_numbers_are_kept_as_written(tmp_path: Path) -> None:
    path = tmp_path / "upload"
    path.write_text(
        '{"a": 12345678901234567890.123456789, "b": [{"c": {"d": [1.50, "x"]}}, '
        '{"c": 2.0}]}'
    )
    elements = create_parser(FileType.JSON).parse(path).elements
    assert _outline(elements) == [
        ("$", "a: 12345678901234567890.123456789"),
        ("$.b", '| c |\n| --- |\n| {"d":[1.50,"x"]} |\n| 2.0 |'),
    ]
    path.write_text("[1e999]")
    with pytest.raises(InvalidFileError, match="number"):
        create_parser(FileType.JSON).parse(path)


def test_text_that_cannot_be_stored_is_cleaned(read) -> None:
    (element,) = read({"a\0": "b\0\ud800"})
    assert element.text == "a: b?"


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b'{"a": 1,\n "b" 2}', r"line 2, column 6"),
        (b"[NaN]", "NaN"),
        (b"[-Infinity]", "Infinity"),
        (b'"caf\xe9"', "UTF-8"),
        (b"[" * 200_000, "deep"),
        (b"9" * 5000, "number"),
        (b"[1e999]", "number"),
        (b"[-1e999]", "number"),
        (b"", "line 1"),
    ],
)
def test_broken_json_is_refused_with_the_reason(raw: bytes, message: str) -> None:
    with pytest.raises(InvalidFileError, match=message):
        load_json(raw)


def test_a_byte_order_mark_is_allowed() -> None:
    assert load_json(b"\xef\xbb\xbf[1]") == [1]


def test_caps(read, monkeypatch) -> None:
    deep: Any = 1
    for _ in range(100):
        deep = [deep]
    with pytest.raises(InvalidFileError, match="deep"):
        read(deep)
    monkeypatch.setattr(json_file, "_MAX_VALUES", 10)
    with pytest.raises(InvalidFileError, match="tabular connector"):
        read(list(range(20)))
    monkeypatch.setattr(json_file, "_MAX_STRING_CHARS", 5)
    for payload in ({"a": "x" * 6}, {"x" * 6: "a"}):
        with pytest.raises(InvalidFileError, match="too long"):
            read(payload)
