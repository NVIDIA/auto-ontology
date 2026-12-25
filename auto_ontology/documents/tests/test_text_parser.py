# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from auto_ontology.documents.errors import InvalidFileError
from auto_ontology.documents.model import Element, ElementKind, FileType
from auto_ontology.documents.parsers import create_parser
from auto_ontology.documents.parsers.text import markdown_table


@pytest.fixture
def read(tmp_path: Path):
    def parse(text: str, file_type: FileType = FileType.MD) -> tuple[Element, ...]:
        path = tmp_path / "upload"
        path.write_bytes(text.encode())
        return create_parser(file_type).parse(path).elements

    return parse


def _outline(elements: tuple[Element, ...]) -> list[tuple[str, str, tuple[str, ...]]]:
    return [(e.kind.value, e.text, e.locator.section_path) for e in elements]


def test_plain_text_is_split_at_blank_lines(read) -> None:
    elements = read("\ufeffone\r\ntwo\r\n\r\n# three\n", FileType.TXT)
    assert elements == (
        Element(ElementKind.PARAGRAPH, "one\ntwo"),
        Element(ElementKind.PARAGRAPH, "# three"),
    )


def test_text_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "upload"
    path.write_bytes(b"caf\xe9")
    with pytest.raises(InvalidFileError):
        create_parser(FileType.TXT).parse(path)


def test_headings_carry_the_section_path(read) -> None:
    elements = read(
        "intro\n# Plan\none\n## Budget ##\ntwo\n### C#\nthree\n## Risks\nfour"
    )
    assert _outline(elements) == [
        ("paragraph", "intro", ()),
        ("heading", "Plan", ("Plan",)),
        ("paragraph", "one", ("Plan",)),
        ("heading", "Budget", ("Plan", "Budget")),
        ("paragraph", "two", ("Plan", "Budget")),
        ("heading", "C#", ("Plan", "Budget", "C#")),
        ("paragraph", "three", ("Plan", "Budget", "C#")),
        ("heading", "Risks", ("Plan", "Risks")),
        ("paragraph", "four", ("Plan", "Risks")),
    ]
    assert [e.level for e in elements if e.level] == [1, 2, 3, 2]


def test_underlined_headings_are_read_and_dividers_are_not(read) -> None:
    elements = read("Plan\n====\nBudget\n---\n- item\n---\n#hashtag\n\n---\nend")
    assert _outline(elements) == [
        ("heading", "Plan", ("Plan",)),
        ("heading", "Budget", ("Plan", "Budget")),
        ("paragraph", "- item", ("Plan", "Budget")),
        ("paragraph", "#hashtag", ("Plan", "Budget")),
        ("paragraph", "end", ("Plan", "Budget")),
    ]


def test_front_matter_is_not_a_heading(read) -> None:
    elements = read("---\ntitle: Plan\n---\n# Plan")
    assert _outline(elements) == [
        ("paragraph", "---\ntitle: Plan\n---", ()),
        ("heading", "Plan", ("Plan",)),
    ]


def test_a_code_block_stays_whole(read) -> None:
    code = "```sh\n# not a heading\n\n~~~\na | b\n--- | ---\n```"
    elements = read(f"Run:\n{code}\nafter\n```inline``` text\n# Next")
    assert _outline(elements) == [
        ("paragraph", f"Run:\n{code}", ()),
        ("paragraph", "after\n```inline``` text", ()),
        ("heading", "Next", ("Next",)),
    ]


def test_a_table_is_its_own_element(read) -> None:
    table = "| a | b |\n|:--|--:|\n| 1 | 2 |"
    elements = read(f"Costs:\n{table}\nend\n\na | b\nno rule")
    assert _outline(elements) == [
        ("paragraph", "Costs:", ()),
        ("table", table, ()),
        ("paragraph", "end", ()),
        ("paragraph", "a | b\nno rule", ()),
    ]


def test_the_title_is_the_first_heading(tmp_path: Path) -> None:
    path = tmp_path / "upload"
    path.write_text("x\n\n# Plan\n# Other")
    assert create_parser(FileType.MD).parse(path).title == "Plan"


def test_table_cells_cannot_break_the_table() -> None:
    assert markdown_table([["a|b", "c"], ["1\n2", ""]]) == (
        "| a\\|b | c |\n| --- | --- |\n| 1 2 |  |"
    )
