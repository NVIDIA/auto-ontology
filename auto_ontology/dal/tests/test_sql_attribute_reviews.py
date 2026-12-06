# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
from sqlalchemy import literal, select

from auto_ontology.dal.session import store
from auto_ontology.dal.sql_attribute_reviews import _type_family, expression_hash

SAVED = "SELECT COUNT(*) FROM orders WHERE status = 'Active'"


@pytest.mark.parametrize(
    "copy",
    [
        SAVED + ";",
        "  select count(*)\n  from orders\n where status = 'Active' ;\n",
        "SELECT COUNT(*) -- how many\nFROM orders /* live */ WHERE status = 'Active'",
    ],
)
def test_layout_keyword_case_and_comments_do_not_matter(copy: str) -> None:
    assert expression_hash(copy) == expression_hash(SAVED)


@pytest.mark.parametrize(
    "other",
    [
        "SELECT COUNT(*) FROM orders WHERE status = 'active'",
        "SELECT COUNT(*) FROM orders WHERE status = 'Active  '",
        "SELECT COUNT(*) FROM \"Orders\" WHERE status = 'Active'",
        "SELECT COUNT(*) FROM orders WHERE status <> 'Active'",
    ],
)
def test_literals_and_quoted_identifiers_keep_their_meaning(other: str) -> None:
    assert expression_hash(other) != expression_hash(SAVED)


def test_unparseable_sql_still_ignores_layout() -> None:
    saved = "SELECT `x` FROM t"
    assert expression_hash(" SELECT  `x`\nFROM t; ") == expression_hash(saved)
    assert expression_hash("SELECT `y` FROM t") != expression_hash(saved)


def _family(data_type: str) -> str:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_USER not set")
    return store().query_read(select(_type_family(literal(data_type)).label("f")))[0][
        "f"
    ]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("INTEGER", "integer"),
        ("VARCHAR(255)", "varchar"),
        ("decimal(10, 2)", "DECIMAL(12,4)"),
        ("Nullable(String)", "String"),
        ("LowCardinality(Nullable(String))", "String"),
        ("timestamp with time zone", "TIMESTAMP WITH TIME ZONE"),
    ],
)
def test_a_respelled_type_is_not_a_retype(before: str, after: str) -> None:
    assert _family(before) == _family(after)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("INTEGER", "TEXT"),
        ("boolean", "text"),
        ("Array(Int32)", "Array(String)"),
        ("date", "timestamp"),
    ],
)
def test_a_different_base_type_is_a_retype(before: str, after: str) -> None:
    assert _family(before) != _family(after)
