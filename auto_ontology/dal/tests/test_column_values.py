# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``store_column_values`` and the two searches over what it stores."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import delete, select  # noqa: E402

from auto_ontology.dal import column_values as cv  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM catalog_column_value LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


def _add(table, **values) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


class World:
    """A database with a NATION and a REGION table, removed after the test."""

    def __init__(self) -> None:
        self.db = _add(s.catalog_database, name=f"cv-{uuid.uuid4().hex[:10]}")
        schema = _add(s.catalog_schema, database_id=self.db, name="public")
        self.nation = _add(s.catalog_table, schema_id=schema, name="NATION")
        self.region = _add(s.catalog_table, schema_id=schema, name="REGION")
        self.n_name = _add(s.catalog_column, table_id=self.nation, name="N_NAME")
        self.n_comment = _add(s.catalog_column, table_id=self.nation, name="N_COMMENT")
        self.r_name = _add(s.catalog_column, table_id=self.region, name="R_NAME")

    def values(self, column_id: str) -> list[str]:
        rows = store().query_read(
            select(s.catalog_column_value.c.value)
            .where(s.catalog_column_value.c.column_id == column_id)
            .order_by(s.catalog_column_value.c.value)
        )
        return [row["value"] for row in rows]


@pytest.fixture
def world() -> Iterator[World]:
    created = World()
    try:
        yield created
    finally:
        store().query_write(
            delete(s.catalog_database).where(s.catalog_database.c.id == created.db)
        )


def _matches(rows: list[dict]) -> list[tuple[str, str, str]]:
    return [(r["table_name"], r["column_name"], r["value"]) for r in rows]


def test_values_are_stored_once_per_column(world: World) -> None:
    written = cv.store_column_values(
        world.nation,
        {"N_NAME": ["FRANCE", "GERMANY", "FRANCE"], "NO_SUCH_COLUMN": ["x"]},
    )

    assert written == 2
    assert world.values(world.n_name) == ["FRANCE", "GERMANY"]


def test_storing_again_replaces_the_whole_table(world: World) -> None:
    cv.store_column_values(world.nation, {"N_NAME": ["FRANCE"], "N_COMMENT": ["old"]})
    cv.store_column_values(world.region, {"R_NAME": ["ASIA"]})

    cv.store_column_values(world.nation, {"N_NAME": ["PERU"]})

    assert world.values(world.n_name) == ["PERU"]
    # A column left out of the new values keeps nothing from the old ones.
    assert world.values(world.n_comment) == []
    assert world.values(world.r_name) == ["ASIA"]

    cv.store_column_values(world.nation, {})
    assert world.values(world.n_name) == []


def test_values_go_when_their_column_does(world: World) -> None:
    cv.store_column_values(world.nation, {"N_NAME": ["FRANCE"]})

    store().query_write(
        delete(s.catalog_table).where(s.catalog_table.c.id == world.nation)
    )

    assert world.values(world.n_name) == []


def test_search_finds_values_the_text_contains_in_any_case(world: World) -> None:
    cv.store_column_values(world.nation, {"N_NAME": ["FRANCE", "GERMANY", "PERU"]})
    cv.store_column_values(world.region, {"R_NAME": ["EUROPE", "ASIA"]})

    rows = cv.find_column_values_in_text(
        [world.nation, world.region], "Customers in France and Germany, in Europe"
    )

    assert sorted(_matches(rows)) == [
        ("NATION", "N_NAME", "FRANCE"),
        ("NATION", "N_NAME", "GERMANY"),
        ("REGION", "R_NAME", "EUROPE"),
    ]


def test_search_is_scoped_to_the_tables_given(world: World) -> None:
    cv.store_column_values(world.nation, {"N_NAME": ["FRANCE"]})
    cv.store_column_values(world.region, {"R_NAME": ["EUROPE"]})

    rows = cv.find_column_values_in_text([world.region], "France is in Europe")

    assert _matches(rows) == [("REGION", "R_NAME", "EUROPE")]
    assert cv.find_column_values_in_text([], "France is in Europe") == []
    assert cv.find_column_values_in_text([world.region], "   ") == []


def test_search_returns_the_longest_value_first(world: World) -> None:
    cv.store_column_values(world.nation, {"N_NAME": ["YORK", "NEW YORK"]})

    rows = cv.find_column_values_in_text([world.nation], "Stores in New York")

    assert [row["value"] for row in rows] == ["NEW YORK", "YORK"]


def test_resemblance_finds_a_plural_and_a_derived_form(world: World) -> None:
    cv.store_column_values(world.nation, {"N_NAME": ["AIRPORT", "ASIA", "ZEBRA"]})

    rows = cv.find_column_values_resembling_text(
        [world.nation], "Which airports do Asian carriers use?", 0.55
    )

    # ZEBRA is nothing like any word here.
    assert sorted(_matches(rows)) == [
        ("NATION", "N_NAME", "AIRPORT"),
        ("NATION", "N_NAME", "ASIA"),
    ]
    assert all(row["score"] >= 0.55 for row in rows)
    assert [row["score"] for row in rows] == sorted(
        (row["score"] for row in rows), reverse=True
    )


def test_word_search_matches_whole_words_only(world: World) -> None:
    cv.store_column_values(
        world.nation, {"N_NAME": ["MED BOX", "1-BOX", "BOXES", "JUMBO BOX OF PARTS"]}
    )

    rows = cv.find_column_values_with_words([world.nation], ["Box", "no-word", ""], [])

    # Shortest first; 'BOXES' holds the letters but not the word.
    assert [row["value"] for row in rows] == ["1-BOX", "MED BOX", "JUMBO BOX OF PARTS"]
    assert cv.find_column_values_with_words([world.nation], [], []) == []
    assert cv.find_column_values_with_words([], ["box"], []) == []


def test_word_search_puts_values_sharing_the_most_words_first(world: World) -> None:
    cv.store_column_values(
        world.nation,
        {
            "N_NAME": [
                "Rate",
                "15-Year Fixed Rate Mortgage Rate",
                "30-Year Fixed Rate Mortgage Rate",
                "MED BOX",
            ]
        },
    )

    rows = cv.find_column_values_with_words(
        [world.nation], ["fixed", "mortgage", "rate", "30"], ["med"]
    )

    # A prefix finds a value but does not rank it.
    assert [row["value"] for row in rows] == [
        "30-Year Fixed Rate Mortgage Rate",
        "15-Year Fixed Rate Mortgage Rate",
        "Rate",
        "MED BOX",
    ]


def _tag_pii(column_id: str) -> None:
    from auto_ontology.dal.tags import (
        PII_TAG_NAME,
        TARGET_COLUMN,
        attach_tag,
        get_or_create_tag,
    )

    tag = get_or_create_tag(name=PII_TAG_NAME)
    attach_tag(tag_id=str(tag["id"]), kind=TARGET_COLUMN, item_id=column_id)


def test_search_skips_a_pii_column_even_with_values_left_over(world: World) -> None:
    cv.store_column_values(world.nation, {"N_NAME": ["FRANCE"], "N_COMMENT": ["x"]})
    cv.store_column_values(world.region, {"R_NAME": ["FRANCE"]})
    # Tagged without the clearing pass, as a row written before the tag would be.
    _tag_pii(world.n_name)

    tables = [world.nation, world.region]
    assert _matches(cv.find_column_values_in_text(tables, "sales in France")) == [
        ("REGION", "R_NAME", "FRANCE")
    ]
    assert [
        r["column_name"]
        for r in cv.find_column_values_resembling_text(tables, "France", 0.5)
    ] == ["R_NAME"]
    assert [
        r["column_name"]
        for r in cv.find_column_values_with_words(tables, ["france"], [])
    ] == ["R_NAME"]


def test_tagging_a_column_pii_deletes_its_lookup_values(world: World) -> None:
    from auto_ontology.dal.pii import clear_values_of_pii_columns

    cv.store_column_values(world.nation, {"N_NAME": ["FRANCE"], "N_COMMENT": ["x"]})
    _tag_pii(world.n_name)

    assert clear_values_of_pii_columns([world.n_name, world.n_comment]) == 1

    assert world.values(world.n_name) == []
    assert world.values(world.n_comment) == ["x"]
    # Idempotent: nothing is left to clear the second time.
    assert clear_values_of_pii_columns([world.n_name]) == 0


def test_clearing_a_columns_values_deletes_its_lookup_values(world: World) -> None:
    from auto_ontology.dal.datasources import clear_column_values

    cv.store_column_values(world.nation, {"N_NAME": ["FRANCE"], "N_COMMENT": ["x"]})

    clear_column_values(world.nation, ["N_NAME"])

    assert world.values(world.n_name) == []
    assert world.values(world.n_comment) == ["x"]
