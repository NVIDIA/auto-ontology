# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for looking a question up in the stored values of the tables in scope."""

from typing import Any

import pytest

from auto_ontology.retrieval.text_to_sql import value_index
from auto_ontology.retrieval.text_to_sql.value_index import (
    find_indexed_value_anchors,
)

_TABLES = [{"id": "t-nation", "name": "NATION"}, {"id": "t-region", "name": "REGION"}]


def _row(table: str, column: str, value: str, **extra: Any) -> dict[str, Any]:
    return {
        "table_id": f"t-{table}",
        "table_name": table,
        "column_name": column,
        "value": value,
        **extra,
    }


def _found(anchors: list[dict[str, str]]) -> list[tuple[str, str, str, str]]:
    return [(a["phrase"], a["col"], a["stored_value"], a["kind"]) for a in anchors]


def test_value_named_in_another_case_is_reported_with_its_stored_spelling(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("NATION", "N_NAME", "FRANCE")]

    anchors = find_indexed_value_anchors("How many customers are in France?", _TABLES)

    assert anchors == [
        {
            "phrase": "France",
            "table_id": "t-NATION",
            "tbl": "NATION",
            "col": "N_NAME",
            "stored_value": "FRANCE",
            "kind": "value",
        }
    ]


def test_value_inside_a_longer_word_is_not_a_match(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("REGION", "R_NAME", "ASIA")]

    assert find_indexed_value_anchors("Revenue from Asian suppliers", _TABLES) == []


def test_longer_match_in_a_column_hides_the_shorter_one_inside_it(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    # The search returns the longest value first.
    stored_values["exact"] = [
        _row("CITY", "NAME", "New York"),
        _row("CITY", "NAME", "York"),
        _row("COUNTY", "NAME", "York"),
    ]

    anchors = find_indexed_value_anchors("Stores in New York", [{"id": "t"}])

    assert _found(anchors) == [
        ("New York", "NAME", "New York", "value"),
        ("York", "NAME", "York", "value"),
    ]
    assert [a["tbl"] for a in anchors] == ["CITY", "COUNTY"]


@pytest.mark.parametrize(
    ("question", "value"),
    [
        # Grammar, not filters.
        ("What is the total number of orders?", "Total"),
        ("List all suppliers", "ALL"),
        # A limit or a year as easily as a stored code.
        ("Top 5 customers", "5"),
        # 'IN' is Indiana only where the question writes the code.
        ("How many branches are in Texas?", "IN"),
    ],
)
def test_words_of_the_question_itself_are_not_values(
    stored_values: dict[str, list[dict[str, Any]]], question: str, value: str
) -> None:
    stored_values["exact"] = [_row("T", "C", value)]

    assert find_indexed_value_anchors(question, [{"id": "t"}]) == []


def test_short_code_matches_where_the_question_writes_the_code(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("STATE", "CODE", "IN")]

    anchors = find_indexed_value_anchors("How many branches does IN have?", _TABLES)

    assert _found(anchors) == [("IN", "CODE", "IN", "value")]


def test_near_miss_is_reported_as_a_resemblance(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["similar"] = [_row("REGION", "R_NAME", "AMERICA", score=0.6)]

    anchors = find_indexed_value_anchors("Revenue from American suppliers", _TABLES)

    assert _found(anchors) == [("American", "R_NAME", "AMERICA", "similar")]


def test_value_spelled_out_whole_is_never_reported_as_a_resemblance(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    # The similarity search returns it at 1.0. Here the exact search refused
    # it as the question's own grammar, and that refusal has to stand.
    stored_values["similar"] = [_row("T", "C", "Total", score=1.0)]

    assert find_indexed_value_anchors("What is the total revenue?", _TABLES) == []


def test_resemblance_too_weak_on_the_actual_words_is_dropped(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    # Trigrams put these close; the words themselves are not.
    stored_values["similar"] = [_row("PART", "P_TYPE", "STANDARD", score=0.6)]

    assert find_indexed_value_anchors("Standing orders by nation", _TABLES) == []


def test_column_with_an_exact_match_gets_no_resemblances(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("NATION", "N_NAME", "FRANCE")]
    stored_values["similar"] = [_row("NATION", "N_NAME", "FRANCES", score=0.9)]

    anchors = find_indexed_value_anchors("Customers in France", _TABLES)

    assert _found(anchors) == [("France", "N_NAME", "FRANCE", "value")]


def test_abbreviated_value_is_reported_as_a_resemblance(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    # What a search on the question's words and their prefixes returns.
    stored_values["words"] = [
        _row("PART", "P_CONTAINER", "MED BAG"),
        _row("PART", "P_CONTAINER", "MED BOX"),
        _row("PART", "P_CONTAINER", "JUMBO BOX"),
    ]

    anchors = find_indexed_value_anchors(
        "How many parts come in medium boxes?", _TABLES
    )

    # Only the value whose every word abbreviates the question's, in a row.
    assert _found(anchors) == [("medium boxes", "P_CONTAINER", "MED BOX", "similar")]


@pytest.mark.parametrize(
    ("question", "value"),
    [
        # One stored word covering half of a question word is a coincidence.
        ("Orders shipped last year", "SHIP"),
        ("Which airports are busiest?", "AIR"),
        ("Branches in Texas", "TEX"),
        # Two letters abbreviate anything.
        ("Large boxes", "LG BOX"),
    ],
)
def test_coincidental_prefix_is_not_an_abbreviation(
    stored_values: dict[str, list[dict[str, Any]]], question: str, value: str
) -> None:
    stored_values["words"] = [_row("T", "C", value)]

    assert find_indexed_value_anchors(question, [{"id": "t"}]) == []


def test_short_code_in_another_case_is_offered_as_a_resemblance(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    # Too short to state as a fact in lower case, but worth pointing at.
    stored_values["exact"] = [_row("LINEITEM", "L_SHIPMODE", "AIR")]
    stored_values["words"] = [_row("LINEITEM", "L_SHIPMODE", "AIR")]

    anchors = find_indexed_value_anchors("Orders shipped by air", _TABLES)

    assert _found(anchors) == [("air", "L_SHIPMODE", "AIR", "similar")]


def test_question_word_inside_a_longer_value_is_reported_as_contained(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["words"] = [_row("ORDERS", "O_ORDERPRIORITY", "1-URGENT")]

    anchors = find_indexed_value_anchors("How many urgent orders are open?", _TABLES)

    assert _found(anchors) == [("urgent", "O_ORDERPRIORITY", "1-URGENT", "contains")]


def test_each_column_offers_the_value_sharing_most_words_with_the_question(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    # Most shared words first, as the search returns them.
    stored_values["words"] = [
        _row("SERIES", "NAME", "30-Year Fixed Rate Mortgage Rate"),
        _row("SERIES", "NAME", "15-Year Fixed Rate Mortgage Rate"),
        _row("SERIES", "MEASURE", "Mortgage Rates"),
    ]

    anchors = find_indexed_value_anchors(
        "Average 30 year fixed mortgage rate in 2023", [{"id": "t"}]
    )

    # The number picks the series; it is not a word searched for on its own.
    assert _found(anchors) == [
        ("mortgage rate", "MEASURE", "Mortgage Rates", "similar"),
        (
            "fixed mortgage rate 30",
            "NAME",
            "30-Year Fixed Rate Mortgage Rate",
            "contains",
        ),
    ]


def test_only_the_columns_sharing_the_most_words_are_reported(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["words"] = [
        _row("BRANCH", "INSTITUTION_NAME", "JPMorgan Chase Bank, National Association"),
        _row("BRANCH", "CITY", "Chevy Chase"),
        _row("BRANCH", "CHARTER", "Savings Bank"),
    ]

    anchors = find_indexed_value_anchors(
        "How many branches does JPMorgan Chase Bank have?", [{"id": "t"}]
    )

    assert _found(anchors) == [
        (
            "jpmorgan chase bank",
            "INSTITUTION_NAME",
            "JPMorgan Chase Bank, National Association",
            "contains",
        )
    ]


def test_weak_exact_match_does_not_hide_a_value_sharing_more_of_the_question(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    name = "JPMorgan Chase Bank, National Association"
    stored_values["exact"] = [_row("BRANCH", "INSTITUTION_NAME", "Bank")]
    stored_values["words"] = [
        _row("BRANCH", "INSTITUTION_NAME", name),
        _row("BRANCH", "INSTITUTION_NAME", "Bank"),
    ]

    anchors = find_indexed_value_anchors(
        "How many branches does JPMorgan Chase Bank have?", [{"id": "t"}]
    )

    assert _found(anchors) == [
        ("Bank", "INSTITUTION_NAME", "Bank", "value"),
        ("jpmorgan chase bank", "INSTITUTION_NAME", name, "contains"),
    ]


def test_word_a_stronger_match_accounts_for_is_not_reported_as_contained(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("NATION", "N_NAME", "FRANCE")]
    stored_values["words"] = [
        _row("NATION", "N_NAME", "FRANCE METRO"),
        _row("SUPPLIER", "S_COMMENT", "france deposits"),
    ]

    anchors = find_indexed_value_anchors("Customers in France", _TABLES)

    assert _found(anchors) == [("France", "N_NAME", "FRANCE", "value")]


def test_column_with_a_resemblance_reports_no_containment(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["words"] = [
        _row("PART", "P_CONTAINER", "MED BOX"),
        _row("PART", "P_CONTAINER", "MEDIUM CRATE"),
    ]

    anchors = find_indexed_value_anchors("Parts in medium boxes", _TABLES)

    assert _found(anchors) == [("medium boxes", "P_CONTAINER", "MED BOX", "similar")]


def test_column_matched_exactly_is_left_out_of_the_word_search(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("NATION", "N_NAME", "FRANCE")]
    stored_values["words"] = [_row("NATION", "N_NAME", "FRANCE METRO")]

    anchors = find_indexed_value_anchors("Customers in France", _TABLES)

    assert _found(anchors) == [("France", "N_NAME", "FRANCE", "value")]


def test_word_search_is_given_the_question_words_and_their_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[list[str]] = []

    def record(
        _table_ids: list[str], words: list[str], prefixes: list[str]
    ) -> list[dict[str, Any]]:
        asked.extend([words, prefixes])
        return []

    monkeypatch.setattr(value_index, "find_column_values_with_words", record)

    find_indexed_value_anchors("How many parts are in 5 medium boxes?", _TABLES)

    # Not the question's grammar, and nothing under three letters. The number
    # ranks values without having prefixes of its own.
    assert asked == [
        ["parts", "medium", "boxes", "5"],
        sorted(
            ["par", "part", "parts"]
            + ["med", "medi", "mediu", "medium"]
            + ["box", "boxe", "boxes"]
        ),
    ]


def test_one_column_reports_a_bounded_number_of_values(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    names = ["FRANCE", "GERMANY", "BRAZIL", "CANADA", "PERU"]
    stored_values["exact"] = [_row("NATION", "N_NAME", name) for name in names]

    anchors = find_indexed_value_anchors(
        "Compare France, Germany, Brazil, Canada and Peru", _TABLES
    )

    assert len(anchors) == value_index._MAX_ANCHORS_PER_COLUMN


def test_nothing_is_searched_without_tables_or_a_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_: Any) -> list[dict[str, Any]]:
        raise AssertionError("searched")

    monkeypatch.setattr(value_index, "find_column_values_in_text", fail)
    monkeypatch.setattr(value_index, "find_column_values_resembling_text", fail)
    monkeypatch.setattr(value_index, "find_column_values_with_words", fail)

    assert find_indexed_value_anchors("Customers in France", []) == []
    assert find_indexed_value_anchors("Customers in France", [{"name": "x"}]) == []
    assert find_indexed_value_anchors("  ", _TABLES) == []


def test_a_value_in_another_script_is_found(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [
        _row("CITY", "NAME", "北京"),
        _row("CITY", "NAME", "München"),
    ]

    anchors = find_indexed_value_anchors(
        "Customers in 北京 and in münchen", [{"id": "t"}]
    )

    assert _found(anchors) == [
        ("münchen", "NAME", "München", "value"),
        ("北京", "NAME", "北京", "value"),
    ]


def test_a_value_spelled_out_in_full_is_told_from_one_sharing_its_word(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    # Longest first, as the search returns them: 'C++' reduced to its word
    # would take the first "C" and hide the value that is just 'C'.
    stored_values["exact"] = [_row("LANG", "NAME", "C++"), _row("LANG", "NAME", "C")]

    both = find_indexed_value_anchors("Compare C and C++ projects", [{"id": "t"}])
    one = find_indexed_value_anchors("Projects written in C", [{"id": "t"}])

    assert _found(both) == [
        ("C++", "NAME", "C++", "value"),
        ("C", "NAME", "C", "value"),
    ]
    assert _found(one) == [("C", "NAME", "C", "value")]


def test_a_value_is_still_found_by_its_words_when_not_spelled_out(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("PART", "P_CONTAINER", "MED-BOX")]

    anchors = find_indexed_value_anchors("Parts shipped in a med box", [{"id": "t"}])

    assert _found(anchors) == [("med box", "P_CONTAINER", "MED-BOX", "value")]


def test_tables_of_one_name_in_two_schemas_are_matched_apart(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    sales = {**_row("CITY", "NAME", "New York"), "table_id": "t-sales-city"}
    archive = {**_row("CITY", "NAME", "York"), "table_id": "t-archive-city"}
    stored_values["exact"] = [sales, archive]

    anchors = find_indexed_value_anchors("Stores in New York", [{"id": "t"}])

    assert [(a["table_id"], a["stored_value"]) for a in anchors] == [
        ("t-sales-city", "New York"),
        ("t-archive-city", "York"),
    ]
