# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Does an answer cite numbers its own rows don't hold? (#252)"""

from __future__ import annotations

import pytest

from auto_ontology.retrieval.text_to_sql.react.answer_numbers import (
    _sql_numbers,
    contradicted_numbers,
    numbers_in,
)

KESTREL = [{"asn_count": 17999, "total_units": 9550743}]
BACKORDERS = [
    {"year": 2013, "customers": 583},
    {"year": 2014, "customers": 612},
    {"year": 2015, "customers": 634},
    {"year": 2016, "customers": 512},
]


def test_the_issue_examples_are_flagged() -> None:
    assert contradicted_numbers("1 ASN with a total of 587 units", KESTREL) == ["587"]
    assert contradicted_numbers(
        "1,872, 2,174, 2,488 and 1,004 customers had backorders in 2013 to 2016",
        BACKORDERS,
    ) == ["1,872", "2,174", "2,488", "1,004"]
    assert contradicted_numbers("200 orders matched", [{"count": 2}]) == ["200"]


@pytest.mark.parametrize(
    "answer",
    [
        "17,999 ASNs and 9,550,743 units",
        "about 9.55M units across 17,999 ASNs",
        "9,550,743.0 units",
        "roughly 9.6 million units",
        "$9.55M of units",
        "17999 ASNs",
    ],
)
def test_restated_values_pass(answer: str) -> None:
    assert contradicted_numbers(answer, KESTREL) == []


def test_an_answer_that_cites_its_rows_and_adds_a_figure_passes() -> None:
    # The narrow rule: one row value is enough. A stale extra is not caught.
    answer = "2014 had 612 customers, up from 1,872 the year before."
    assert contradicted_numbers(answer, BACKORDERS) == []


def test_rounding_and_percent_readings_pass() -> None:
    rows = [{"share": 0.125, "delta": -3.456, "cost": 1234.5}]
    assert contradicted_numbers("Share is 12.5%.", rows) == []
    assert contradicted_numbers("The cost was $1,234.50 or 1.2K.", rows) == []
    assert contradicted_numbers("The delta was -3.46.", rows) == []


def test_sums_counts_and_short_result_differences_follow_from_rows() -> None:
    assert (
        contradicted_numbers("2,341 customers across the four years", BACKORDERS) == []
    )
    assert (
        contradicted_numbers("That is 29 more than the year before", BACKORDERS) == []
    )
    rows = [{"actual": 8, "projected": 20}]
    assert contradicted_numbers("12 below projection, 40% of it", rows) == []


def test_a_difference_across_a_long_result_is_not_derived() -> None:
    # Pairwise differences of 40 rows match nearly any number by accident.
    rows = [{"id": 1000 + i * 7} for i in range(40)]
    assert contradicted_numbers("It rose by 13,337.", rows) == ["13,337"]


# The false positives found in the earlier check (#688) -----------------------


def test_a_cell_over_itself_is_not_a_hundred_percent() -> None:
    rows = [{"region": "N", "sales": 30}]
    assert contradicted_numbers("N is 100% of the company's 4,500 sales", rows) == [
        "100%",
        "4,500",
    ]


def test_the_one_value_that_makes_up_a_column_is_not_a_hundred_percent() -> None:
    # Past a short result there are no pairwise changes: 30 is the whole column.
    rows = [{"region": "N", "sales": 30}] + [
        {"region": f"R{i}", "sales": 0} for i in range(20)
    ]
    assert contradicted_numbers("N is 100% and 5,000 units", rows) == [
        "100%",
        "5,000",
    ]


def test_a_drop_to_zero_in_a_short_result_is_a_hundred_percent_change() -> None:
    rows = [{"region": "N", "sales": 30}, {"region": "S", "sales": 0}]
    assert contradicted_numbers("Sales fell 100%, to 5,000", rows) == []


def test_the_row_count_is_not_a_percentage() -> None:
    rows = [{"name": "A", "total": 50}] * 40
    assert contradicted_numbers("It covers 40% and 9,999 units", rows) == [
        "40%",
        "9,999",
    ]
    # ...but it still supports a plain count.
    assert contradicted_numbers("There are 40 customers and 9,999 units", rows) == []


def test_a_real_share_of_a_column_passes() -> None:
    rows = [{"region": "N", "sales": 30}, {"region": "S", "sales": 70}]
    assert contradicted_numbers("N is 30% and S is 70% of the 5,000 total", rows) == []


def test_a_ratio_of_two_columns_in_a_row_passes() -> None:
    rows = [{"actual": 8, "projected": 20}]
    assert contradicted_numbers("It is 40% of projection", rows) == []


def test_metres_and_ambiguous_scale_letters_have_both_readings() -> None:
    rows = [{"winner": "Ada", "lane": 42, "time": 31.2}]
    question = "Who won the 300 m event?"
    assert contradicted_numbers("Ada won the 300m event.", rows, question) == []
    assert (
        contradicted_numbers("Ada won the 300 metre event in 31.2s", rows, question)
        == []
    )
    readings = numbers_in("a 5 k run")[0].readings
    assert [value for value, _ in readings] == [5000.0, 5.0]


def test_a_sign_in_the_sql_covers_only_a_signed_number() -> None:
    assert _sql_numbers("SELECT x FROM t WHERE balance < -100") == {-100.0}
    assert _sql_numbers("SELECT x FROM t WHERE balance - 100 > 0") == {100.0, 0.0}
    assert _sql_numbers("SELECT x FROM t LIMIT 100") == {100.0}
    assert _sql_numbers("SELECT x FROM t WHERE a BETWEEN -5 AND 5") == {-5.0, 5.0}
    assert _sql_numbers("SELECT a-100, f(1, -2) FROM t") == {100.0, 1.0, -2.0}


def test_numbers_in_the_question_and_sql_are_not_checked() -> None:
    rows = [{"name": "Acme", "revenue": 50}]
    answer = "Of the 7,500 accounts since -100 and 2,500, Acme is the only one."
    assert contradicted_numbers(answer, rows) == ["7,500", "-100", "2,500"]
    question = "Which of the 7,500 accounts is it?"
    sql = "SELECT name FROM accounts WHERE balance < -100 AND score > 2500"
    assert contradicted_numbers(answer, rows, question, sql) == []
    # LIMIT 100 and ``balance - 100`` do not cover a signed -100.
    assert contradicted_numbers(
        "It is -100.", rows, "", "SELECT x FROM t WHERE balance - 100 > 0 LIMIT 100"
    ) == ["-100"]


# Skipped by design ------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "flagged"),
    [
        (
            "In 2024 it was 8,888 units.",
            ["8,888"],
        ),  # the year is skipped, not the figure
        ("Customer ID_4242 and Q3 are tokens, not numbers 8,888", ["8,888"]),
        ("See WWI-321-A, #587 and table1", []),
        ("1st, 2nd and 3rd place, top 20", []),
        ("On March 31, 2025 there were 8,888", ["8,888"]),
        ("At 10:30 there were 8,888", ["8,888"]),
        ("`SELECT 8888` returned 8,888", ["8,888"]),
    ],
)
def test_dates_identifiers_ordinals_code_and_rank_words_are_not_cited(
    answer: str, flagged: list[str]
) -> None:
    assert contradicted_numbers(answer, [{"x": 5000}]) == flagged


def test_small_integers_and_years_alone_never_flag() -> None:
    rows = [{"name": "Acme", "revenue": 5000}]
    assert contradicted_numbers("The top 3 of 5 in 2024 are listed.", rows) == []


def test_text_cells_and_dates_are_row_values() -> None:
    rows = [{"period": "Q3 2025", "start": "2025-07-01", "total": 5000}]
    assert contradicted_numbers("It totals 5,000 for the period", rows) == []
    rows = [{"label": "Order 4,812 shipped", "total": 5000}]
    assert contradicted_numbers("4,812 shipped, plus 7,654", rows) == []


def test_results_without_numbers_are_not_checked() -> None:
    assert contradicted_numbers("It was 8,888.", []) == []
    assert contradicted_numbers("It was 8,888.", [{"actual": None}]) == []
    assert contradicted_numbers("It was 8,888.", [{"name": "Acme"}]) == []


def test_an_answer_that_cites_a_zero_row_value_passes() -> None:
    rows = [{"name": "Acme", "refunds": 0, "revenue": 5000}]
    assert contradicted_numbers("Acme had 0 refunds, 8,888 in all", rows) == []


def test_repeated_contradicted_numbers_are_listed_in_order() -> None:
    assert contradicted_numbers("999, then 999 again", [{"x": 5000}]) == ["999", "999"]


# A figure carried over from the assumptions (seen on Wide World Importers) ------

BACKORDER_ASSUMPTIONS = (
    "Counted by a non-null backorderorderid. Counting by the "
    "isundersupplybackordered flag would give higher numbers "
    "(625, 640, 657 and 663)."
)
BACKORDER_ANSWER = (
    "Customers with a backorder: 583 in 2013, 612 in 2014, 634 in 2015 and 512 "
    "in 2016. By the flag it would be 625, 640, 657 and 663."
)


def test_a_figure_from_the_assumptions_is_caught_beside_cited_rows() -> None:
    # Without the assumptions this passes: it cites 583, so it is not a stray.
    assert contradicted_numbers(BACKORDER_ANSWER, BACKORDERS) == []
    assert contradicted_numbers(
        BACKORDER_ANSWER, BACKORDERS, unverified=BACKORDER_ASSUMPTIONS
    ) == ["625", "640", "657", "663"]


def test_a_figure_from_the_assumptions_that_the_rows_back_passes() -> None:
    assumptions = "Customers are counted once per year, 583 in 2013 for example."
    answer = "583 customers had a backorder in 2013."
    assert contradicted_numbers(answer, BACKORDERS, unverified=assumptions) == []


def test_assumptions_do_not_flag_a_row_free_answer_or_other_figures() -> None:
    assert contradicted_numbers("612 in 2014", BACKORDERS, unverified="n/a") == []
    assert contradicted_numbers("Done.", BACKORDERS, unverified="1,234") == []


def test_a_figure_from_the_assumptions_is_caught_when_rows_hold_no_numbers() -> None:
    rows = [{"name": "Acme"}]
    assert contradicted_numbers(
        "Acme, with 9,876 units", rows, unverified="earlier we saw 9,876 units"
    ) == ["9,876"]


_REVIEW = [("q3-review.html", "The catalogue closed the quarter at 1,000 films.")]


@pytest.mark.parametrize(
    "answer",
    [
        "The database contains 1,000 films.",
        "There are 1,000 films.",
        "The database contains 1,000 films, as the Q3 review says.",
        "The Q3 review covers this. There are 1,000 films in the database.",
        "The database contains 1,000 films per the Q3 review.",
        "The database's 1,000 films match the Q3 review.",
    ],
)
def test_a_document_figure_given_as_the_data_is_flagged(answer: str) -> None:
    rows = [{"film_count": 634}]

    assert contradicted_numbers(answer, rows, documents=_REVIEW) == ["1,000"]


@pytest.mark.parametrize(
    "answer",
    [
        "There are 634 films. The Q3 review says 1,000.",
        "The Q3 review says the catalogue closed at 1,000 films.",
        "The document's 1,000 films differ from the data.",
        "q3-review.html looks back at the quarter, which closed at 1,000 films.",
    ],
)
def test_a_document_figure_given_as_the_documents_passes(answer: str) -> None:
    rows = [{"film_count": 634}]

    assert contradicted_numbers(answer, rows, documents=_REVIEW) == []


def test_a_figure_no_document_states_is_flagged_beside_one() -> None:
    answer = "The Q3 review says 1,200 films."

    assert contradicted_numbers(answer, [{"film_count": 634}], documents=_REVIEW) == [
        "1,200"
    ]


def test_a_stale_figure_a_document_also_states_is_still_caught() -> None:
    rows = [{"film_count": 634}]
    drafted = "The database has 1,000 films."

    assert contradicted_numbers(
        "There are 634 films, or 1,000 rows.",
        rows,
        unverified=drafted,
        documents=_REVIEW,
    ) == ["1,000"]
    assert not contradicted_numbers(
        "There are 634 films. The Q3 review says 1,000.",
        rows,
        unverified=drafted,
        documents=_REVIEW,
    )


@pytest.mark.parametrize(
    "after", ["That 1,000 is older.", "It also says 40 films were sold, of 1,000."]
)
def test_a_figure_of_a_document_named_before_is_not_stale(after: str) -> None:
    assert not contradicted_numbers(
        f"There are 634 films. The Q3 review differs. {after}",
        [{"film_count": 634}],
        unverified="The review says 1,000 films, 40 sold.",
        documents=[(_REVIEW[0][0], f"{_REVIEW[0][1]} 40 were sold.")],
    )


def test_quoting_a_document_does_not_excuse_the_same_figure_given_as_the_data() -> None:
    answer = (
        "There are 634 films. The Q3 review says 1,000. "
        "The database contains 1,000 films."
    )

    assert contradicted_numbers(
        answer,
        [{"film_count": 634}],
        unverified="The database has 1,000 films.",
        documents=_REVIEW,
    ) == ["1,000"]
