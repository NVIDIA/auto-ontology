# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the stage that describes ColumnAttributes after FK resolution."""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from auto_ontology.semantic import attribute_descriptions as stage

_MODULE = "auto_ontology.semantic.attribute_descriptions"


def _row(table: str, column: str, **extra: object) -> dict:
    return {
        "attribute_id": f"attr:{table}.{column}",
        "attribute_name": column,
        "term_name": table.title(),
        "term_description": "A buyer",
        "table_id": table,
        "table_name": table,
        "table_description": None,
        "column_id": f"col:{table}.{column}",
        "column_name": column,
        "column_description": None,
        "data_type": "integer",
        "sample_values": None,
        "format": None,
        "family_prefix": None,
        **extra,
    }


@pytest.fixture
def dal() -> Iterator[dict[str, MagicMock]]:
    with (
        patch(f"{_MODULE}.fetch_attributes_to_describe") as rows,
        patch(f"{_MODULE}.fetch_semantic_fk_ends", return_value=[]) as ends,
        patch(
            f"{_MODULE}.store_attribute_descriptions",
            side_effect=lambda descriptions, **kwargs: len(descriptions),
        ) as store,
        patch(f"{_MODULE}.describe_columns") as describe,
    ):
        yield {"rows": rows, "ends": ends, "store": store, "describe": describe}


def _prompt(dal: dict[str, MagicMock]) -> str:
    return dal["describe"].call_args.args[1]


def test_nothing_to_describe_asks_nothing(dal) -> None:
    dal["rows"].return_value = []

    assert stage.describe_column_attributes("shop") == 0
    dal["describe"].assert_not_called()


def test_every_fact_reaches_the_prompt(dal) -> None:
    dal["rows"].return_value = [
        _row(
            "customers",
            "id",
            column_description="Customer number",
            sample_values="[1, 2]",
            family_prefix="NEW_",
        ),
        _row(
            "customers",
            "joined",
            data_type="text",
            sample_values='["240101"]',
            format="YYMMDD",
        ),
    ]
    dal["ends"].return_value = [
        {
            "source_column_id": "col:orders.customer_id",
            "source_table_name": "orders",
            "source_column_name": "customer_id",
            "target_attribute_id": "attr:customers.id",
            "target_table_name": "customers",
            "target_column_name": "id",
        }
    ]
    dal["describe"].return_value = {
        "id": "Identifies the customer.",
        "joined": "When the customer signed up, as YYMMDD.",
    }

    assert stage.describe_column_attributes("shop") == 2

    prompt = _prompt(dal)
    assert "Term: Customers — A buyer" in prompt
    assert "Family: NEW_" in prompt
    assert (
        "  - id (integer) — description: Customer number; samples: 1, 2; "
        "referenced by: orders.customer_id"
    ) in prompt
    assert "  - joined (text) — samples: 240101; format: YYMMDD" in prompt
    assert dal["describe"].call_args.args[2] == {"id": "integer", "joined": "text"}
    dal["store"].assert_called_once_with(
        {
            "attr:customers.id": "Identifies the customer.",
            "attr:customers.joined": "When the customer signed up, as YYMMDD.",
        }
    )


@pytest.mark.parametrize(
    ("source", "summary", "expected"),
    [
        (
            "Yield and efficiency rise together. High yield starts at 80 kg per hectare.",
            "Efficiency falls as yield increases.",
            "Yield and efficiency rise together. High yield starts at 80 kg per hectare.",
        ),
        (
            "Pressure below 12 kPa is low. The safe limit is disputed.",
            "Pressure below 12 kPa is safe.",
            "Pressure below 12 kPa is low. The safe limit is disputed.",
        ),
        (None, "High risk above 90 points.", None),
        ("value", "Higher scores mean greater risk.", None),
        ("Yield in kg.", "Yield and cost move in opposite directions.", "Yield in kg."),
        ("Heat output in kW.", "High risk above 90 points.", "Heat output in kW."),
        (
            "Elapsed time in seconds.",
            "Time to finish in seconds.",
            "Time to finish in seconds.",
        ),
    ],
)
def test_a_scale_must_come_from_its_own_column(
    dal: dict[str, MagicMock], source: str | None, summary: str, expected: str | None
) -> None:
    dal["rows"].return_value = [
        _row("measurements", "value", column_description=source)
    ]
    dal["describe"].return_value = {"value": summary}

    stage.describe_column_attributes("plant")

    stored = dal["store"].call_args.args[0]
    assert stored == ({"attr:measurements.value": expected} if expected else {})


@pytest.mark.parametrize(
    ("source", "summary", "expected"),
    [
        pytest.param(
            "Higher scores mean greater risk.",
            "Higher scores mean less risk.",
            "Higher scores mean greater risk.",
            id="recognized-direction-control",
        ),
        pytest.param(
            None,
            "High risk above 90 points.",
            None,
            id="recognized-missing-evidence-control",
        ),
        pytest.param(
            "Risk rises as the score increases.",
            "Risk falls as the score increases.",
            "Risk rises as the score increases.",
            id="direction-paraphrase-contradiction",
        ),
        pytest.param(
            None,
            "Risk rises as the score increases.",
            None,
            id="direction-paraphrase-missing-evidence",
        ),
        pytest.param(
            "High risk means 90 or more points.",
            "Low risk means 90 or more points.",
            "High risk means 90 or more points.",
            id="numeric-comparison-paraphrase-contradiction",
        ),
        pytest.param(
            None,
            "High risk means 90 or more points.",
            None,
            id="numeric-comparison-paraphrase-missing-evidence",
        ),
        pytest.param(
            None,
            "Recorded at two or more locations.",
            "Recorded at two or more locations.",
            id="ordinary-quantity",
        ),
        pytest.param(
            None,
            "The score increases after an update.",
            "The score increases after an update.",
            id="ordinary-update",
        ),
    ],
)
def test_review_scale_guard_paraphrases(
    dal: dict[str, MagicMock],
    source: str | None,
    summary: str,
    expected: str | None,
) -> None:
    """Synthetic fixed replies: equivalent scale claims need the same guard."""
    dal["rows"].return_value = [
        _row("measurements", "value", column_description=source)
    ]
    dal["describe"].return_value = {"value": summary}

    stage.describe_column_attributes("synthetic_review")

    stored = dal["store"].call_args.args[0]
    assert stored == ({"attr:measurements.value": expected} if expected else {})


def test_only_a_documented_scale_gets_an_owner_label(
    dal: dict[str, MagicMock],
) -> None:
    dated = _row(
        "orders", "placed", column_description="Format: YYMMDD.", format="YYMMDD"
    )
    region = _row("orders", "region", column_description="Delivery area.")
    score = _row("orders", "score", column_description="High risk above 90 points.")
    batch = [dated, region, score, _row("orders", "code"), _row("orders", "total")]
    dal["describe"].return_value = {
        "placed": "Dates below 240101 are archived.",
        "region": "High risk above 90 points.",
        "score": "Delivery risk.",
        "code": "The order code. Codes above 90 mean priority.",
        "total": "Total order price.",
    }

    stage._describe_round(
        batch, {}, {r["attribute_id"]: ["items.order"] for r in batch}
    )

    dal["store"].assert_called_once_with(
        {
            "attr:orders.placed": "Format: YYMMDD.",
            "attr:orders.region": "Delivery area.",
            "attr:orders.score": "Scale of orders.score: High risk above 90 points.",
            "attr:orders.total": "Total order price.",
        },
        scale_sources={row["attribute_id"]: row for row in (dated, region, score)},
    )


@pytest.mark.parametrize("included", [True, False])
def test_a_documented_cutoff_keeps_the_value_format_once(
    dal: dict[str, MagicMock], included: bool
) -> None:
    source = "Values below 240101 are legacy order dates."
    dal["rows"].return_value = [
        _row(
            "orders",
            "placed",
            column_description=source + (" Format: YYMMDD." if included else ""),
            format="YYMMDD",
        )
    ]
    dal["describe"].return_value = {"placed": "Order date as YYMMDD."}

    stage.describe_column_attributes("shop")

    written = dal["store"].call_args.args[0]["attr:orders.placed"]
    assert source in written
    assert written.count("YYMMDD") == 1
    assert written.startswith("Format of orders.placed: YYMMDD.")


def test_a_long_scale_cannot_hide_the_actual_format_inside_a_different_one(
    dal: dict[str, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.retrieval.text_to_sql.react import information

    source = "Legacy extracts use YYYYMMDD. Values below 240101 are archived. " * 4
    dal["rows"].return_value = [
        _row("orders", "placed", column_description=source, format="YYMMDD")
    ]
    dal["describe"].return_value = {"placed": "Order date as YYMMDD."}

    stage.describe_column_attributes("shop")

    written = dal["store"].call_args.args[0]["attr:orders.placed"]
    assert written.startswith(
        "Format of orders.placed: YYMMDD. Legacy extracts use YYYYMMDD."
    )
    assert source.strip() in written
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_INFORMATION_DESCRIPTION_CHARS", "200")
    shown = information._attribute_line(
        {"attr_name": "Placed", "attr_description": written}
    )
    assert "Format of orders.placed: YYMMDD. Legacy extracts use YYYYMMDD." in shown


def test_a_reference_out_of_the_column_is_named(dal) -> None:
    dal["rows"].return_value = [_row("employees", "manager_id")]
    dal["ends"].return_value = [
        {
            "source_column_id": "col:employees.manager_id",
            "source_table_name": "employees",
            "source_column_name": "manager_id",
            "target_attribute_id": "attr:employees.id",
            "target_table_name": "employees",
            "target_column_name": "id",
        }
    ]
    dal["describe"].return_value = {}

    stage.describe_column_attributes("hr")

    assert "  - manager_id (integer) — references: employees.id" in _prompt(dal)


def test_identical_descriptions_are_not_repeated(dal) -> None:
    dal["rows"].return_value = [
        _row("customers", "id", table_description="a buyer", column_description="ID"),
        _row("customers", "note", column_description="A BUYER"),
    ]
    dal["describe"].return_value = {}

    stage.describe_column_attributes("shop")

    prompt = _prompt(dal)
    assert "Table: customers\n" in prompt
    assert "  - id (integer)\n" in prompt
    assert prompt.endswith("  - note (integer)")


def test_value_notes_reach_the_prompt_clipped(dal: dict[str, MagicMock]) -> None:
    dal["rows"].return_value = [
        _row(
            "sales",
            "region",
            data_type="text",
            value_notes="codes by country — WE: France; " + "x" * 400,
        )
    ]
    dal["describe"].return_value = {}

    stage.describe_column_attributes("shop")

    line = next(
        line for line in _prompt(dal).splitlines() if line.startswith("  - region")
    )
    assert "notes: codes by country — WE: France; x" in line
    assert line.endswith("…")
    assert len(line) < 260


@pytest.mark.parametrize("complete", [True, False, None])
def test_short_categories_reach_the_prompt_only_in_full_when_verified(
    complete: bool | None,
) -> None:
    values = ["a", "b", "c", "d", "e", "f", "rare"]
    row = _row(
        "items",
        "color",
        data_type="text",
        sample_values=values,
        sample_values_complete=complete,
    )
    prompt = stage._prompt([row], {}, {})
    assert "samples: a, b, c, d, e" in prompt
    assert (", f, rare" in prompt) is (complete is True)


@pytest.mark.parametrize(
    "values",
    [
        [str(i) for i in range(26)],
        [str(i) * 25 for i in range(6)],  # separators put this over budget
        ["a", "b", "c", "d", "e", "x" * 31],
        [1, 2, 3, 4, 5, 6],
    ],
)
def test_complete_profiles_keep_existing_sample_limits_when_not_short_text(
    values: list[str] | list[int],
) -> None:
    row = _row("items", "value", sample_values=values, sample_values_complete=True)
    assert stage._samples(row) == [str(value) for value in values[:5]]


def test_date_columns_show_their_format_not_their_samples(dal) -> None:
    dal["rows"].return_value = [
        _row(
            "orders",
            "placed",
            data_type="date",
            sample_values='["2024-01-01"]',
            format="YYYY-MM-DD",
        )
    ]
    dal["describe"].return_value = {}

    stage.describe_column_attributes("shop")

    assert "  - placed (date) — format: YYYY-MM-DD" in _prompt(dal)


def test_each_table_is_its_own_prompt_and_one_failure_spares_the_rest(dal) -> None:
    dal["rows"].return_value = [_row("customers", "id"), _row("orders", "total")]

    def describe(
        _system: str, _prompt: str, names: dict[str, str], **_: object
    ) -> dict[str, str]:
        if list(names) == ["id"]:
            raise RuntimeError("LLM down")
        return {"total": "What the order cost."}

    dal["describe"].side_effect = describe

    assert stage.describe_column_attributes("shop") == 1
    dal["store"].assert_called_once_with({"attr:orders.total": "What the order cost."})


def test_cancellation_stops_describing(dal) -> None:
    dal["rows"].return_value = [_row("customers", "id")]
    with patch(f"{_MODULE}.is_cancelled", return_value=True):
        assert stage.describe_column_attributes("shop") == 0
    dal["describe"].assert_not_called()


def test_attributes_sharing_a_column_all_get_its_description(
    dal: dict[str, MagicMock],
) -> None:
    first = _row("orders", "id")
    second = {**_row("orders", "id"), "attribute_id": "attr:orders.id.2"}
    dal["rows"].return_value = [first, second]
    dal["describe"].return_value = {"id": "the identifier"}

    assert stage.describe_column_attributes("shop") == 2
    assert dal["store"].call_args.args[0] == {
        "attr:orders.id": "the identifier",
        "attr:orders.id.2": "the identifier",
    }


def test_attributes_with_different_referrers_are_asked_about_separately(
    dal: dict[str, MagicMock],
) -> None:
    first = _row("orders", "id")
    second = {**_row("orders", "id"), "attribute_id": "attr:orders.id.2"}
    dal["rows"].return_value = [first, second]
    dal["ends"].return_value = [
        {
            "source_column_id": "col:lines.order_id",
            "source_table_name": "lines",
            "source_column_name": "order_id",
            "target_attribute_id": "attr:orders.id.2",
            "target_table_name": "orders",
            "target_column_name": "id",
        }
    ]
    dal["describe"].side_effect = [{"id": "plain id"}, {"id": "id lines point at"}]

    assert stage.describe_column_attributes("shop") == 2
    prompts = [c.args[1] for c in dal["describe"].call_args_list]
    assert "referenced by" not in prompts[0]
    assert "referenced by: lines.order_id" in prompts[1]
    stored: dict[str, str] = {}
    for call in dal["store"].call_args_list:
        stored.update(call.args[0])
    assert stored == {
        "attr:orders.id": "plain id",
        "attr:orders.id.2": "id lines point at",
    }


def test_a_shared_column_is_one_line_in_the_prompt(dal: dict[str, MagicMock]) -> None:
    first = _row("orders", "id")
    second = {**_row("orders", "id"), "attribute_id": "attr:orders.id.2"}
    dal["rows"].return_value = [first, second]
    dal["describe"].return_value = {"id": "the identifier"}

    assert stage.describe_column_attributes("shop") == 2
    assert dal["describe"].call_count == 1
    assert _prompt(dal).count("  - id (integer)") == 1


def test_a_cancelled_job_skips_the_re_ask(dal: dict[str, MagicMock]) -> None:
    dal["rows"].return_value = [_row("orders", "id")]
    dal["describe"].return_value = {}

    stage.describe_column_attributes("shop")
    reask = dal["describe"].call_args.kwargs["reask_prompt"]
    assert reask({"id"}) is not None
    with patch(f"{_MODULE}.is_cancelled", return_value=True):
        assert reask({"id"}) is None
