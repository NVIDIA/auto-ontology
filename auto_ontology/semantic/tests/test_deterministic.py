# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for deterministic column mapping."""

from __future__ import annotations

import pytest

from unittest.mock import patch


from auto_ontology.semantic.deterministic import (
    column_attribute_specs,
    describe_columns,
    fill_missing_column_descriptions,
    fk_source_columns,
    fk_target_table_names,
    lacks_description,
    to_term_name,
)
from auto_ontology.semantic.models import ColumnDescriptionResult

_MODULE = "auto_ontology.semantic.deterministic"


def test_description_binding_accepts_only_exact_names_or_prompt_annotations() -> None:
    rows = [
        ("id_other", "not the id"),
        ("id (derived)", "not the id either"),
        ("id (integer)", "alias appears before the exact name"),
        ("id", "the identifier"),
        ("id", "later exact duplicate"),
        ("credits (total)", "  "),
        ("credits (total) (decimal(8,2))", "the credits"),
    ]
    reply = ColumnDescriptionResult.model_validate(
        {"descriptions": [{"column_name": n, "description": d} for n, d in rows]}
    )
    with (
        patch(f"{_MODULE}.get_llm_client"),
        patch(f"{_MODULE}.invoke_with_structured_output", return_value=reply),
    ):
        assert describe_columns(
            "system", "input", {"id": "integer", "credits (total)": "decimal(8,2)"}
        ) == {"id": "the identifier", "credits (total)": "the credits"}


def test_excludes_suggested_fk_columns() -> None:
    columns = [
        {"name": "id", "data_type": "integer"},
        {"name": "vendor_id", "data_type": "integer"},
        {"name": "amount", "data_type": "numeric"},
    ]
    specs = column_attribute_specs(
        columns,
        [],
        suggested_fk_columns={"vendor_id"},
    )
    assert {s.source_column for s in specs} == {"id", "amount"}


def test_excludes_fk_columns() -> None:
    columns = [
        {"name": "id", "data_type": "integer"},
        {"name": "customer_id", "data_type": "integer"},
        {"name": "amount", "data_type": "numeric"},
    ]
    fks = [{"source_column": "customer_id", "target_table": "customers"}]
    specs = column_attribute_specs(columns, fks)
    assert {s.source_column for s in specs} == {"id", "amount"}
    assert fk_source_columns(fks) == {"customer_id"}


def test_a_spec_carries_the_columns_own_description_only() -> None:
    columns = [
        {"name": "id", "data_type": "integer", "description": " Primary key. "},
        {"name": "status", "data_type": "text", "description": "STATUS"},
        {
            "name": "amount",
            "data_type": "numeric",
            "description": "Borrowed from the attribute",
            "own_description": None,
        },
    ]
    specs = {s.source_column: s for s in column_attribute_specs(columns, [])}
    assert specs["id"].column_description == "Primary key."
    assert specs["status"].column_description is None
    assert specs["amount"].column_description is None


@pytest.mark.parametrize(
    ("col", "lacks"),
    [
        ({"name": "amount"}, True),
        ({"name": "amount", "description": "  "}, True),
        ({"name": "order_id", "description": "ORDER_ID"}, True),
        ({"name": "amount", "description": "Total paid"}, False),
        ({"name": "amount", "description": "Total paid", "own_description": ""}, True),
    ],
)
def test_lacks_description(col: dict, lacks: bool) -> None:
    assert lacks_description(col) is lacks


def test_fill_stores_only_undocumented_columns_and_refreshes_them() -> None:
    columns = [
        {"id": "c1", "name": "id", "data_type": "integer", "description": "Key"},
        {"id": "c2", "name": "amount", "data_type": "numeric"},
        {"id": "c3", "name": "note", "data_type": "text", "description": "note"},
    ]
    with (
        patch(
            f"{_MODULE}._generate_column_descriptions",
            return_value={"amount": "Total paid.", "note": "Free-text remark."},
        ) as generate,
        patch(f"{_MODULE}.store_column_descriptions", return_value=["c2"]) as store,
        patch(f"{_MODULE}.refresh_catalog_embeddings") as refresh,
    ):
        written = fill_missing_column_descriptions("t1", columns)

    assert [c["name"] for c in generate.call_args.args[0]] == ["amount", "note"]
    store.assert_called_once_with(
        "t1", {"amount": "Total paid.", "note": "Free-text remark."}
    )
    # Only what the store accepted is reflected back onto the column dicts.
    assert written == ["amount"]
    assert columns[1]["description"] == "Total paid."
    assert columns[2]["description"] == "note"
    refresh.assert_called_once_with(["c2", "t1"])


def test_fill_without_undocumented_columns_calls_nothing() -> None:
    columns = [{"id": "c1", "name": "id", "description": "Key"}]
    with (
        patch(f"{_MODULE}._generate_column_descriptions", return_value={}),
        patch(f"{_MODULE}.store_column_descriptions") as store,
    ):
        assert fill_missing_column_descriptions("t1", columns) == []
    store.assert_not_called()


def test_to_term_name() -> None:
    assert to_term_name("purchase_orders") == "Purchase Orders"
    assert to_term_name("delta_lite_event") == "Delta Lite Event"
    assert to_term_name("gtl_imaging_event") == "Gtl Imaging Event"
    assert to_term_name("gtl_ui_event") == "Gtl Ui Event"
    assert to_term_name("GtlImagingEvent") == "Gtl Imaging Event"
    assert to_term_name("XMLHttpRequest") == "XML Http Request"


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        ("고객", "고객"),
        ("주문_내역", "주문 내역"),
        ("TB_고객", "TB 고객"),
        ("顧客マスタ", "顧客マスタ"),
        ("клиенты", "Клиенты"),
        ("Société_Générale", "Société Générale"),
        # Decomposed accents (as macOS tooling often writes them) stay in the word.
        ("Socie\u0301te\u0301", "Société"),
        # Devanagari vowel signs and virama are marks, not separators.
        ("ग्राहक_सूची", "ग्राहक सूची"),
        # Nothing word-like left: the name itself, never "".
        ("___", "___"),
    ],
)
def test_to_term_name_keeps_words_in_any_script(table: str, expected: str) -> None:
    assert to_term_name(table) == expected


def test_fk_targets_deduped() -> None:
    fks = [
        {"target_table": "customers"},
        {"target_table": "customers"},
        {"target_table": "products"},
    ]
    assert fk_target_table_names(fks) == ["customers", "products"]


def _reply(*rows: tuple[str, str]) -> ColumnDescriptionResult:
    return ColumnDescriptionResult.model_validate(
        {"descriptions": [{"column_name": n, "description": d} for n, d in rows]}
    )


_FIVE = {name: "text" for name in "abcde"}


def test_missing_columns_are_asked_for_once_more(
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = _reply(("a", "A"), ("b", " "), ("C", "wrong case"), ('"d"', "quoted"))
    second = _reply(("b", "B"), ("c", "C"), ("d", "D"))
    prompts: list[str] = []

    with (
        patch(f"{_MODULE}.get_llm_client"),
        patch(
            f"{_MODULE}.invoke_with_structured_output", side_effect=[first, second]
        ) as invoke,
        caplog.at_level("INFO", logger=_MODULE),
    ):
        out = describe_columns(
            "system",
            "all",
            _FIVE,
            reask_prompt=lambda names: (
                prompts.append(",".join(sorted(names))) or "again"
            ),
        )

    assert out == {"a": "A", "b": "B", "c": "C", "d": "D"}
    assert invoke.call_count == 2
    assert prompts == ["b,c,d,e"]
    warning = next(r for r in caplog.records if r.levelname == "WARNING")
    assert "1 of 5" in warning.getMessage() and "'e'" in warning.getMessage()


def test_a_column_missing_twice_is_reported_by_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reply = _reply(("a", "A"))
    with (
        patch(f"{_MODULE}.get_llm_client"),
        patch(f"{_MODULE}.invoke_with_structured_output", return_value=reply),
        caplog.at_level("WARNING", logger=_MODULE),
    ):
        out = describe_columns("system", "all", _FIVE, reask_prompt=lambda _: "again")

    assert out == {"a": "A"}
    message = caplog.records[-1].getMessage()
    assert "4 of 5" in message
    assert all(f"'{n}'" in message for n in "bcde")


def test_complete_reply_is_not_asked_again(caplog: pytest.LogCaptureFixture) -> None:
    reply = _reply(*((n, n.upper()) for n in "abcde"))
    with (
        patch(f"{_MODULE}.get_llm_client"),
        patch(f"{_MODULE}.invoke_with_structured_output", return_value=reply) as invoke,
        caplog.at_level("INFO", logger=_MODULE),
    ):
        out = describe_columns("system", "all", _FIVE, reask_prompt=lambda _: "again")

    assert len(out) == 5
    assert invoke.call_count == 1
    assert not caplog.records


def test_a_failed_call_is_not_asked_again() -> None:
    with (
        patch(f"{_MODULE}.get_llm_client"),
        patch(f"{_MODULE}.invoke_with_structured_output", return_value=None) as invoke,
    ):
        out = describe_columns("system", "all", _FIVE, reask_prompt=lambda _: "again")

    assert out == {}
    assert invoke.call_count == 1


def test_a_re_ask_prompt_of_none_skips_the_second_call() -> None:
    with (
        patch(f"{_MODULE}.get_llm_client"),
        patch(
            f"{_MODULE}.invoke_with_structured_output",
            return_value=_reply(("a", "A")),
        ) as invoke,
    ):
        out = describe_columns("system", "all", _FIVE, reask_prompt=lambda _: None)

    assert out == {"a": "A"}
    assert invoke.call_count == 1


def test_every_description_batch_of_a_wide_table_sees_the_whole_table() -> None:
    """A 15-column batch alone does not say ``amt_2`` sits in ``invoice_lines``
    beside ``currency``; each batch is given the table and all column names."""
    columns = [
        {"id": f"id{i}", "name": f"amt_{i}", "data_type": "numeric"}
        for i in range(1, 31)
    ] + [{"id": "id_cur", "name": "currency", "data_type": "text"}]
    prompts: list[str] = []

    def describe(system: str, prompt: str, requested: dict, **_: object) -> dict:
        prompts.append(prompt)
        return {}

    with patch(f"{_MODULE}.describe_columns", side_effect=describe):
        fill_missing_column_descriptions(
            "t1",
            columns,
            table={"name": "invoice_lines", "description": "One row per line."},
        )

    assert len(prompts) == 3
    for prompt in prompts:
        assert "Table: invoice_lines" in prompt
        assert "Table description: One row per line." in prompt
        assert "All columns of the table: amt_1," in prompt
        assert (
            prompt.split("All columns of the table: ")[1]
            .split("\n")[0]
            .endswith("currency")
        )


def test_a_one_batch_description_still_lists_the_columns_it_does_not_describe() -> None:
    """15 non-FK columns fit one batch, but the table's FK must still be named."""
    described = [{"id": f"id{i}", "name": f"amt_{i}"} for i in range(1, 16)]
    whole = [*described, {"id": "fk", "name": "customer_id"}]
    prompts: list[str] = []

    def describe(system: str, prompt: str, requested: dict, **_: object) -> dict:
        prompts.append(prompt)
        return {}

    with patch(f"{_MODULE}.describe_columns", side_effect=describe):
        fill_missing_column_descriptions(
            "t1", described, table={"name": "invoice_lines"}, all_columns=whole
        )

    assert len(prompts) == 1
    assert "customer_id" in prompts[0]


def test_a_foreign_key_column_is_described_with_its_reference() -> None:
    """bill_to_id and ship_to_id both point at customers.id; only a description
    naming each one's role tells them apart."""
    columns = [
        {"id": "b", "name": "bill_to_id", "data_type": "integer"},
        {"id": "s", "name": "ship_to_id", "data_type": "integer"},
        {"id": "n", "name": "note", "data_type": "text"},
    ]
    prompts: list[tuple[str, str]] = []

    def describe(system: str, prompt: str, requested: dict, **_: object) -> dict:
        prompts.append((system, prompt))
        return {}

    with patch(f"{_MODULE}.describe_columns", side_effect=describe):
        fill_missing_column_descriptions(
            "t1",
            columns,
            references={"bill_to_id": "customers.id", "ship_to_id": "customers.id"},
        )

    system, prompt = prompts[0]
    assert "role the reference" in system
    assert "  - bill_to_id (integer) — references customers.id\n" in prompt
    assert "  - ship_to_id (integer) — references customers.id\n" in prompt
    assert prompt.endswith("  - note (text)")


def test_value_notes_reach_the_column_prompt_clipped() -> None:
    from auto_ontology.semantic.deterministic import _describe_column_batch

    with patch(f"{_MODULE}.describe_columns", return_value={}) as describe:
        _describe_column_batch(
            [{"name": "region", "data_type": "text"}],
            {"region": {"value_notes": "codes by country — WE: France; " + "x" * 400}},
        )

    prompt = describe.call_args.args[1]
    line = next(line for line in prompt.splitlines() if "- region" in line)
    assert "— notes: codes by country — WE: France; x" in line
    assert line.endswith("…")
    assert len(line) < 260
