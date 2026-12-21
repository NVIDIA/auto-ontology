# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for term extraction sanitization."""

from __future__ import annotations

import pytest
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from auto_ontology.semantic.models import (
    ColumnAttributeSpec,
    RawColumnAssignment,
    RawColumnAssignments,
    RawTableTermsResult,
    RawTermProposal,
    TableTermsResult,
    TermColumnRef,
)
from auto_ontology.semantic import term_extractor
from auto_ontology.semantic.term_extractor import _sanitize_result


def test_sanitize_uses_llm_display_names() -> None:
    specs = [
        ColumnAttributeSpec(
            source_column="amount",
            name="amount",
            datatype="numeric",
        ),
        ColumnAttributeSpec(
            source_column="status",
            name="status",
            datatype="text",
        ),
    ]
    raw = RawTableTermsResult(
        terms=[
            RawTermProposal(
                name="PurchaseOrder",
                description="A purchase order",
                attributes=[
                    TermColumnRef(
                        source_column="amount",
                        display_name="TotalAmount",
                    )
                ],
            )
        ]
    )

    result = _sanitize_result(raw, table={"name": "purchase_orders"}, specs=specs)

    assert len(result.terms) == 1
    assert result.terms[0].name == "Purchase Order"
    assigned = {a.source_column: a.display_name for a in result.terms[0].attributes}
    assert assigned == {"amount": "Total Amount", "status": "status"}
    assert specs[0].display_name == "Total Amount"
    assert specs[1].display_name == "status"


def test_sanitize_assigns_orphan_specs_to_primary_term() -> None:
    specs = [
        ColumnAttributeSpec(
            source_column="amount",
            name="amount",
            datatype="numeric",
        ),
        ColumnAttributeSpec(
            source_column="status",
            name="status",
            datatype="text",
        ),
    ]
    raw = RawTableTermsResult(
        terms=[
            RawTermProposal(
                name="Purchase Order",
                description="A purchase order",
                attributes=[
                    TermColumnRef(
                        source_column="amount",
                        display_name="Total Amount",
                    ),
                    TermColumnRef(
                        source_column="status",
                        display_name="Order Status",
                    ),
                ],
            )
        ]
    )

    result = _sanitize_result(raw, table={"name": "purchase_orders"}, specs=specs)

    assigned = {a.source_column: a.display_name for a in result.terms[0].attributes}
    assert assigned == {
        "amount": "Total Amount",
        "status": "Order Status",
    }
    assert specs[0].display_name == "Total Amount"
    assert specs[1].display_name == "Order Status"


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Customer Order", "Customer Order"),
        ("Numéro Client", "Numéro Client"),
        ("受注", "受注"),
        ("주문 내역", "주문 내역"),
        # Still rejected, as before: lowercase start, double space, leading digit.
        ("purchase order", "Fallback"),
        ("Order  Date", "Fallback"),
        ("2nd Order", "Fallback"),
        ("unknown", "Fallback"),
    ],
)
def test_llm_labels_are_accepted_in_any_script(label: str, expected: str) -> None:
    assert term_extractor._normalize_label(label, fallback="Fallback") == expected


# --------------------------------------------------------------------------
# Placeholder Terms say they are placeholders (#533)
# --------------------------------------------------------------------------


def _specs() -> list[ColumnAttributeSpec]:
    return [
        ColumnAttributeSpec(source_column="adufuturehorizon", name="adufuturehorizon"),
        ColumnAttributeSpec(source_column="ddlotsize", name="ddlotsize"),
    ]


def test_a_failed_model_call_yields_a_placeholder_that_says_why(monkeypatch) -> None:
    monkeypatch.setattr(term_extractor, "get_llm_client", lambda **_: object())
    monkeypatch.setattr(
        term_extractor, "invoke_with_structured_output", lambda *a, **k: None
    )

    result = term_extractor.extract_term({"name": "ibp_location_product"}, {}, _specs())

    assert [term.name for term in result.terms] == ["Ibp Location Product"]
    assert result.fallback_reason == "the model returned no structured result"


def test_a_proposal_with_no_terms_yields_a_placeholder() -> None:
    """A proposed Term with a bad name is renamed after the table, not dropped,
    so only an empty proposal reaches this fallback."""
    raw = RawTableTermsResult(terms=[])

    result = _sanitize_result(raw, table={"name": "orders"}, specs=_specs())

    assert result.fallback_reason == "no proposed Term survived validation"


def test_no_candidate_columns_yields_a_placeholder() -> None:
    result = term_extractor.extract_term({"name": "orders"}, {}, [])

    assert result.fallback_reason == "no candidate columns"


def test_a_real_proposal_is_not_marked_as_a_placeholder() -> None:
    raw = RawTableTermsResult(
        terms=[
            RawTermProposal(
                name="Location Product",
                description="A product stocked at a location",
                attributes=[
                    TermColumnRef(source_column="ddlotsize", display_name="Lot Size")
                ],
            )
        ]
    )

    result = _sanitize_result(
        raw, table={"name": "ibp_location_product"}, specs=_specs()
    )

    assert result.fallback_reason is None


# --------------------------------------------------------------------------
# Wide tables: every column gets a label, in batches
# --------------------------------------------------------------------------


def _wide_specs(n: int) -> list[ColumnAttributeSpec]:
    return [
        ColumnAttributeSpec(source_column=f"c{i}", name=f"c{i}", datatype="text")
        for i in range(1, n + 1)
    ]


class _FakeModel:
    """Answers the Term call and the follow-up calls; records every prompt."""

    def __init__(self, follow_ups: list[RawColumnAssignments | None]) -> None:
        self.follow_ups = list(follow_ups)
        self.calls: list[tuple[str, str, int]] = []

    def client(self, **kwargs: object) -> dict[str, object]:
        return kwargs

    def invoke(
        self,
        llm: dict[str, object],
        messages: list[BaseMessage],
        schema: type[BaseModel],
    ) -> RawTableTermsResult | RawColumnAssignments | None:
        self.calls.append((schema.__name__, messages[-1].content, llm["max_tokens"]))
        if schema is RawTableTermsResult:
            return RawTableTermsResult(
                terms=[
                    RawTermProposal(
                        name="Sales Order",
                        description="An order",
                        attributes=[
                            TermColumnRef(source_column="c1", display_name="Order Id"),
                            TermColumnRef(
                                source_column="c2", display_name="Order Date"
                            ),
                        ],
                    ),
                    RawTermProposal(
                        name="Sold To Party", description="", attributes=[]
                    ),
                ]
            )
        return self.follow_ups.pop(0)


def _labels(result: TableTermsResult) -> dict[str, tuple[str, str]]:
    """Each labelled column's Term and display name; a column may have only one."""
    pairs = [
        (attr.source_column, (term.name, attr.display_name))
        for term in result.terms
        for attr in term.attributes
    ]
    columns = [column for column, _ in pairs]
    duplicates = sorted({column for column in columns if columns.count(column) > 1})
    assert not duplicates, f"assigned to more than one Term: {duplicates}"
    return dict(pairs)


def test_columns_past_the_first_batch_are_labelled_by_follow_up_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeModel(
        [
            RawColumnAssignments(
                assignments=[
                    RawColumnAssignment(
                        source_column="c3", term="Sales Order", display_name="Net Value"
                    ),
                    RawColumnAssignment(
                        source_column="c4",
                        term="Sold To Party",
                        display_name="Customer",
                    ),
                ]
            ),
            RawColumnAssignments(
                assignments=[
                    RawColumnAssignment(
                        source_column="c5", term="Sales Order", display_name="Currency"
                    )
                ]
            ),
        ]
    )
    monkeypatch.setattr(term_extractor, "TERM_COLUMN_BATCH_SIZE", 2)
    monkeypatch.setattr(term_extractor, "get_llm_client", fake.client)
    monkeypatch.setattr(term_extractor, "invoke_with_structured_output", fake.invoke)
    specs = _wide_specs(5)

    result = term_extractor.extract_term({"name": "vbak"}, {}, specs)

    assert result.fallback_reason is None
    assert _labels(result) == {
        "c1": ("Sales Order", "Order Id"),
        "c2": ("Sales Order", "Order Date"),
        "c3": ("Sales Order", "Net Value"),
        "c4": ("Sold To Party", "Customer"),
        "c5": ("Sales Order", "Currency"),
    }
    assert [spec.display_name for spec in specs] == [
        "Order Id",
        "Order Date",
        "Net Value",
        "Customer",
        "Currency",
    ]
    # The Term call saw only the first batch; each follow-up only its own batch.
    schemas = [name for name, _, _ in fake.calls]
    assert schemas == [
        "RawTableTermsResult",
        "RawColumnAssignments",
        "RawColumnAssignments",
    ]
    first, second, third = (prompt for _, prompt, _ in fake.calls)
    assert "source_column=c2" in first and "source_column=c3" not in first
    assert "source_column=c3" in second and "source_column=c4" in second
    assert "source_column=c5" not in second and "source_column=c5" in third
    assert "Sales Order" in second and "Sold To Party" in second


def test_a_failed_follow_up_keeps_column_names_and_is_not_a_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeModel([None])
    monkeypatch.setattr(term_extractor, "TERM_COLUMN_BATCH_SIZE", 2)
    monkeypatch.setattr(term_extractor, "get_llm_client", fake.client)
    monkeypatch.setattr(term_extractor, "invoke_with_structured_output", fake.invoke)

    result = term_extractor.extract_term({"name": "vbak"}, {}, _wide_specs(4))

    assert result.fallback_reason is None
    assert _labels(result)["c3"] == ("Sales Order", "c3")
    assert _labels(result)["c4"] == ("Sales Order", "c4")


def test_a_follow_up_ignores_unknown_columns_and_terms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeModel(
        [
            RawColumnAssignments(
                assignments=[
                    RawColumnAssignment(
                        source_column="c3",
                        term="No Such Term",
                        display_name="Net Value",
                    ),
                    RawColumnAssignment(
                        source_column="c1", term="Sold To Party", display_name="Moved"
                    ),
                    RawColumnAssignment(
                        source_column="zz", term="Sales Order", display_name="Ghost"
                    ),
                    RawColumnAssignment(
                        source_column="c3", term="Sold To Party", display_name="Again"
                    ),
                ]
            )
        ]
    )
    monkeypatch.setattr(term_extractor, "TERM_COLUMN_BATCH_SIZE", 2)
    monkeypatch.setattr(term_extractor, "get_llm_client", fake.client)
    monkeypatch.setattr(term_extractor, "invoke_with_structured_output", fake.invoke)

    result = term_extractor.extract_term({"name": "vbak"}, {}, _wide_specs(3))

    labels = _labels(result)
    # An unknown Term name falls back to the first Term; the first answer wins.
    assert labels["c3"] == ("Sales Order", "Net Value")
    # A column outside the batch is not touched, and no column is invented.
    assert labels["c1"] == ("Sales Order", "Order Id")
    assert "zz" not in labels


def test_narrow_tables_make_one_call_with_the_configured_token_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeModel([])
    monkeypatch.setattr(term_extractor, "TERM_MAX_TOKENS", 12000)
    monkeypatch.setattr(term_extractor, "get_llm_client", fake.client)
    monkeypatch.setattr(term_extractor, "invoke_with_structured_output", fake.invoke)

    term_extractor.extract_term({"name": "vbak"}, {}, _wide_specs(2))

    assert [(name, cap) for name, _, cap in fake.calls] == [
        ("RawTableTermsResult", 12000)
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("", 40), ("80", 80), ("abc", 40), ("3", 40), ("201", 40), (" 120 ", 120)],
)
def test_batch_size_setting(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: int
) -> None:
    monkeypatch.setenv("TERM_COLUMN_BATCH_SIZE", raw)
    assert (
        term_extractor._env_int("TERM_COLUMN_BATCH_SIZE", 40, low=5, high=200)
        == expected
    )
