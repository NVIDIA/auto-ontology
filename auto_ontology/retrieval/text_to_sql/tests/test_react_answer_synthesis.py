# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Post-execution business-answer synthesis (#252)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from auto_ontology.retrieval.evidence import Reference
from auto_ontology.retrieval.text_to_sql.react import answer_synthesis
from auto_ontology.retrieval.text_to_sql.react.context import DocumentPassage


@pytest.fixture(autouse=True)
def _synthesis_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthesis is off by default; these tests exercise it switched on."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS", "true")


class StructuredLLM:
    """Only the capability gate matters; invocation is patched in these tests."""

    def with_structured_output(self, *args: object, **kwargs: object) -> object:
        del args, kwargs
        return object()


def test_scalar_answer_is_synthesized_from_executed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = {}

    def invoke(llm: object, messages: list[object], schema: object) -> object:
        seen["llm"] = llm
        seen["messages"] = messages
        seen["schema"] = schema
        return answer_synthesis.GroundedAnswer(
            response="Kestrel shipped 17,999 ASNs and 9,550,743 units."
        )

    monkeypatch.setattr(answer_synthesis, "invoke_with_structured_output", invoke)
    llm = StructuredLLM()

    response = answer_synthesis.synthesize_answer(
        llm,
        question="How many ASNs and units did Kestrel ship?",
        sql="SELECT 1",
        draft="Kestrel shipped 1 ASN and 587 units.",
        assumptions="Exact company match.",
        result=['[{"asn_count":17999,"total_units":9550743}]'],
    )

    assert response == "Kestrel shipped 17,999 ASNs and 9,550,743 units."
    payload = json.loads(seen["messages"][1].content)
    assert payload["executed_result"]["rows"] == [
        {"asn_count": 17999, "total_units": 9550743}
    ]
    assert payload["executed_result"]["rows_complete"] is True
    assert "earlier_draft" not in payload


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (["[]"], "The executed query returned no matching rows."),
        (
            ['[{"actual":null,"projected":12}]'],
            "The executed result is: actual = NULL, projected = 12.",
        ),
        (
            ['[{"year":2025,"value":2},{"year":2026,"value":3}]'],
            "The executed query returned 2 rows:\n"
            "- year = 2025, value = 2\n"
            "- year = 2026, value = 3",
        ),
    ],
)
def test_empty_null_and_multirow_results_have_grounded_fallbacks(
    result: list[str], expected: str
) -> None:
    response = answer_synthesis.synthesize_answer(
        SimpleNamespace(),
        question="q",
        sql="SELECT 1",
        draft="Stale prose with 200.",
        assumptions="",
        result=result,
    )

    assert response == expected


def test_multirow_synthesis_preserves_keyed_row_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        {"alternative": "A", "actual": 10, "projected": 12, "status": "committed"},
        {"alternative": "B", "actual": 8, "projected": 15, "status": "advisory"},
    ]
    answer = (
        "A is committed at 10 actual versus 12 projected (-2); "
        "B is advisory at 8 actual versus 15 projected (-7)."
    )
    monkeypatch.setattr(
        answer_synthesis,
        "invoke_with_structured_output",
        lambda *_a, **_k: answer_synthesis.GroundedAnswer(response=answer),
    )

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="Compare alternatives.",
        sql="SELECT alternative, actual, projected, status FROM alternatives",
        draft="A is best.",
        assumptions="",
        result=[json.dumps(rows)],
        semantic_metadata={"reviewer_status": "reviewed"},
    )

    assert response == answer


def test_failed_synthesis_never_returns_the_stale_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        answer_synthesis, "invoke_with_structured_output", lambda *_a, **_k: None
    )

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="How many orders matched?",
        sql="SELECT COUNT(*) AS count FROM orders",
        draft="200 orders matched.",
        assumptions="",
        result=['[{"count":2}]'],
    )

    assert response == "The executed result is: count = 2."


@pytest.mark.parametrize("value", [None, "", "false", "0"])
def test_synthesis_is_off_unless_switched_on(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS")
    else:
        monkeypatch.setenv("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS", value)

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="q",
        sql="SELECT 1",
        draft="Original draft.",
        assumptions="",
        result=['[{"value":1}]'],
    )

    assert response == "Original draft."


def _scripted(monkeypatch: pytest.MonkeyPatch, *answers: str | None) -> list[list]:
    """Make each synthesis call return the next scripted answer."""
    calls: list[list] = []
    queue = list(answers)

    def invoke(llm: object, messages: list[object], schema: object) -> object:
        del llm, schema
        calls.append(list(messages))
        text = queue.pop(0)
        return None if text is None else answer_synthesis.GroundedAnswer(response=text)

    monkeypatch.setattr(answer_synthesis, "invoke_with_structured_output", invoke)
    return calls


def _backorders() -> list[str]:
    rows = [
        {"year": 2013, "customers": 583},
        {"year": 2014, "customers": 612},
        {"year": 2015, "customers": 634},
        {"year": 2016, "customers": 512},
    ]
    return [json.dumps(rows)]


def test_untraceable_numbers_send_the_answer_back_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _scripted(
        monkeypatch,
        "2013 had 1,872 customers and 2014 had 2,174.",
        "2013 had 583 customers and 2014 had 612.",
    )

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="How many customers had backorders by year?",
        sql="SELECT year, customers FROM backorders",
        draft="stale",
        assumptions="",
        result=_backorders(),
    )

    assert response == "2013 had 583 customers and 2014 had 612."
    assert len(calls) == 2
    feedback = calls[1][-1].content
    assert "1,872" in feedback and "2,174" in feedback
    assert "neither contain nor add up to" in feedback
    assert "583" not in feedback  # the rows are already in the first message


def test_a_rewrite_that_is_still_ungrounded_falls_back_to_the_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _scripted(monkeypatch, "There were 1,872.", "There were 2,488.")

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="How many customers had backorders by year?",
        sql="SELECT year, customers FROM backorders",
        draft="stale",
        assumptions="",
        result=_backorders(),
    )

    assert len(calls) == 2  # one bounce, never more
    assert "1,872" not in response and "2,488" not in response
    assert "- year = 2013, customers = 583" in response
    assert "- year = 2016, customers = 512" in response


def test_a_failed_rewrite_falls_back_to_the_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _scripted(monkeypatch, "200 orders matched.", None)

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="How many orders matched?",
        sql="SELECT COUNT(*) AS count FROM orders",
        draft="200 orders matched.",
        assumptions="",
        result=['[{"count":2}]'],
    )

    assert response == "The executed result is: count = 2."


def test_a_synthesized_placeholder_falls_back_to_the_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A model that answers "..." with complete rows states nothing:
    # the rows-only answer is used, as when synthesis fails — otherwise
    # the ellipsis reaches the user, and a conflict note appended
    # later would make the combined string pass validation.
    _scripted(monkeypatch, "...")

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="What is the share?",
        sql="SELECT 5.0 / 60 AS share",
        draft="",
        assumptions="",
        result=['[{"share": 0.083333333333}]'],
    )

    assert response == "The executed result is: share = 0.083333333333."


def test_a_grounded_answer_is_not_sent_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _scripted(monkeypatch, "Backorders fell from 583 to 512 (-71).")

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="How many customers had backorders by year?",
        sql="SELECT year, customers FROM backorders",
        draft="stale",
        assumptions="",
        result=_backorders(),
    )

    assert response == "Backorders fell from 583 to 512 (-71)."
    assert len(calls) == 1


def test_alternative_comparison_checks_differences_and_percentages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        {"alternative": "A", "actual": 200.0, "projected": 250.0, "status": "advisory"},
        {
            "alternative": "B",
            "actual": 180.0,
            "projected": 150.0,
            "status": "committed",
        },
    ]
    answer = (
        "A (advisory) is 50 below projection, -20.0%; "
        "B (committed) is 30 above projection, +20%. "
        "Combined actual is 380."
    )
    calls = _scripted(monkeypatch, answer)

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="Compare the alternatives.",
        sql="SELECT alternative, actual, projected, status FROM alternatives",
        draft="stale",
        assumptions="",
        result=[json.dumps(rows)],
        semantic_metadata={"reviewer_status": "required"},
    )

    assert response == answer
    assert len(calls) == 1
    payload = json.loads(calls[0][1].content)
    assert payload["executed_result"]["rows"] == rows
    assert payload["reviewed_semantic_metadata"] == {"reviewer_status": "required"}


def test_an_incomplete_result_skips_the_model_and_keeps_the_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _scripted(monkeypatch, "should not be used")

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="q",
        sql="SELECT 1",
        draft="stale 999",
        assumptions="",
        result=['[{"id":1},{"id":2}]'],
        sliced=True,
    )

    assert calls == []
    assert response.startswith("stale 999\n\n")
    assert response.endswith(answer_synthesis._SLICED_NOTICE)


def test_an_incomplete_result_without_a_draft_lists_the_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _scripted(monkeypatch, "should not be used")

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="q",
        sql="SELECT 1",
        draft="  ",
        assumptions="",
        result=['[{"id":1},{"id":2}]'],
        sliced=True,
    )

    assert calls == []
    assert response.startswith("Only part of the result is available.")
    assert "- id = 1" in response


def test_an_oversized_result_is_not_sent_as_if_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _scripted(monkeypatch, "should not be used")
    rows = [{"id": i, "note": "x" * 1_000} for i in range(60)]

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="q",
        sql="SELECT * FROM t",
        draft="stale",
        assumptions="",
        result=[json.dumps(rows)],
    )

    assert calls == []
    assert response == "stale"


def test_a_long_result_fallback_shows_a_bounded_preview() -> None:
    rows = [{"id": i} for i in range(25)]

    response = answer_synthesis.synthesize_answer(
        SimpleNamespace(),
        question="q",
        sql="SELECT id FROM t",
        draft="stale",
        assumptions="",
        result=[json.dumps(rows)],
    )

    assert response.startswith("The executed query returned 25 rows. The first 10 are:")
    assert "- id = 9" in response and "- id = 10" not in response
    assert "source of truth for the full set" in response


def test_a_query_accepted_without_running_is_not_reported_as_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ``submit`` accepts a query unrun, with result ``[]``, once the budget is
    # spent. A query that ran and matched nothing returns ``["[]"]`` instead.
    calls = _scripted(monkeypatch, "should not be used")

    unrun = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="q",
        sql="SELECT 1",
        draft="Revenue is probably high.",
        assumptions="",
        result=[],
    )
    no_draft = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="q",
        sql="SELECT 1",
        draft="",
        assumptions="",
        result=[],
    )

    assert calls == []
    assert unrun == "Revenue is probably high."
    assert "no matching rows" not in no_draft
    assert "without being run" in no_draft


def test_one_row_too_big_to_send_whole_is_not_a_complete_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limit = answer_synthesis._MAX_SYNTHESIS_INPUT_CHARS
    calls = _scripted(monkeypatch, "should not be used")
    row = {"id": 7, "blob": "x" * (limit + 1)}

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="q",
        sql="SELECT * FROM t",
        draft="stale",
        assumptions="",
        result=[json.dumps([row])],
    )

    assert calls == []
    assert response == "stale"


def test_a_result_that_exactly_fits_is_sent_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limit = answer_synthesis._MAX_SYNTHESIS_INPUT_CHARS
    calls = _scripted(monkeypatch, "There is 1 row.")
    # json.dumps of ``[row]`` costs ``2 + len(row) + 1`` in the size budget.
    filler = limit - len(json.dumps({"n": 1, "pad": ""})) - 3
    row = {"n": 1, "pad": "x" * filler}
    assert len(json.dumps(row)) + 3 == limit

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="q",
        sql="SELECT n FROM t",
        draft="stale",
        assumptions="",
        result=[json.dumps([row])],
    )

    assert response == "There is 1 row."
    payload = json.loads(calls[0][1].content)
    assert payload["executed_result"]["rows_complete"] is True


def test_the_prompt_carries_reviewed_metadata_and_analysis_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _scripted(monkeypatch, "Revenue is 160.")
    analyses = [
        {"id": "a1", "name": "Active revenue", "fingerprint": "f", "stage": "executed"}
    ]
    tables = [
        {
            "database_name": "shop",
            "schema_name": "main",
            "name": "orders",
            "description": "One row per order.",
            "columns": [
                {"name": "total", "description": "Order value in USD."},
                {"name": "internal_note", "description": "Never used here."},
            ],
        }
    ]

    answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="Revenue?",
        sql="SELECT SUM(total) AS revenue FROM orders",
        draft="stale",
        assumptions="",
        result=['[{"revenue":160}]'],
        semantic_metadata={
            "relevant_tables": tables,
            "custom_analyses_used": analyses,
        },
    )

    metadata = json.loads(calls[0][1].content)["reviewed_semantic_metadata"]
    assert metadata["custom_analyses_used"] == analyses
    (table,) = metadata["relevant_tables"]
    assert table["name"] == "orders" and table["description"] == "One row per order."
    assert table["columns_used"] == [
        {"name": "total", "description": "Order value in USD."}
    ]


def test_a_large_table_list_does_not_cut_off_the_analyses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _scripted(monkeypatch, "Revenue is 160.")
    tables = [
        {"name": f"t{i}", "description": "d" * 300, "columns": []} for i in range(200)
    ]
    analyses = [{"id": "a1", "name": "Active revenue", "stage": "executed"}]

    answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="Revenue?",
        sql="SELECT 1",
        draft="stale",
        assumptions="",
        result=['[{"revenue":160}]'],
        semantic_metadata={"relevant_tables": tables, "custom_analyses_used": analyses},
    )

    metadata = json.loads(calls[0][1].content)["reviewed_semantic_metadata"]
    assert metadata["relevant_tables"]["truncated"] is True
    assert metadata["custom_analyses_used"] == analyses


def test_a_figure_quoted_from_the_assumptions_goes_back_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _scripted(
        monkeypatch,
        "583 in 2013, 612 in 2014. By the flag it would be 625 and 640.",
        "583 in 2013 and 612 in 2014.",
    )

    response = answer_synthesis.synthesize_answer(
        StructuredLLM(),
        question="How many customers had backorders by year?",
        sql="SELECT year, customers FROM backorders",
        draft="stale",
        assumptions="By the flag it would be 625 and 640.",
        result=_backorders(),
    )

    assert response == "583 in 2013 and 612 in 2014."
    assert len(calls) == 2
    assert "625" in calls[1][-1].content and "640" in calls[1][-1].content
    assert "never quote a figure" in calls[0][0].content.lower()


def test_each_path_logs_its_outcome(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _scripted(monkeypatch, "There are 2 rows.")

    with caplog.at_level("INFO", logger=answer_synthesis.logger.name):
        answer_synthesis.synthesize_answer(
            StructuredLLM(),
            question="q",
            sql="SELECT 1",
            draft="d",
            assumptions="",
            result=['[{"id":1},{"id":2}]'],
        )
        answer_synthesis.synthesize_answer(
            StructuredLLM(),
            question="q",
            sql="SELECT 1",
            draft="d",
            assumptions="",
            result=['[{"id":1}]'],
            sliced=True,
        )

    assert "answer_synthesis outcome=synthesized rows=2" in caplog.text
    assert "answer_synthesis outcome=incomplete_result_draft_kept rows=1" in caplog.text


def test_synthesis_is_given_the_documents_the_answer_cites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A number only a cited document states does not send the answer back."""
    calls = []
    answer = "336 rentals were late. rental-policy.md allows 120 hours."

    def invoke(_llm: object, messages: list, _schema: object) -> object:
        calls.append(messages)
        return answer_synthesis.GroundedAnswer(response=answer)

    monkeypatch.setattr(answer_synthesis, "invoke_with_structured_output", invoke)

    def write(documents: list[DocumentPassage]) -> str:
        calls.clear()
        return answer_synthesis.synthesize_answer(
            StructuredLLM(),
            question="How many rentals were late?",
            sql="SELECT count(*) FROM rental WHERE late",
            draft="stale 999",
            assumptions="Late is over 120 hours.",
            result=['[{"count":336}]'],
            documents=documents,
        )

    source = DocumentPassage(
        Reference("document", "k1", "0", "h"),
        "rental-policy.md, section Late",
        "rental-policy.md",
        "A rental is late after 120 hours.",
    )
    assert write([source]) == answer
    system, human = calls[0]
    assert "name the document by its file name" in system.content
    assert json.loads(human.content)["cited_documents"] == [
        {"source": source.label, "text": source.text}
    ]
    assert len(calls) == 1

    # Without documents the prompt is the one it was, and so is the number check.
    assert write([]) == "The executed result is: count = 336."
    system, human = calls[0]
    assert system.content == answer_synthesis._SYSTEM_PROMPT
    assert "cited_documents" not in json.loads(human.content)
