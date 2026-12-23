# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from auto_ontology.semantic import business_rules as br
from auto_ontology.semantic.domain import BusinessRule, DomainSummary

CATALOG = [
    {
        "table_id": "t-sessions",
        "schema_name": "gfn",
        "table_name": "sessions",
        "table_description": "One row per session",
        "column_name": "zone",
        "column_description": None,
        "attribute_ids": ["a-zone"],
    },
    {
        "table_id": "t-sessions",
        "schema_name": "gfn",
        "table_name": "sessions",
        "table_description": "One row per session",
        "column_name": "session_id",
        "column_description": None,
        "attribute_ids": [],
    },
    {
        "table_id": "t-capacity",
        "schema_name": "gfn",
        "table_name": "capacity",
        "table_description": None,
        "column_name": "available_gpus",
        "column_description": None,
        "attribute_ids": ["a-gpus", "a-gpus-2"],
    },
    {
        "table_id": "t-capacity",
        "schema_name": "gfn",
        "table_name": "capacity",
        "table_description": None,
        "column_name": "High_SeatsDesired",
        "column_description": None,
        "attribute_ids": ["a-seats"],
    },
    {
        "table_id": "t-capacity",
        "schema_name": "gfn",
        "table_name": "capacity",
        "table_description": None,
        "column_name": "zone",
        "column_description": None,
        "attribute_ids": ["a-capacity-zone"],
    },
]


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Patch the rule DAL; record what was written and deleted."""
    written: list[dict[str, Any]] = []
    state: dict[str, Any] = {"written": written, "keep": None, "deleted": ["t-old"]}

    def upsert(**values: Any) -> dict[str, str]:
        written.append(values)
        return {
            "id": f"term-{values['rule_key']}",
            "name": values["name"],
            "description": values["description"],
        }

    def delete(database_name: str, keep_keys: set[str]) -> list[str]:
        state["keep"] = keep_keys
        return state["deleted"]

    monkeypatch.setattr(br, "fetch_rule_catalog", lambda _db: CATALOG)
    monkeypatch.setattr(br, "fetch_rule_term_names", lambda _db: state["names"])
    state["names"] = {}
    monkeypatch.setattr(br, "upsert_rule_term", upsert)
    monkeypatch.setattr(br, "delete_rule_terms", delete)
    monkeypatch.setattr(br, "get_llm_client", lambda **_: object())
    return state


def _llm(monkeypatch: pytest.MonkeyPatch, answer: Any) -> MagicMock:
    mock = MagicMock(return_value=answer)
    monkeypatch.setattr(br, "invoke_with_structured_output", mock)
    return mock


def _summary(*rules: Any) -> DomainSummary:
    return DomainSummary.model_validate({"business_rules": list(rules)})


def test_a_bare_string_rule_is_accepted_and_gets_a_stable_id() -> None:
    summary = _summary("0 available GPUs is the result of the allocation.")

    rule = summary.business_rules[0]
    assert rule.rule == "0 available GPUs is the result of the allocation."
    assert rule.rule_id == BusinessRule(rule=f"  {rule.rule} ").rule_id
    assert BusinessRule(id="gpu-0", rule="x").rule_id == "gpu-0"


def test_explicit_names_are_linked_without_asking_the_model(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _llm(monkeypatch, None)
    summary = _summary(
        {
            "id": "gpu-0",
            "name": "Zero GPUs is an outcome",
            "rule": "0 available GPUs is the result of the allocation, not its cause.",
            "tables": ["SESSIONS"],
            "columns": ["capacity.available_gpus", "gfn.sessions.session_id"],
        }
    )

    assert br.compile_business_rule_terms("db", summary) == 1

    llm.assert_not_called()
    assert store["written"] == [
        {
            "rule_key": "db:gpu-0",
            "name": "Zero GPUs is an outcome",
            "description": (
                "0 available GPUs is the result of the allocation, not its cause."
            ),
            "table_ids": ["t-sessions", "t-capacity"],
            "attribute_ids": ["a-gpus", "a-gpus-2"],
        }
    ]
    assert store["keep"] == {"db:gpu-0"}


def test_compile_keys_separate_database_names_from_rule_ids(
    store: dict[str, Any],
) -> None:
    for database_name, rule_id in (
        ("sales", "archive:r1"),
        ("sales:archive", "r1"),
        ("sales%3Aarchive", "r1"),
    ):
        summary = _summary(
            {"id": rule_id, "name": "Example", "rule": "x", "tables": ["sessions"]}
        )
        assert br.compile_business_rule_terms(database_name, summary) == 1
        assert store["keep"] == {store["written"][-1]["rule_key"]}

    assert [term["rule_key"] for term in store["written"]] == [
        "sales:archive:r1",
        "sales%3Aarchive:r1",
        "sales%253Aarchive:r1",
    ]


def test_the_model_links_a_rule_that_names_nothing_and_unknown_names_are_dropped(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _llm(
        monkeypatch,
        br._RuleLinks(
            name="Queue follows allocation",
            tables=["gfn.sessions", "gfn.invented"],
            columns=["gfn.sessions.zone", "gfn.sessions.nope"],
        ),
    )

    br.compile_business_rule_terms("db", _summary({"id": "q", "rule": "Queues ..."}))

    prompt = llm.call_args.args[1][1].content
    assert "gfn.capacity" in prompt and "available_gpus" in prompt
    assert store["written"][0]["name"] == "Queue follows allocation"
    assert store["written"][0]["table_ids"] == ["t-sessions"]
    assert store["written"][0]["attribute_ids"] == ["a-zone"]


def test_a_rule_the_model_could_not_link_keeps_its_earlier_term(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _llm(monkeypatch, None)

    assert br.compile_business_rule_terms("db", _summary({"id": "q", "rule": "x"})) == 0

    assert store["written"] == []
    assert store["keep"] == {"db:q"}


def test_a_rule_naming_no_known_table_is_not_stored(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _llm(monkeypatch, None)
    summary = _summary(
        {"id": "q", "name": "Q", "rule": "x", "tables": ["missing"]},
    )

    assert br.compile_business_rule_terms("db", summary) == 0
    assert store["keep"] == set()


def test_a_missing_name_comes_from_the_model_but_explicit_links_win(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _llm(
        monkeypatch,
        br._RuleLinks(name="Named by model", tables=["gfn.capacity"], columns=[]),
    )

    br.compile_business_rule_terms(
        "db", _summary({"id": "q", "rule": "x", "tables": ["sessions"]})
    )

    assert store["written"][0]["name"] == "Named by model"
    assert store["written"][0]["table_ids"] == ["t-sessions"]


def test_columns_the_rule_text_names_are_linked_beside_the_listed_ones(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _llm(monkeypatch, None)
    summary = _summary(
        {
            "id": "tiers",
            "name": "Paid and free tiers",
            "rule": (
                "Paid demand is High_SeatsDesired; when available_gpus is 0 the "
                "queue grows."
            ),
            "tables": ["sessions", "capacity"],
            "columns": ["sessions.zone"],
        }
    )

    br.compile_business_rule_terms("db", summary)

    llm.assert_not_called()
    assert store["written"][0]["attribute_ids"] == [
        "a-zone",
        "a-seats",
        "a-gpus",
        "a-gpus-2",
    ]


def test_text_names_link_only_columns_of_the_rules_tables(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _llm(monkeypatch, None)
    summary = _summary(
        {"id": "q", "name": "Q", "rule": "Use available_gpus.", "tables": ["sessions"]}
    )

    br.compile_business_rule_terms("db", summary)

    assert store["written"][0]["attribute_ids"] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A plain English word is prose, not a column name.
        ("Group by zone.", []),
        # Quoted, it is a name, but two of the rule's tables have it.
        ("Group by `zone`.", []),
        ("Group by sessions.zone.", ["a-zone"]),
        ('Group by "gfn.capacity.zone".', ["a-capacity-zone"]),
    ],
)
def test_a_text_name_must_look_like_a_column_and_name_one_column(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch, text: str, expected: list
) -> None:
    _llm(monkeypatch, None)
    summary = _summary(
        {"id": "q", "name": "Q", "rule": text, "tables": ["sessions", "capacity"]}
    )

    br.compile_business_rule_terms("db", summary)

    assert store["written"][0]["attribute_ids"] == expected


def test_a_recompile_keeps_the_name_the_rule_was_given_first(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _llm(monkeypatch, None)
    store["names"] = {"db:q": "First name"}

    br.compile_business_rule_terms(
        "db", _summary({"id": "q", "rule": "x", "tables": ["sessions"]})
    )

    llm.assert_not_called()
    assert store["written"][0]["name"] == "First name"


def test_without_a_model_name_the_rule_text_names_the_term(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _llm(monkeypatch, None)
    text = "word " * 30

    br.compile_business_rule_terms(
        "db", _summary({"id": "q", "rule": text, "tables": ["sessions"]})
    )

    name = store["written"][0]["name"]
    assert name.endswith("…") and len(name) <= br._MAX_FALLBACK_NAME_CHARS + 1


def test_no_summary_writes_and_deletes_nothing(store: dict[str, Any]) -> None:
    assert br.compile_business_rule_terms("db", None) == 0
    assert store["keep"] is None


def test_an_empty_rule_list_deletes_every_rule_term(store: dict[str, Any]) -> None:
    assert br.compile_business_rule_terms("db", DomainSummary()) == 0
    assert store["keep"] == set()


def test_a_cancelled_pass_deletes_nothing(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(br, "is_cancelled", lambda: True)

    br.compile_business_rule_terms("db", _summary("x"))

    assert store["keep"] is None


def test_a_repeated_rule_id_is_written_once(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _llm(monkeypatch, None)
    rule = {"id": "q", "name": "Q", "rule": "x", "tables": ["sessions"]}

    assert br.compile_business_rule_terms("db", _summary(rule, rule)) == 1


def test_written_terms_are_re_embedded_and_deleted_ones_lose_their_vectors(
    store: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _llm(monkeypatch, None)
    embedder = MagicMock()
    embedder.embed_term_rows.side_effect = lambda term, attrs: [
        {"metadata": {"id": term["id"]}}
    ]
    written_rows: list[Any] = []
    monkeypatch.setattr(
        br, "write_embedded_rows", lambda vdb, rows: written_rows.extend(rows)
    )

    br.compile_business_rule_terms(
        "db",
        _summary({"id": "q", "name": "Q", "rule": "x", "tables": ["sessions"]}),
        embedder,
    )

    term, attrs = embedder.embed_term_rows.call_args.args
    assert term["schema_names"] == ["gfn"] and attrs == []
    embedder.vdb.delete_by_ids.assert_called_once_with(["t-old", "term-db:q"])
    assert written_rows == [{"metadata": {"id": "term-db:q"}}]
