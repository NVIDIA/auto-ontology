# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for global-search orchestration."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from auto_ontology.server.responses import GlobalSearchListResponse
from auto_ontology.server.search import router as search_router
from auto_ontology.server.search.constants import (
    MIN_SEARCH_LENGTH,
    UNTAGGED_FILTER_VALUE,
)
from auto_ontology.server.search.service import (
    SearchValidationError,
    global_search,
    global_search_count,
    match_selects,
    rank_key,
    resolve_object_types,
    resolve_tag_filter,
)


@pytest.fixture(autouse=True)
def _analysis_flags_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Search every kind unless a test says otherwise, without reading Postgres."""
    monkeypatch.setattr(
        "auto_ontology.server.search.service.is_flag_enabled", lambda _k: True
    )


def _flags(monkeypatch: pytest.MonkeyPatch, on: set[str]) -> None:
    monkeypatch.setattr(
        "auto_ontology.server.search.service.is_flag_enabled", lambda key: key in on
    )


@pytest.mark.parametrize("count", [False, True])
@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({}, (False, True)),
        ({"tag_names": False, "synonyms": True}, (False, True)),
        ({"tag_names": True, "synonyms": False}, (True, False)),
    ],
)
def test_search_tag_names_and_synonyms_are_independent(
    count: bool, filters: dict[str, bool], expected: tuple[bool, bool]
) -> None:
    payload = search_router.GlobalSearchRequest(
        search_term="revenue", filters=search_router.GlobalSearchFilters(**filters)
    )
    handler = "global_search_count" if count else "global_search"
    with patch.object(search_router.search_service, handler) as search:
        search_router._run(payload, count=count)

    assert (
        search.call_args.kwargs["include_tag_names"],
        search.call_args.kwargs["include_synonyms"],
    ) == expected


def test_resolve_object_types_defaults_to_all() -> None:
    types = resolve_object_types(None)
    assert "Term" in types
    assert "Column" in types
    assert "View" in types


def test_resolve_object_types_empty_list_is_all() -> None:
    assert resolve_object_types([]) == resolve_object_types(None)


def test_resolve_object_types_rejects_unknown() -> None:
    with pytest.raises(SearchValidationError, match="metric"):
        resolve_object_types(["Term", "metric"])


def test_analysis_kinds_are_searched_when_their_flags_are_on() -> None:
    types = resolve_object_types(None)

    assert "CustomAnalysis" in types
    assert "PqlAnalysis" in types


def test_custom_analyses_are_not_searched_when_their_flag_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _flags(monkeypatch, {"kumo_prediction_enabled"})

    types = resolve_object_types(None)

    assert "CustomAnalysis" not in types
    assert "PqlAnalysis" in types
    assert "Term" in types


def test_pql_analyses_follow_the_kumo_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    _flags(monkeypatch, {"custom_analysis_enabled"})

    types = resolve_object_types(None)

    assert "PqlAnalysis" not in types
    assert "CustomAnalysis" in types


def test_asking_for_a_disabled_kind_by_name_searches_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _flags(monkeypatch, set())

    assert resolve_object_types(["CustomAnalysis", "PqlAnalysis"]) == set()
    assert resolve_object_types(["Term", "CustomAnalysis"]) == {"Term"}


def test_an_unknown_kind_is_still_rejected_when_a_flag_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _flags(monkeypatch, set())

    with pytest.raises(SearchValidationError, match="metric"):
        resolve_object_types(["metric"])


def test_resolve_tag_filter_is_empty_for_no_tags() -> None:
    assert resolve_tag_filter(None) == ([], False)
    assert resolve_tag_filter([]) == ([], False)


def test_resolve_tag_filter_splits_the_untagged_sentinel_out() -> None:
    """One list on the wire, two arguments to the DAL.

    The sentinel must not reach the ``IN`` clause — an id column compared
    against ``'(blanks)'`` matches nothing, so the untagged half of the
    selection would silently disappear instead of widening it.
    """
    assert resolve_tag_filter(["t1", UNTAGGED_FILTER_VALUE, "t2"]) == (
        ["t1", "t2"],
        True,
    )


def test_resolve_tag_filter_accepts_the_sentinel_on_its_own() -> None:
    assert resolve_tag_filter([UNTAGGED_FILTER_VALUE]) == ([], True)


def test_resolve_tag_filter_does_not_check_the_ids() -> None:
    """Unlike the object types, which raise for anything unknown.

    A tag deleted between a rule being saved and replayed leaves an id naming
    nothing, and that means the rule matches less rather than that it has
    become unreplayable.
    """
    assert resolve_tag_filter(["gone"]) == (["gone"], False)


def test_rank_key_prefers_names_containing_the_term_then_shorter() -> None:
    items = [
        {"name": "other"},
        {"name": "annual_revenue_total"},
        {"name": "revenue"},
        {"name": "Revenue_id"},
    ]
    items.sort(key=rank_key("revenue"))
    assert [row["name"] for row in items] == [
        "revenue",
        "Revenue_id",
        "annual_revenue_total",
        "other",
    ]


def test_rank_key_uses_tokens_not_the_raw_query() -> None:
    """Matching splits ``created-at``; ranking must too or every hit is bucket 2."""
    items = [
        {"name": "zz"},
        {"name": "created_at_timestamp"},
        {"name": "created_at"},
    ]
    items.sort(key=rank_key("created-at"))
    assert [row["name"] for row in items] == [
        "created_at",
        "created_at_timestamp",
        "zz",
    ]


def test_rank_key_orders_synonym_after_name_before_description_only() -> None:
    items = [
        {"name": "other"},
        {"name": "Cluster Passport", "synonyms": ["Customer"]},
        {"name": "Customer"},
    ]
    items.sort(key=rank_key("Customer"))
    assert [row["name"] for row in items] == [
        "Customer",
        "Cluster Passport",
        "other",
    ]


def test_short_query_skips_the_database_and_returns_empty() -> None:
    with patch(
        "auto_ontology.server.search.service.search_dal.fetch_global_search"
    ) as fetch:
        result = global_search(
            search_term="a",
            text_match_option="contains",
            objects=None,
            include_description=True,
            include_synonyms=True,
        )
    assert result == {"data": [], "count": 0}
    fetch.assert_not_called()


def test_min_length_query_reaches_the_database() -> None:
    with patch(
        "auto_ontology.server.search.service.search_dal.fetch_global_search"
    ) as fetch:
        fetch.return_value = []
        global_search(
            search_term="x" * MIN_SEARCH_LENGTH,
            text_match_option="contains",
            objects=None,
            include_description=True,
            include_synonyms=True,
        )
    fetch.assert_called_once()


def test_specials_only_query_is_treated_as_empty() -> None:
    with patch(
        "auto_ontology.server.search.service.search_dal.fetch_global_search"
    ) as fetch:
        result = global_search_count(
            search_term="**",
            text_match_option="contains",
            objects=None,
            include_description=False,
            include_synonyms=True,
        )
    assert result == {"data": {}}
    fetch.assert_not_called()


def test_unsupported_match_option_raises() -> None:
    with pytest.raises(SearchValidationError, match="starts_with"):
        global_search(
            search_term="revenue",
            text_match_option="starts_with",
            objects=None,
            include_description=False,
            include_synonyms=True,
        )


@pytest.mark.parametrize("term", ["a", "**", "   "])
def test_a_term_that_cannot_be_replayed_raises_instead_of_matching_nothing(
    term: str,
) -> None:
    """Where the list and the count return empty, this has to refuse.

    Its caller re-applies a rule, and reads an empty match as "this rule
    matches nothing now" -- which would take back every label the rule has
    ever applied on the strength of a term that was never evaluated.
    """
    with patch(
        "auto_ontology.server.search.service.search_dal.matching_id_selects"
    ) as matching:
        with pytest.raises(SearchValidationError, match="cannot be replayed"):
            match_selects(
                search_term=term,
                text_match_option="contains",
                objects=None,
                include_description=False,
                include_synonyms=True,
            )
    matching.assert_not_called()


@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_global_search_normalizes_and_ranks(fetch: MagicMock) -> None:
    fetch.return_value = [
        {
            "id": "1",
            "name": "zz_revenue",
            "label": "Table",
            "table_type": "BASE TABLE",
            "description": None,
            "certified": None,
            "parent_id": None,
            "breadcrumbs": [
                {"name": "sales", "type": "Database"},
                {"name": None, "type": "Schema"},
            ],
        },
        {
            "id": "2",
            "name": "revenue",
            "label": "Term",
            "table_type": None,
            "description": "money",
            "certified": "pending",
            "parent_id": None,
            "breadcrumbs": [],
        },
    ]

    result = global_search(
        search_term="revenue",
        text_match_option="contains",
        objects=["Term", "Table"],
        include_description=True,
        include_synonyms=True,
    )

    assert [item["id"] for item in result["data"]] == ["2", "1"]
    assert result["data"][1]["breadcrumbs"] == [{"name": "sales", "type": "Database"}]
    assert result["data"][1]["type"] == "Table"
    assert result["data"][1]["table_type"] == "BASE TABLE"
    assert result["data"][0]["type"] == "Term"
    assert result["count"] == 2
    fetch.assert_called_once()
    kwargs = fetch.call_args
    assert kwargs.args[0] == ["revenue"]
    assert kwargs.args[1] == {"Term", "Table"}
    assert kwargs.kwargs["include_description"] is True
    assert kwargs.kwargs["synonym_tokens"] == ["revenue"]


@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_search_response_preserves_both_attribute_certification_fields(
    fetch: MagicMock,
) -> None:
    fetch.return_value = [
        {
            "id": "attribute-1",
            "name": "revenue",
            "label": "SqlAttribute",
            "certified": False,
            "certification_status": "error",
        }
    ]
    payload = search_router.GlobalSearchRequest(search_term="revenue")
    response = GlobalSearchListResponse.model_validate(
        search_router.post_global_search(payload)
    )
    assert response.data[0].certified is False
    assert response.data[0].certification_status == "error"


@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_global_search_keeps_breadcrumb_ids(fetch: MagicMock) -> None:
    fetch.return_value = [
        {
            "id": "col-1",
            "name": "customer_id",
            "label": "Column",
            "table_type": None,
            "description": None,
            "certified": None,
            "parent_id": "tbl-1",
            "breadcrumbs": [
                {"id": "db-1", "name": "sales", "type": "Database"},
                {"id": "sch-1", "name": "public", "type": "Schema"},
                {"id": "tbl-1", "name": "customers", "type": "Table"},
            ],
        },
    ]
    result = global_search(
        search_term="customer",
        text_match_option="contains",
        objects=["Column"],
        include_description=True,
        include_synonyms=True,
    )
    assert result["data"][0]["breadcrumbs"] == [
        {"id": "db-1", "name": "sales", "type": "Database"},
        {"id": "sch-1", "name": "public", "type": "Schema"},
        {"id": "tbl-1", "name": "customers", "type": "Table"},
    ]
    assert result["data"][0]["parent_id"] == "tbl-1"


@patch("auto_ontology.server.search.service.search_dal.count_global_search")
def test_global_search_count_passes_object_filter(count: MagicMock) -> None:
    count.return_value = {"Term": 2, "Column": 4}
    result = global_search_count(
        search_term="id",
        text_match_option="contains",
        objects=["Column"],
        include_description=False,
        include_synonyms=True,
    )
    assert result == {"data": {"Term": 2, "Column": 4}}
    assert count.call_args.args[1] == {"Column"}
    assert count.call_args.kwargs["synonym_tokens"] == ["id"]


@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_global_search_keeps_matching_synonyms_only(fetch: MagicMock) -> None:
    fetch.return_value = [
        {
            "id": "term-1",
            "name": "Business Unit",
            "label": "Term",
            "table_type": None,
            "description": None,
            "certified": "pending",
            "parent_id": None,
            "breadcrumbs": [],
            "synonyms": ["BU", "Org"],
        },
    ]
    result = global_search(
        search_term="BU",
        text_match_option="contains",
        objects=["Term"],
        include_description=False,
        include_synonyms=True,
    )
    assert result["data"][0]["synonyms"] == ["BU"]
    assert fetch.call_args.kwargs["synonym_tokens"] == ["bu"]


@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_synonyms_off_asks_the_database_for_no_alias_match(fetch: MagicMock) -> None:
    """The filter is one value: no synonym tokens, hence no alias matching.

    Everything downstream reads that emptiness rather than a flag of its own —
    the DAL drops its alias-only branch and leaves ``synonym_hit`` NULL — so
    asserting the tokens is asserting the whole switch.
    """
    fetch.return_value = []
    global_search(
        search_term="BU",
        text_match_option="contains",
        objects=["Term"],
        include_description=False,
        include_synonyms=False,
    )
    assert fetch.call_args.kwargs["synonym_tokens"] == []


@patch("auto_ontology.server.search.service.search_dal.count_global_search")
def test_synonyms_off_counts_without_aliases(count: MagicMock) -> None:
    """The count path takes the filter too, or the tabs and the list disagree."""
    count.return_value = {}
    global_search_count(
        search_term="BU",
        text_match_option="contains",
        objects=["Term"],
        include_description=False,
        include_synonyms=False,
    )
    assert count.call_args.kwargs["synonym_tokens"] == []


@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_synonyms_off_reports_no_aliases_on_a_hit(fetch: MagicMock) -> None:
    """A Term still found by its name keeps the hit and loses the alias chips.

    With aliases out of the match, none of them caused this row to come back,
    so naming one would credit the hit to something that was never consulted.
    """
    fetch.return_value = [
        {
            "id": "term-1",
            "name": "Business Unit",
            "label": "Term",
            "table_type": None,
            "description": None,
            "certified": "pending",
            "parent_id": None,
            "breadcrumbs": [],
            "synonyms": ["BU", "Org"],
        },
    ]
    result = global_search(
        search_term="Business",
        text_match_option="contains",
        objects=["Term"],
        include_description=False,
        include_synonyms=False,
    )
    assert [item["id"] for item in result["data"]] == ["term-1"]
    assert result["data"][0]["synonyms"] == []


@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_global_search_keeps_table_label_for_views(fetch: MagicMock) -> None:
    fetch.return_value = [
        {
            "id": "v-1",
            "name": "orders_v",
            "label": "Table",
            "table_type": "view",
            "description": None,
            "certified": None,
            "parent_id": None,
            "breadcrumbs": [],
            "synonyms": [],
        },
    ]
    result = global_search(
        search_term="orders",
        text_match_option="contains",
        objects=["View"],
        include_description=False,
        include_synonyms=True,
    )
    assert result["data"][0]["type"] == "Table"
    assert result["data"][0]["table_type"] == "view"
    assert fetch.call_args.args[1] == {"View"}


@patch("auto_ontology.server.search.service.search_dal.LIST_LIMIT", 3)
@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_synonym_only_term_survives_list_cap(fetch: MagicMock) -> None:
    fetch.return_value = [
        {
            "id": "col-1",
            "name": "customer_a",
            "label": "Column",
            "table_type": None,
            "description": None,
            "certified": None,
            "parent_id": None,
            "breadcrumbs": [],
            "synonyms": [],
        },
        {
            "id": "col-2",
            "name": "customer_b",
            "label": "Column",
            "table_type": None,
            "description": None,
            "certified": None,
            "parent_id": None,
            "breadcrumbs": [],
            "synonyms": [],
        },
        {
            "id": "col-3",
            "name": "customer_c",
            "label": "Column",
            "table_type": None,
            "description": None,
            "certified": None,
            "parent_id": None,
            "breadcrumbs": [],
            "synonyms": [],
        },
        {
            "id": "term-syn",
            "name": "Cluster Passport",
            "label": "Term",
            "table_type": None,
            "description": None,
            "certified": "pending",
            "parent_id": None,
            "breadcrumbs": [],
            "synonyms": ["Customer"],
        },
    ]
    result = global_search(
        search_term="Customer",
        text_match_option="contains",
        objects=None,
        include_description=True,
        include_synonyms=True,
    )
    ids = [item["id"] for item in result["data"]]
    assert "term-syn" in ids
    assert len(result["data"]) == 3
    assert [i["name"].lower() for i in result["data"]] == sorted(
        i["name"].lower() for i in result["data"]
    )


def _synonym_only_term(index: int) -> dict[str, Any]:
    return {
        "id": f"term-{index}",
        "name": f"Cluster Passport {index}",
        "label": "Term",
        "table_type": None,
        "description": None,
        "certified": "pending",
        "parent_id": None,
        "breadcrumbs": [],
        "synonyms": ["Customer"],
    }


def _name_hit_column(index: int) -> dict[str, Any]:
    return {
        "id": f"col-{index}",
        "name": f"customer_{index}",
        "label": "Column",
        "table_type": None,
        "description": None,
        "certified": None,
        "parent_id": None,
        "breadcrumbs": [],
        "synonyms": [],
    }


@patch("auto_ontology.server.search.service.search_dal.LIST_LIMIT", 4)
@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_synonym_rescue_cannot_evict_the_whole_page(fetch: MagicMock) -> None:
    """Aliases get a bounded share of the page, not all of it.

    Unbounded, the rescue swaps one name hit out per alias-only Term and walks
    the page from the worst-ranked end to index 0 — so the exact match the user
    typed disappears behind a page of Terms whose names look nothing like it.
    """
    fetch.return_value = [
        {
            "id": "col-exact",
            "name": "customer",
            "label": "Column",
            "table_type": None,
            "description": None,
            "certified": None,
            "parent_id": None,
            "breadcrumbs": [],
            "synonyms": [],
        },
        *(_name_hit_column(index) for index in range(3)),
        *(_synonym_only_term(index) for index in range(6)),
    ]
    result = global_search(
        search_term="Customer",
        text_match_option="contains",
        objects=None,
        include_description=True,
        include_synonyms=True,
    )
    ids = [item["id"] for item in result["data"]]
    assert len(ids) == 4
    assert "col-exact" in ids
    assert sum(1 for item in result["data"] if item["synonyms"]) == 1


@patch("auto_ontology.server.search.service.search_dal.LIST_LIMIT", 20)
@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_synonym_rescue_claims_only_its_share_of_the_page(fetch: MagicMock) -> None:
    """The bound is a share of the page, not the one slot ``max`` guarantees.

    At a page of four the budget floors at 1 either way, so that size cannot
    tell a proportion from a constant. Twenty can: 25 name hits and 10
    alias-only Terms have to come back as 18 and 2.
    """
    fetch.return_value = [
        *(_name_hit_column(index) for index in range(25)),
        *(_synonym_only_term(index) for index in range(10)),
    ]
    result = global_search(
        search_term="Customer",
        text_match_option="contains",
        objects=None,
        include_description=True,
        include_synonyms=True,
    )
    assert len(result["data"]) == 20
    assert "col-0" in {item["id"] for item in result["data"]}
    assert sum(1 for item in result["data"] if item["synonyms"]) == 2


@patch("auto_ontology.server.search.service.search_dal.fetch_global_search")
def test_an_unmatched_alias_does_not_claim_the_middle_rank(fetch: MagicMock) -> None:
    """``rank_key``'s middle bucket is a *matching* alias, not the presence of one.

    ``rank_key`` tests ``item["synonyms"]`` for truth, which reads like "has any
    alias". It is not, and only because ``_normalize_item`` has already reduced
    that list to the aliases this query matched. That reduction is the whole
    reason this function agrees with ``search._list_rank``, which asks Postgres
    for ``synonym_hit``. Lose it and every aliased Term outranks every
    description hit here while Postgres still ranks them below — and the cap
    then drops rows the count tab reports.

    Both rows below match on description alone, so the shorter name has to win.
    """
    fetch.return_value = [
        {
            "id": "term-aliased",
            "name": "zzzzzzzz",
            "label": "Term",
            "table_type": None,
            "description": "mentions customer in passing",
            "certified": "pending",
            "breadcrumbs": [],
            "synonyms": ["Totally Unrelated"],
        },
        {
            "id": "col-short",
            "name": "zz",
            "label": "Column",
            "table_type": None,
            "description": "mentions customer in passing",
            "certified": None,
            "breadcrumbs": [],
            "synonyms": [],
        },
    ]
    result = global_search(
        search_term="Customer",
        text_match_option="contains",
        objects=None,
        include_description=True,
        include_synonyms=True,
    )
    assert [item["id"] for item in result["data"]] == ["col-short", "term-aliased"]
    assert result["data"][1]["synonyms"] == []


def test_attribute_filters_reach_the_dal_validated() -> None:
    with patch("auto_ontology.server.search.service.search_dal") as dal:
        dal.search_tokens.side_effect = lambda term: term.split()
        dal.fetch_global_search.return_value = []
        dal.LIST_LIMIT = 200
        global_search(
            search_term="revenue",
            text_match_option="contains",
            objects=None,
            include_description=False,
            include_synonyms=True,
            narrowing={"owners": ["u1"], "conflicted": True},
        )
    narrow = dal.fetch_global_search.call_args.kwargs["narrow"]
    assert narrow.owners == ("u1",)
    assert narrow.conflicted is True


def test_an_unknown_attribute_filter_value_is_a_validation_error() -> None:
    with pytest.raises(SearchValidationError, match="modified"):
        global_search_count(
            search_term="revenue",
            text_match_option="contains",
            objects=None,
            include_description=False,
            include_synonyms=True,
            narrowing={"modified": "yesterday"},
        )


def test_an_empty_term_searches_by_filter_alone() -> None:
    with patch("auto_ontology.server.search.service.search_dal") as dal:
        dal.fetch_global_search.return_value = []
        dal.LIST_LIMIT = 200
        global_search(
            search_term="  ",
            text_match_option="contains",
            objects=None,
            include_description=False,
            include_synonyms=True,
            narrowing={"conflicted": True},
        )
    assert dal.fetch_global_search.call_args.args[0] == []


def test_a_rule_cannot_replay_an_empty_term() -> None:
    with pytest.raises(SearchValidationError):
        match_selects(
            search_term="",
            text_match_option="contains",
            objects=None,
            include_description=False,
            include_synonyms=True,
        )


def test_name_key_orders_a_to_z_ignoring_case_and_breaking_ties_by_id() -> None:
    from auto_ontology.server.search.service import _name_key

    items = [
        {"id": "3", "name": "beta"},
        {"id": "2", "name": "Alpha"},
        {"id": "1", "name": "alpha"},
    ]
    items.sort(key=_name_key)
    assert [i["id"] for i in items] == ["1", "2", "3"]
