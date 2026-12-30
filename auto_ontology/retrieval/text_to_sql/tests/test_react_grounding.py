# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The GROUNDING block ``retrieve`` opens with: what the question's phrases map to."""

from types import SimpleNamespace
from typing import Any

import pytest

from auto_ontology.retrieval.text_to_sql.react import catalog as tool
from auto_ontology.retrieval.text_to_sql.react import grounding, loop, prompts
from auto_ontology.retrieval.text_to_sql.react import siblings
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.grounding import (
    GivenLine,
    MergedGrounding,
    QuestionPhrase,
    QuestionPhrases,
)
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import SQLiteConnector

QUESTION = (
    "Count how many rooms with a square footage greater than 100 are used as "
    '"RESEARCH CENTER" and are located in the Stata building.'
)

DETAIL = {
    "id": "t-detail",
    "name": "SPACE_DETAIL",
    "schema_name": None,
    "database_name": "mit",
    "description": "One row per room",
    "columns": [
        {"id": "c-detail-key", "name": "SPACE_DETAIL_KEY", "data_type": "TEXT"},
        {"name": "ROOM_NUMBER", "data_type": "TEXT"},
        {"name": "ROOM_SQUARE_FOOTAGE", "data_type": "INTEGER"},
        {
            "name": "BUILDING_KEY",
            "data_type": "TEXT",
            "value_notes": "32 is the Stata building (Ray and Maria Stata Center)",
        },
        {
            "name": "BUILDING_NAME",
            "data_type": "TEXT",
            "sample_values": ["Building 10", "Building 7"],
            "sample_values_complete": False,
        },
        {"name": "SPACE_USAGE_KEY", "data_type": "TEXT"},
    ],
}
USAGE = {
    "id": "t-usage",
    "name": "SPACE_USAGE",
    "schema_name": None,
    "database_name": "mit",
    "columns": [
        {"id": "c-usage-key", "name": "SPACE_USAGE_KEY", "data_type": "TEXT"},
        {
            "name": "SPACE_USAGE",
            "data_type": "TEXT",
            "sample_values": ["OFFICE", "RESEARCH CENTER", "CLASSROOM"],
            "sample_values_complete": True,
        },
    ],
}
TABLES = {t["id"]: t for t in (DETAIL, USAGE)}

ROOM_TERM = {"id": "term-room", "label": "Term", "name": "Room", "score": 0.2}
ROOM_NUMBER = {"id": "a-room", "label": "ColumnAttribute", "name": "Room", "score": 0.3}
SQUARE_FOOTAGE = {
    "id": "a-sqft",
    "label": "ColumnAttribute",
    "name": "Square footage",
    "certified": True,
    "score": 0.1,
}
BUILDING = {
    "id": "a-bldg",
    "label": "ColumnAttribute",
    "name": "Building",
    "score": 0.4,
}
BUILDING_NAME = {
    "id": "a-bldg-name",
    "label": "ColumnAttribute",
    "name": "Building name",
    "score": 0.41,
}
ATTRIBUTE_COLUMNS = {
    "a-room": {"col_name": "ROOM_NUMBER", "table_id": "t-detail"},
    "a-sqft": {"col_name": "ROOM_SQUARE_FOOTAGE", "table_id": "t-detail"},
    "a-bldg": {"col_name": "BUILDING_KEY", "table_id": "t-detail"},
    "a-bldg-name": {"col_name": "BUILDING_NAME", "table_id": "t-detail"},
}
USAGE_TERM = {"id": "term-usage", "label": "Term", "name": "Space usage", "score": 0.6}
MEANING: dict[str, list[dict]] = {
    "rooms": [ROOM_TERM],
    "square footage": [SQUARE_FOOTAGE],
    "RESEARCH CENTER": [USAGE_TERM],
    "Stata building": [BUILDING],
    "room number": [ROOM_NUMBER],
}
TERM_TABLES = {"term-room": "t-detail", "term-usage": "t-usage"}
PHRASES = [
    QuestionPhrase(phrase="rooms", role="entity"),
    QuestionPhrase(phrase="square footage", role="attribute"),
    QuestionPhrase(phrase="RESEARCH CENTER", role="value"),
    QuestionPhrase(phrase="Stata building", role="value"),
]
JOIN = [
    {
        "source_table": "SPACE_DETAIL",
        "source_column": "SPACE_USAGE_KEY",
        "target_table": "SPACE_USAGE",
        "target_column": "SPACE_USAGE_KEY",
    }
]


class Extractor:
    """Stands in for the structured-output call, counting how often it is made."""

    def __init__(self, phrases: list[QuestionPhrase]):
        self.phrases = phrases
        self.calls = 0

    def __call__(self, llm: Any, messages: list, schema: type) -> QuestionPhrases:
        self.calls += 1
        return QuestionPhrases(phrases=self.phrases)


@pytest.fixture
def extractor(monkeypatch: pytest.MonkeyPatch) -> Extractor:
    found = Extractor(PHRASES)
    monkeypatch.setattr(grounding, "invoke_with_structured_output", found)
    return found


@pytest.fixture(autouse=True)
def catalog(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """Stub every data-access call ``retrieve`` makes, recording the joins asked."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING", "true")
    # The phrase path; the tests of the search-result path turn it back on.
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING_MERGE_EVIDENCE", "false")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_SIBLINGS", "false")
    seen: dict[str, list] = {"join": [], "tables": []}

    def meaning(
        retriever: object, query: str, *_args: Any, **_kwargs: Any
    ) -> list[dict]:
        return [dict(h) for h in MEANING.get(query, [])]

    def tables(ids: list[str]) -> list[dict]:
        seen["tables"].append(list(ids))
        return [TABLES[i] for i in ids if i in TABLES]

    def join(anchor: str, dest: str) -> list[dict]:
        seen["join"].append((anchor, dest))
        return [dict(h) for h in JOIN]

    monkeypatch.setattr(tool, "get_semantic_objects_retriever", lambda: object())
    monkeypatch.setattr(tool, "get_data_objects_retriever", lambda: object())
    monkeypatch.setattr(tool, "_get_candidates_information", meaning)
    monkeypatch.setattr(tool, "fetch_global_search", lambda *a, **k: [])
    monkeypatch.setattr(tool, "fetch_semantic_coverage", lambda *a: (set(), set()))
    monkeypatch.setattr(tool, "fetch_schema_ids_for_database", lambda _db: [])
    monkeypatch.setattr(tool, "expand_info", lambda _ids: {})
    monkeypatch.setattr(tool, "fetch_tables_by_ids", tables)
    monkeypatch.setattr(tool, "fetch_composite_foreign_keys", lambda _ids: [])
    monkeypatch.setattr(tool, "find_join_path", join)
    monkeypatch.setattr(
        tool,
        "fetch_attr_column_contexts",
        lambda ids, **_: {
            i: ATTRIBUTE_COLUMNS[i] for i in ids if i in ATTRIBUTE_COLUMNS
        },
    )
    monkeypatch.setattr(
        tool,
        "fetch_term_table_pairs",
        lambda term_ids, **_: [
            {"term_id": t, "table_id": TERM_TABLES[t], "path": "REPRESENTS"}
            for t in term_ids
            if t in TERM_TABLES
        ],
    )
    monkeypatch.setattr(tool, "fetch_notes_for_tables", lambda ids: {})
    monkeypatch.setattr(siblings, "fetch_table_column_names", lambda _db: [])
    return seen


def _ctx(**kwargs: Any) -> ToolContext:
    return ToolContext(
        connectors=kwargs.pop("connectors", []),
        database_name="mit",
        question=QUESTION,
        prediction_llm=SimpleNamespace(with_structured_output=lambda *a, **k: None),
        **kwargs,
    )


def _block(text: str) -> str:
    """The GROUNDING block of a ``retrieve`` result, up to the next block."""
    assert text.startswith(grounding.HEADER), text
    return text.split("\n\n")[0]


# Extraction


def test_a_phrase_not_in_the_question_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        grounding,
        "invoke_with_structured_output",
        Extractor(
            [
                QuestionPhrase(phrase="Square  Footage", role="attribute"),
                QuestionPhrase(phrase="square footage", role="attribute"),
                QuestionPhrase(phrase="floor area", role="attribute"),
            ]
        ),
    )
    llm = SimpleNamespace(with_structured_output=lambda *a, **k: None)

    phrases = grounding.extract_phrases(llm, QUESTION)

    assert [p.phrase for p in phrases] == ["Square  Footage"]


def test_no_phrases_without_a_structured_output_model(extractor: Extractor) -> None:
    assert grounding.extract_phrases(object(), QUESTION) == []
    assert extractor.calls == 0


# Resolution


def test_each_phrase_says_what_it_maps_to_and_what_backs_it(
    extractor: Extractor,
) -> None:
    block = _block(tool.retrieve(_ctx(), "rooms"))

    assert "Tables: SPACE_DETAIL, SPACE_USAGE" in block
    assert '"rooms": SPACE_DETAIL [inferred]' in block
    assert '"square footage": SPACE_DETAIL.ROOM_SQUARE_FOOTAGE [certified]' in block
    assert (
        "\"RESEARCH CENTER\": SPACE_USAGE.SPACE_USAGE = 'RESEARCH CENTER' "
        "[sample values, complete]"
    ) in block


def test_a_value_named_only_in_a_note_points_at_the_note(
    extractor: Extractor,
) -> None:
    block = _block(tool.retrieve(_ctx(), "rooms"))

    assert (
        '"Stata building": SPACE_DETAIL.BUILDING_KEY '
        "(32 is the Stata building (Ray and Maria Stata Center)) [value notes]"
    ) in block


def test_a_value_stored_in_two_columns_is_ambiguous() -> None:
    usage = {
        **USAGE,
        "columns": [
            *USAGE["columns"],
            {"name": "OLD_USAGE", "sample_values": ["research center"]},
        ],
    }

    candidates = grounding.catalog_values("RESEARCH CENTER", [usage])
    resolution = grounding.Resolution("RESEARCH CENTER", "value", candidates)

    assert resolution.ambiguous
    assert resolution.line().startswith('"RESEARCH CENTER": AMBIGUOUS - ')
    assert "SPACE_USAGE.OLD_USAGE = 'research center'" in resolution.line()


def test_a_second_column_scoring_close_to_the_first_is_ambiguous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(MEANING, "building", [BUILDING, BUILDING_NAME])
    monkeypatch.setattr(
        grounding,
        "invoke_with_structured_output",
        Extractor([QuestionPhrase(phrase="building", role="attribute")]),
    )

    block = _block(tool.retrieve(_ctx(), "rooms"))

    assert (
        '"building": AMBIGUOUS - SPACE_DETAIL.BUILDING_KEY [inferred] | '
        "SPACE_DETAIL.BUILDING_NAME [inferred]"
    ) in block


def test_a_phrase_that_matches_nothing_is_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        grounding,
        "invoke_with_structured_output",
        Extractor(
            [
                QuestionPhrase(phrase="rooms", role="entity"),
                QuestionPhrase(phrase="located", role="condition"),
            ]
        ),
    )

    block = _block(tool.retrieve(_ctx(), "rooms"))

    assert 'Unresolved: "located"' in block


def test_the_question_is_read_once_per_episode(extractor: Extractor) -> None:
    ctx = _ctx()
    tool.retrieve(ctx, "rooms")
    tool.retrieve(ctx, "square footage")

    assert extractor.calls == 1


# Probe


def _probe_ctx() -> ToolContext:
    connector = SQLiteConnector(
        "CREATE TABLE SPACE_DETAIL (SPACE_DETAIL_KEY TEXT, ROOM_NUMBER TEXT, "
        "ROOM_SQUARE_FOOTAGE INTEGER, BUILDING_KEY TEXT, BUILDING_NAME TEXT, "
        "SPACE_USAGE_KEY TEXT);"
        "INSERT INTO SPACE_DETAIL VALUES "
        "('d1', '32-123', 150, '32', 'Ray and Maria Stata Center', 'u1');"
    )
    connector.database_name = "mit"
    return _ctx(connectors=[connector])


def test_the_probe_is_off_unless_its_flag_is_on() -> None:
    ctx = _probe_ctx()

    assert grounding.probe_values(ctx, "Stata", [DETAIL]) == []
    assert ctx.connectors[0].executed == []


def test_the_probe_finds_a_stored_spelling_without_counting_a_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING_PROBE", "true")
    ctx = _probe_ctx()
    detail = {
        **DETAIL,
        "columns": [c for c in DETAIL["columns"] if c["name"] == "BUILDING_NAME"],
    }

    found = grounding.probe_values(ctx, "stata center", [detail])

    assert found == [
        grounding.Candidate(
            "SPACE_DETAIL", "BUILDING_NAME", "Ray and Maria Stata Center", "probe"
        )
    ]
    assert ctx.sql_runs == 0
    sql = ctx.connectors[0].executed[0]
    assert "LIKE '%stata center%'" in sql and "LIMIT 5" in sql


def test_the_probe_reads_no_more_columns_than_its_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING_PROBE", "true")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_GROUNDING_PROBE_COLUMNS", "1")
    ctx = _probe_ctx()

    grounding.probe_values(ctx, "nowhere", [DETAIL])
    grounding.probe_values(ctx, "nowhere", [DETAIL])
    grounding.probe_values(ctx, "elsewhere", [DETAIL])

    assert len(ctx.connectors[0].executed) == 1
    assert ctx.probes_left == 0


def test_the_probe_passes_its_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING_PROBE", "true")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING_PROBE_TIMEOUT_S", "2")
    timeouts: list[float | None] = []

    def execute(connector: Any, sql: str, *, kind: str, timeout_s: float) -> Any:
        timeouts.append(timeout_s)
        raise TimeoutError("too slow")

    monkeypatch.setattr(grounding, "execute_chat_sql", execute)

    assert grounding.probe_values(_probe_ctx(), "stata", [DETAIL]) == []
    assert timeouts and set(timeouts) == {2}


def test_the_probe_does_not_run_where_queries_are_charged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING_PROBE", "true")
    ctx = _probe_ctx()
    ctx.cost_status = lambda: "BUDGET 3"

    assert grounding.probe_values(ctx, "stata", [DETAIL]) == []
    assert ctx.connectors[0].executed == []


def test_a_value_profiling_missed_is_found_by_the_probe_in_retrieve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING_PROBE", "true")
    unnoted = {
        **DETAIL,
        "columns": [{**c, "value_notes": None} for c in DETAIL["columns"]],
    }
    monkeypatch.setitem(TABLES, "t-detail", unnoted)
    monkeypatch.setattr(
        grounding,
        "invoke_with_structured_output",
        Extractor(
            [
                QuestionPhrase(phrase="rooms", role="entity"),
                QuestionPhrase(phrase="Stata", role="value"),
            ]
        ),
    )
    ctx = _probe_ctx()
    ctx.question = "rooms in Stata"

    block = _block(tool.retrieve(ctx, "rooms"))

    assert (
        "\"Stata\": SPACE_DETAIL.BUILDING_NAME = 'Ray and Maria Stata Center' [probe]"
    ) in block


# In retrieve


def test_grounding_comes_first_with_the_join_keys(extractor: Extractor) -> None:
    text = tool.retrieve(_ctx(), "rooms")

    block = _block(text)
    assert (
        "Join keys:\n  SPACE_DETAIL.SPACE_USAGE_KEY = SPACE_USAGE.SPACE_USAGE_KEY"
        in block
    )
    assert "TABLE SPACE_DETAIL" in text.split(block, 1)[1]


def test_a_join_grounding_showed_is_not_repeated_as_a_join_line(
    extractor: Extractor,
) -> None:
    ctx = _ctx()
    first = tool.retrieve(ctx, "rooms")
    second = tool.retrieve(ctx, "square footage")

    assert "JOIN SPACE_DETAIL" not in first
    assert "JOIN SPACE_DETAIL" not in second
    assert frozenset(("t-detail", "t-usage")) in ctx.joined_pairs
    assert ctx.was_shown(None, "SPACE_USAGE")


def test_a_later_call_does_not_repeat_what_grounding_showed(
    extractor: Extractor,
) -> None:
    ctx = _ctx()
    tool.retrieve(ctx, "rooms")

    second = tool.retrieve(ctx, "room number")

    assert grounding.HEADER not in second


def test_a_later_query_naming_a_phrase_shows_its_line_once_more(
    extractor: Extractor,
) -> None:
    ctx = _ctx()
    tool.retrieve(ctx, "rooms")

    again = tool.retrieve(ctx, "square footage")
    third = tool.retrieve(ctx, "square footage")

    assert '"square footage": SPACE_DETAIL.ROOM_SQUARE_FOOTAGE' in _block(again)
    assert "Tables:" not in _block(again)
    assert grounding.HEADER not in third


def test_the_short_form_is_used_when_the_full_block_does_not_fit(
    extractor: Extractor, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx()
    full = grounding.render(tool._ground(ctx), set()).full
    ctx.grounding = None
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", str(len(full) - 1))

    text = tool.retrieve(ctx, "rooms")

    assert text.startswith(grounding.HEADER + " (shortened to fit)")
    assert "Column mapping" not in text and "Values:" in text
    assert frozenset(("t-detail", "t-usage")) not in ctx.joined_pairs


def test_grounding_failing_leaves_the_search_result(
    extractor: Extractor, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_ctx: ToolContext) -> None:
        raise RuntimeError("catalog down")

    monkeypatch.setattr(tool, "_ground", broken)

    text = tool.retrieve(_ctx(), "rooms")

    assert text.startswith("TABLE SPACE_DETAIL")


def test_without_the_flag_retrieve_is_unchanged(
    extractor: Extractor, monkeypatch: pytest.MonkeyPatch
) -> None:
    on = tool.retrieve(_ctx(), "rooms")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING", "false")
    off_ctx = _ctx()

    off = tool.retrieve(off_ctx, "rooms")

    assert grounding.HEADER not in off
    assert off == on.split("\n\n", 1)[1]
    assert extractor.calls == 1
    assert off_ctx.grounding is None


def test_an_episode_that_writes_no_sql_is_not_grounded(extractor: Extractor) -> None:
    text = tool.retrieve(_ctx(calculation_answers=False), "rooms")

    assert grounding.HEADER not in text
    assert extractor.calls == 0


# Evidence

EVIDENCE = """Tables: SPACE_DETAIL, SPACE_USAGE

Join keys:
- SPACE_DETAIL.SPACE_USAGE_KEY = SPACE_USAGE.SPACE_USAGE_KEY

Column mapping:
- "Stata building": SPACE_DETAIL.BUILDING_KEY

Domain knowledge:
- "Stata building" is predicated by "TABLE.BUILDING_KEY = '32'"

Sub-questions:
1. Count the rooms."""


class Merger(Extractor):
    """Answers the phrase call as :class:`Extractor`, and the merge with *merged*."""

    def __init__(self, merged: MergedGrounding | None):
        super().__init__(PHRASES)
        self.merged = merged
        self.merges: list[list] = []

    def __call__(self, llm: Any, messages: list, schema: type) -> Any:
        if schema is MergedGrounding:
            self.merges.append(messages)
            return self.merged
        return super().__call__(llm, messages, schema)


MERGED = MergedGrounding(
    keep=["t1", "P1", "X9"],
    given=[
        GivenLine(section="Tables", text="SPACE_DETAIL, SPACE_USAGE"),
        GivenLine(
            section="Join keys",
            text="- SPACE_DETAIL.SPACE_USAGE_KEY = SPACE_USAGE.SPACE_USAGE_KEY",
        ),
        GivenLine(
            section="Column mapping",
            text='"Stata building": SPACE_DETAIL.BUILDING_KEY',
        ),
        GivenLine(
            section="Domain knowledge",
            text='"Stata building" is predicated by "TABLE.BUILDING_KEY = \'32\'"',
        ),
        GivenLine(section="Values", text='"Stata building": BUILDING_NAME = Stata'),
    ],
)


def _merger(monkeypatch: pytest.MonkeyPatch, merged: MergedGrounding | None) -> Merger:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING_MERGE_EVIDENCE", "true")
    found = Merger(merged)
    monkeypatch.setattr(grounding, "invoke_with_structured_output", found)
    return found


def test_with_evidence_the_search_result_is_merged_and_no_phrase_is_searched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    merger = _merger(monkeypatch, MERGED)
    searched: list[str] = []
    monkeypatch.setattr(
        tool,
        "_phrase_hits",
        lambda _ctx, phrase: searched.append(phrase) or ([], set()),
    )

    block = _block(tool.retrieve(_ctx(evidence=EVIDENCE), "rooms"))

    note = "(32 is the Stata building (Ray and Maria Stata Center)) [value notes]"
    assert merger.merges[0][1].content.endswith(
        "CATALOG:\nT1: SPACE_DETAIL — One row per room\n"
        f'P1: "BUILDING_KEY": SPACE_DETAIL.BUILDING_KEY {note}'
    )
    assert block.split("\n")[1:] == [
        "Tables: SPACE_DETAIL, SPACE_USAGE",
        "Join keys:",
        "  SPACE_DETAIL.SPACE_USAGE_KEY = SPACE_USAGE.SPACE_USAGE_KEY [given]",
        "Column mapping:",
        '  "Stata building": SPACE_DETAIL.BUILDING_KEY [given]',
        "Values:",
        f'  "BUILDING_KEY": SPACE_DETAIL.BUILDING_KEY {note}',
        "Domain knowledge:",
        '  "Stata building" is predicated by "TABLE.BUILDING_KEY = \'32\'" [given]',
    ]
    assert merger.calls == 0
    assert searched == []


def test_a_column_the_evidence_names_shows_its_stored_values() -> None:
    ctx = _ctx(evidence='Column mapping:\n- "RESEARCH CENTER": SPACE_USAGE.SPACE_USAGE')

    found = tool._found_grounding(ctx, tool._Found([USAGE], [], []))

    assert [r.line() for r in found.resolutions] == [
        "\"SPACE_USAGE\": SPACE_USAGE.SPACE_USAGE (values: 'OFFICE', "
        "'RESEARCH CENTER', 'CLASSROOM') [sample values, complete]"
    ]


def test_a_column_the_evidence_only_selects_shows_no_values() -> None:
    ctx = _ctx(
        evidence='Column mapping:\n- "usage": SPACE_USAGE.SPACE_USAGE\n'
        "Join keys:\n- SPACE_DETAIL.BUILDING_NAME = SPACE_USAGE.SPACE_USAGE"
    )

    found = tool._found_grounding(ctx, tool._Found([DETAIL, USAGE], [], []))

    assert found.resolutions == []


def test_a_column_the_evidence_compares_with_a_value_shows_its_values() -> None:
    ctx = _ctx(
        evidence="Domain knowledge:\n- \"Building 7\": TABLE.BUILDING_NAME = '7'"
    )

    found = tool._found_grounding(ctx, tool._Found([DETAIL], [], []))

    assert [r.line() for r in found.resolutions] == [
        "\"BUILDING_NAME\": SPACE_DETAIL.BUILDING_NAME (values: 'Building 10', "
        "'Building 7') [sample values]"
    ]


def test_the_tables_the_evidence_names_lead_the_first_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _merger(monkeypatch, MERGED)
    rows = {"space_detail": "t-detail", "space_usage": "t-usage"}
    monkeypatch.setattr(
        tool,
        "fetch_global_search",
        lambda tokens, types, **_: (
            [{"id": rows[tokens[0]], "label": "Table", "name": tokens[0].upper()}]
            if "Table" in types and tokens[0] in rows
            else []
        ),
    )

    text = tool.retrieve(_ctx(evidence=EVIDENCE), "rooms")

    usage = text.index("TABLE SPACE_USAGE")
    assert text.index("TABLE SPACE_DETAIL") < usage
    assert "SPACE_USAGE varchar" in text[usage:] or "SPACE_USAGE TEXT" in text[usage:]


def test_a_hint_not_in_the_evidence_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _merger(monkeypatch, MERGED)

    block = _block(tool.retrieve(_ctx(evidence=EVIDENCE), "rooms"))

    assert "BUILDING_NAME = Stata" not in block
    assert "Sub-questions" not in block


def test_a_table_the_evidence_names_bare_keeps_its_catalog_name() -> None:
    found = grounding.Grounding(
        tables=[("dw", "SPACE_USAGE")],
        given=[("Tables", "SPACE_DETAIL, space_usage")],
    )

    full = grounding.render(found, set()).full

    assert "Tables: SPACE_DETAIL, dw.SPACE_USAGE" in full


def test_a_failed_merge_leaves_no_block_and_searches_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    merger = _merger(monkeypatch, None)

    text = tool.retrieve(_ctx(evidence=EVIDENCE), "rooms")

    assert text.startswith("TABLE SPACE_DETAIL")
    assert merger.calls == 0


def test_without_evidence_the_search_result_is_narrowed_and_nothing_more_searched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    merger = _merger(monkeypatch, MergedGrounding(keep=["T1", "P1"]))
    searched: list[str] = []
    monkeypatch.setattr(
        tool,
        "_phrase_hits",
        lambda _ctx, phrase: searched.append(phrase) or ([], set()),
    )

    block = _block(tool.retrieve(_ctx(), "RESEARCH CENTER"))

    system, user = merger.merges[0]
    assert "Leave given empty" in system.content
    assert "EVIDENCE" not in user.content
    assert block.split("\n")[1:] == [
        "Tables: SPACE_USAGE",
        "Values:",
        "  \"SPACE_USAGE\": SPACE_USAGE.SPACE_USAGE (values: 'RESEARCH CENTER', "
        "'OFFICE', 'CLASSROOM') [sample values, complete]",
    ]
    assert merger.calls == 0
    assert searched == []


def test_only_a_value_the_merge_finds_nothing_for_is_searched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    merger = _merger(
        monkeypatch,
        MergedGrounding(
            keep=["T1"],
            lookup=[
                QuestionPhrase(phrase="Stata building", role="value"),
                QuestionPhrase(phrase="square footage", role="attribute"),
                QuestionPhrase(phrase="floor area", role="value"),
            ],
        ),
    )
    searched: list[str] = []
    phrase_hits = tool._phrase_hits
    monkeypatch.setattr(
        tool,
        "_phrase_hits",
        lambda ctx, phrase: searched.append(phrase) or phrase_hits(ctx, phrase),
    )

    block = _block(tool.retrieve(_ctx(), "RESEARCH CENTER"))

    assert searched == ["Stata building"]
    assert merger.calls == 0
    assert '"Stata building": SPACE_DETAIL.BUILDING_KEY' in block


def test_a_table_only_the_question_finds_is_offered_and_kept_in_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    merger = _merger(monkeypatch, MergedGrounding(keep=["T1", "T2"]))
    monkeypatch.setitem(MEANING, QUESTION, [USAGE_TERM])

    text = tool.retrieve(_ctx(), "rooms")

    catalog = merger.merges[0][1].content
    assert "CATALOG:\nT1: SPACE_DETAIL — One row per room\nT2: SPACE_USAGE\n" in catalog
    assert "SPACE_USAGE.SPACE_USAGE (values: 'RESEARCH CENTER'" in catalog
    block = _block(text)
    assert "Tables: SPACE_DETAIL, SPACE_USAGE" in block
    assert "SPACE_DETAIL.SPACE_USAGE_KEY = SPACE_USAGE.SPACE_USAGE_KEY" in block
    assert "TABLE SPACE_USAGE" in text


def test_a_kept_candidate_leads_the_tables_it_is_shown_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _merger(monkeypatch, MergedGrounding(keep=["T2"]))
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TABLES_PER_RETRIEVE", "1")
    monkeypatch.setitem(MEANING, QUESTION, [USAGE_TERM])

    text = tool.retrieve(_ctx(), "rooms")

    assert text.index("TABLE SPACE_USAGE") < text.index("SPACE_DETAIL")
    assert "TABLE SPACE_DETAIL" not in text


def test_a_candidate_the_merge_drops_is_not_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _merger(monkeypatch, MergedGrounding(keep=["T1"]))
    monkeypatch.setitem(MEANING, QUESTION, [USAGE_TERM])

    text = tool.retrieve(_ctx(), "rooms")

    assert "TABLE SPACE_USAGE" not in text
    assert "TABLE SPACE_DETAIL" in text


def test_a_table_a_join_route_crosses_is_offered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    merger = _merger(monkeypatch, MergedGrounding(keep=["T3"]))
    building = {
        "id": "t-building",
        "name": "BUILDING",
        "schema_name": None,
        "database_name": "mit",
        "description": "One row per building",
        "columns": [{"id": "c-building-key", "name": "BUILDING_KEY"}],
    }
    monkeypatch.setitem(TABLES, "t-building", building)
    monkeypatch.setitem(MEANING, "rooms and usage", [ROOM_TERM, USAGE_TERM])
    monkeypatch.setattr(
        tool,
        "find_join_path",
        lambda *_: [
            {
                "source_table": "SPACE_DETAIL",
                "source_column": "BUILDING_KEY",
                "target_table": "BUILDING",
                "target_column": "BUILDING_KEY",
            },
            {
                "source_table": "BUILDING",
                "source_column": "BUILDING_KEY",
                "target_table": "SPACE_USAGE",
                "target_column": "BUILDING_KEY",
            },
        ],
    )
    monkeypatch.setattr(
        tool,
        "fetch_global_search",
        lambda tokens, types, **_: (
            [{"id": "t-building", "label": "Table", "name": "BUILDING"}]
            if "Table" in types and tokens == ["building"]
            else []
        ),
    )

    text = tool.retrieve(_ctx(), "rooms and usage")

    assert "T3: BUILDING — One row per building" in merger.merges[0][1].content
    assert "TABLE BUILDING" in text


def test_with_no_candidate_tables_the_question_is_not_searched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    merger = _merger(monkeypatch, MergedGrounding(keep=["T1"]))
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING_CANDIDATE_TABLES", "0")
    monkeypatch.setitem(MEANING, QUESTION, [USAGE_TERM])

    text = tool.retrieve(_ctx(), "rooms")

    assert "SPACE_USAGE" not in merger.merges[0][1].content
    assert "TABLE SPACE_USAGE" not in text


def test_with_the_flag_off_the_phrases_are_resolved_even_with_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    merger = _merger(monkeypatch, MERGED)
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING_MERGE_EVIDENCE", "false")

    block = _block(tool.retrieve(_ctx(evidence=EVIDENCE), "rooms"))

    assert merger.merges == []
    assert '"rooms": SPACE_DETAIL [inferred]' in block


# Prompts


def test_the_rules_name_grounding_only_when_it_is_on() -> None:
    assert "GROUNDING" in prompts.interactive_rules(can_ask=True, grounding=True)
    assert "GROUNDING" not in prompts.interactive_rules(can_ask=True)
    assert "GROUNDING" not in prompts.interactive_rules(can_ask=False, grounding=True)


def test_the_episode_prompt_explains_grounding_only_when_it_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import AIMessage

    from auto_ontology.retrieval.text_to_sql.tests.react_fakes import ScriptedModel

    def system_prompt() -> str:
        model = ScriptedModel([AIMessage(content="")] * 3)
        loop.run_episode(model, ToolContext(connectors=[]), "q")
        return model.seen[0][0].content

    assert prompts.GROUNDING_RULES in system_prompt()
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GROUNDING", "false")
    assert prompts.GROUNDING_RULES not in system_prompt()
