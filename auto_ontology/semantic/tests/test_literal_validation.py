# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the publish-time check of description literals against the source.

The warehouse double is a real in-memory SQLite database, so the membership
probe runs as SQL, not as a mock of itself. The catalog side is handed to the
check as rows, the way the DAL fetch returns them.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

import pandas as pd
import pytest

from auto_ontology.semantic.literal_validation import (
    NOT_OBSERVED,
    OBSERVED,
    UNCHECKED,
    extract_explicit_literals,
    validate_description_literals,
)
from auto_ontology.connectors.base import (
    StatementCancelled,
    StatementTimeoutUnavailable,
)
from auto_ontology.utils.sql_identifiers import qualified_name

COE_STORED = "County Office of Education (COE)"
COE_PROSE = "County Office of Education"


@pytest.fixture(autouse=True)
def _reset_breaker() -> Any:
    """The sampling breaker is keyed by database name and outlives a test."""
    from auto_ontology.semantic.visit_enter import reset_sampling_breaker

    reset_sampling_breaker("bird_mini_dev")
    yield
    reset_sampling_breaker("bird_mini_dev")


@pytest.fixture(autouse=True)
def _no_pii_columns(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """No column is PII-tagged unless a test says otherwise.

    The real lookup reads the catalog store; these tests hand the check its
    columns directly, so the tag read is the one catalog touch to stub.
    """
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.pii_column_names",
        lambda columns: set(),
    )
    # No catalog columns beside the handed-in rows, so no identity is
    # ambiguous unless a test says otherwise.
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.fetch_column_identities",
        lambda database_name: [],
    )
    if request.node.name not in {
        "test_pii_rule_column_ids_evaluates_only_pii_rules",
        "test_pii_rule_column_ids_batches_the_id_filter",
    }:
        monkeypatch.setattr(
            "auto_ontology.semantic.literal_validation._pii_rule_column_ids",
            lambda column_ids: set(),
        )


class _SqliteWarehouse:
    """A connector over in-memory SQLite holding one ``schools`` table."""

    dialect = "sqlite"
    database_name = "bird_mini_dev"
    supports_statement_timeout = False

    def __init__(self, rows: list[str]) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute("CREATE TABLE schools (DOCType TEXT)")
        self.conn.executemany(
            "INSERT INTO schools VALUES (?)", [(row,) for row in rows]
        )
        self.statements: list[str] = []
        self.parameters: list[Any] = []

    def qualify(self, schema: str | None, table: str) -> str:
        return qualified_name(schema, table, dialect=self.dialect)

    def relation_in_ingest_scope(self, schema: str | None, table: str) -> bool:
        return True

    def execute(self, sql: str, parameters: Any = None) -> pd.DataFrame:
        self.statements.append(sql)
        self.parameters.append(parameters)
        return pd.read_sql_query(sql, self.conn, params=parameters)


def _column(
    description: str,
    *,
    sample_values: str | None = None,
    distinct_values: str | None = None,
    name: str = "DOCType",
    table: str = "schools",
    data_type: str = "text",
    attribute_name: str | None = None,
) -> dict[str, Any]:
    return {
        "column_id": f"c-{table}-{name}",
        "column_name": name,
        "description": description,
        "data_type": data_type,
        "sample_values": sample_values,
        "distinct_values": distinct_values,
        "table_id": f"t-{table}",
        "table_name": table,
        "schema_name": "main",
        "description_source": "attribute" if attribute_name else "column",
        "attribute_name": attribute_name,
    }


def _statuses(report: Any) -> dict[str, str]:
    return {finding.literal: finding.status for finding in report.findings}


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def test_extracts_single_quoted_literals_in_order() -> None:
    description = "Type of district, e.g. 'Elementary', 'County Office of Education'."
    assert extract_explicit_literals(description) == [
        "Elementary",
        "County Office of Education",
    ]


def test_extraction_ignores_prose_apostrophes_and_display_text() -> None:
    description = "The district's own label for a school's type."
    assert extract_explicit_literals(description) == []
    assert extract_explicit_literals("") == []
    assert extract_explicit_literals(None) == []


def test_extraction_keeps_spaces_inside_the_quoted_literal() -> None:
    """The spaces inside a span are part of the claim: ``' Active '`` is
    not ``'Active'`` — stripping it would report a value observed that no
    filter on the quoted text would match."""
    assert extract_explicit_literals("Status is ' Active '.") == [" Active "]
    assert extract_explicit_literals("Codes: '  '.") == []


# ---------------------------------------------------------------------------
# The COE regression: the prose spelling is not the stored literal
# ---------------------------------------------------------------------------


def test_coe_prose_spelling_is_flagged_not_observed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The 50-to-46-row failure: the description presents 'County Office of
    Education' as usable in SQL, but the column stores the (COE) spelling.

    The stored spelling rides in ``distinct_values``: profiling never
    persists a sample string longer than 30 characters, so the 32-character
    stored value can only reach the check through the distinct-value store,
    which caps the number of values, not their length.
    """
    warehouse = _SqliteWarehouse([COE_STORED, "Elementary School District"])
    column = _column(
        f"Type of district; use '{COE_PROSE}' in a filter to select them.",
        distinct_values=f'["{COE_STORED}"]',
    )
    with caplog.at_level(logging.WARNING):
        report = validate_description_literals(
            "bird_mini_dev", connector=warehouse, columns=[column]
        )
    assert _statuses(report) == {COE_PROSE: NOT_OBSERVED}
    assert any(
        "schools.DOCType" in record.getMessage()
        and "not observed" in record.getMessage()
        and COE_PROSE not in record.getMessage()
        for record in caplog.records
    )
    # The stored spelling, presented instead, is observed — settled by the
    # live probe, not by the distinct-value evidence alone.
    stored_column = _column(
        f"Type of district; '{COE_STORED}' is one value.",
        distinct_values=f'["{COE_STORED}"]',
    )
    statements_before = len(warehouse.statements)
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[stored_column]
    )
    assert _statuses(report) == {COE_STORED: OBSERVED}
    assert len(warehouse.statements) == statements_before + 1


def test_padded_literal_is_not_settled_by_the_unpadded_value() -> None:
    """The description quotes ``' Active '`` and the evidence holds
    ``'Active'``: the quoted value matches no rows, so it is not observed
    — the old strip() in extraction reported it observed without probing."""
    warehouse = _SqliteWarehouse(["Active"])
    column = _column(
        "Status is ' Active '.",
        distinct_values='["Active"]',
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {" Active ": NOT_OBSERVED}
    assert len(warehouse.statements) == 1


def test_padded_literal_is_settled_by_the_padded_value() -> None:
    """The reverse: the description quotes ``' Active '`` and the column
    holds exactly that — observed, settled by the live probe."""
    warehouse = _SqliteWarehouse([" Active "])
    column = _column(
        "Status is ' Active '.",
        distinct_values='[" Active "]',
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {" Active ": OBSERVED}
    assert len(warehouse.statements) == 1


# ---------------------------------------------------------------------------
# Stored evidence does not settle; the live probe decides
# ---------------------------------------------------------------------------


def test_literal_only_in_stored_evidence_is_probed_live() -> None:
    """Stored evidence carries no provenance or age: a value only the
    profile holds — stale, or written by an import — still issues a live
    probe, and reports not observed when the column no longer holds it."""
    warehouse = _SqliteWarehouse([])
    column = _column(
        "Status of the record, e.g. 'Banned'.",
        distinct_values='["Banned", "Active"]',
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Banned": NOT_OBSERVED}
    assert len(warehouse.statements) == 1


def test_evidence_settles_only_where_probing_is_impossible() -> None:
    """An unknown parameter style is a fixed limit: there the stored
    evidence still settles, and no probe is issued."""
    warehouse = _UnknownDialectWarehouse([])
    column = _column(
        "Status of the record, e.g. 'Banned'.",
        distinct_values='["Banned", "Active"]',
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Banned": OBSERVED}
    assert warehouse.statements == []


def test_literal_beyond_the_profile_sample_is_found_by_the_live_probe() -> None:
    """The stored value sits past row 1000, so no profile sample holds it; the
    live membership probe still finds it."""
    rows = ["Elementary School District"] * 1500 + [COE_STORED]
    warehouse = _SqliteWarehouse(rows)
    column = _column(
        f"Type of district; '{COE_STORED}' is one value.",
        sample_values='["Elementary School District"]',
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {COE_STORED: OBSERVED}
    assert len(warehouse.statements) == 1
    assert "IN (?)" in warehouse.statements[0]
    assert warehouse.parameters == [[COE_STORED]]


def test_unresolved_literals_are_batched_into_one_probe_per_column() -> None:
    warehouse = _SqliteWarehouse(["Active"])
    column = _column("Status, one of 'Active', 'Banned', 'Restricted'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {
        "Active": OBSERVED,
        "Banned": NOT_OBSERVED,
        "Restricted": NOT_OBSERVED,
    }
    assert len(warehouse.statements) == 1
    assert warehouse.parameters == [["Active", "Banned", "Restricted"]]


def test_column_and_attribute_rows_share_one_probe() -> None:
    """Thirty columns, each with a column description and one attribute
    description quoting the same literal: the physical column is probed
    once, not once per description, so all sixty findings settle inside
    the query budget instead of leaving ten unchecked."""
    warehouse = _ManyTablesWarehouse()
    columns: list[dict[str, Any]] = []
    for i in range(30):
        columns.append(_column("Status, e.g. 'Active'.", name="status", table=f"t{i}"))
        columns.append(
            _column(
                "Status, e.g. 'Active'.",
                name="status",
                table=f"t{i}",
                attribute_name="Status",
            )
        )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=columns
    )
    assert len(report.findings) == 60
    assert {finding.status for finding in report.findings} == {OBSERVED}
    assert len(warehouse.statements) == 30
    assert warehouse.parameters == [["Active"]] * 30


def test_column_and_attribute_rows_with_different_literals_share_one_probe() -> None:
    """The union case: the column description quotes 'Active' and the
    attribute description quotes 'Banned'. One probe carries both, and
    each finding lands on the row that quoted it."""
    warehouse = _SqliteWarehouse(["Active"])
    column = _column("Status, e.g. 'Active'.")
    attribute = _column(
        "Status, e.g. 'Banned'.",
        attribute_name="Status",
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column, attribute]
    )
    assert [
        (finding.literal, finding.status, finding.attribute_name)
        for finding in report.findings
    ] == [
        ("Active", OBSERVED, None),
        ("Banned", NOT_OBSERVED, "Status"),
    ]
    assert len(warehouse.statements) == 1
    assert warehouse.parameters == [["Active", "Banned"]]


def test_rows_without_a_column_id_are_probed_separately() -> None:
    """A row with no column_id never joins another column's probe: each
    is grouped alone, so both literals are still settled."""
    warehouse = _SqliteWarehouse(["Active"])
    first = _column("Status, e.g. 'Active'.")
    second = _column("Status, e.g. 'Banned'.", attribute_name="Status")
    del first["column_id"]
    del second["column_id"]
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[first, second]
    )
    assert _statuses(report) == {"Active": OBSERVED, "Banned": NOT_OBSERVED}
    assert len(warehouse.statements) == 2


# ---------------------------------------------------------------------------
# Unchecked: the probe could not run, and publishing still proceeds
# ---------------------------------------------------------------------------


class _FailingWarehouse(_SqliteWarehouse):
    def execute(self, sql: str, parameters: Any = None) -> pd.DataFrame:
        raise TimeoutError("warehouse did not answer")


def test_probe_failure_reports_unchecked_and_does_not_raise() -> None:
    warehouse = _FailingWarehouse([COE_STORED])
    column = _column(f"Type of district; '{COE_PROSE}' is one value.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {COE_PROSE: UNCHECKED}


def test_no_connector_reports_unchecked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.get_connectors",
        lambda: [],
    )
    column = _column(f"Type of district; '{COE_PROSE}' is one value.")
    report = validate_description_literals("bird_mini_dev", columns=[column])
    assert _statuses(report) == {COE_PROSE: UNCHECKED}


class _ManyTablesWarehouse(_SqliteWarehouse):
    """Sixty one-column tables, each holding the value 'Active'."""

    def __init__(self, tables: int = 60) -> None:
        super().__init__(["Active"])
        for i in range(tables):
            self.conn.execute(f"CREATE TABLE t{i} (status TEXT)")
            self.conn.execute(f"INSERT INTO t{i} VALUES ('Active')")


def test_compile_hook_warns_and_never_fails_the_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The publish-time hook runs the check and swallows its failures."""
    from auto_ontology.semantic import compile as semantic_compile

    calls: list[str] = []
    monkeypatch.setattr(
        semantic_compile,
        "validate_description_literals",
        lambda database_name: calls.append(database_name),
    )
    semantic_compile._report_unverified_literals("bird_mini_dev")
    assert calls == ["bird_mini_dev"]

    def _boom(_database_name: str) -> None:
        raise RuntimeError("store unreachable")

    monkeypatch.setattr(semantic_compile, "validate_description_literals", _boom)
    semantic_compile._report_unverified_literals("bird_mini_dev")


def test_probe_budget_marks_the_rest_unchecked() -> None:
    warehouse = _ManyTablesWarehouse()
    columns = [
        _column("Status, e.g. 'Active'.", name="status", table=f"t{i}")
        for i in range(60)
    ]
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=columns
    )
    statuses = [finding.status for finding in report.findings]
    assert statuses.count(OBSERVED) == 50
    assert statuses.count(UNCHECKED) == 10
    assert len(warehouse.statements) == 50


# ---------------------------------------------------------------------------
# Attribute descriptions: checked against the column that owns the attribute
# ---------------------------------------------------------------------------


def test_attribute_description_is_checked_against_its_column() -> None:
    """The attribute stage writes the ontology-level descriptions; one that
    presents the prose spelling is flagged against its physical column."""
    warehouse = _SqliteWarehouse([COE_STORED])
    column = _column(
        f"District type; use '{COE_PROSE}' in a filter.",
        attribute_name="District Type",
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {COE_PROSE: NOT_OBSERVED}
    assert report.findings[0].attribute_name == "District Type"
    assert len(warehouse.statements) == 1


# ---------------------------------------------------------------------------
# Non-text columns: never probed, so never falsely "not observed"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data_type", "literal"),
    [
        ("timestamp", "2020-01-01"),
        ("double precision", "1"),
        ("boolean", "true"),
    ],
)
def test_non_text_column_literals_are_unchecked_not_probed(
    data_type: str, literal: str
) -> None:
    """The warehouse holds the value, but the driver would return it
    rendered with a time part / as 1.0 / as True, so the probe's comparison
    would call it missing. Non-text columns are not probed at all."""
    warehouse = _SqliteWarehouse(["2020-01-01 00:00:00"])
    column = _column(
        f"Recorded value, e.g. '{literal}'.", name="recorded", data_type=data_type
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {literal: UNCHECKED}
    assert warehouse.statements == []


# ---------------------------------------------------------------------------
# Stored evidence compares exactly, except on fixed-width CHAR columns
# ---------------------------------------------------------------------------


def test_padded_stored_value_does_not_settle_a_literal() -> None:
    """A stored 'COE  ' is not the literal 'COE': a filter on 'COE' would
    not match the padded value on a variable-width column either."""
    warehouse = _SqliteWarehouse(["COE  "])
    column = _column(
        "District kind, e.g. 'COE'.",
        distinct_values='["COE  "]',
        data_type="varchar(10)",
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"COE": NOT_OBSERVED}


def test_padded_value_unsettled_on_sqlite_char_column() -> None:
    """SQLite keeps its declared CHAR(10) type yet compares it exactly —
    the stored ``'COE  '`` is not the literal ``'COE'``, so the evidence
    does not settle it and the probe (which finds no match) reports it
    not observed."""
    warehouse = _SqliteWarehouse(["COE  "])
    column = _column(
        "District kind, e.g. 'COE'.",
        distinct_values='["COE  "]',
        data_type="char(10)",
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"COE": NOT_OBSERVED}
    assert len(warehouse.statements) == 1


class _PostgresDialectWarehouse(_SqliteWarehouse):
    """The same SQLite store, reporting the Postgres dialect, so the
    profile-evidence path takes the CHAR padding rule. Only usable where
    the evidence settles the literal: a probe would bind ``%s``
    placeholders SQLite cannot run."""

    dialect = "postgres"


def test_padded_stored_value_reports_unchecked_when_the_probe_fails() -> None:
    """Stored 'COE  ' alone no longer settles 'COE': the probe runs, and
    on this double it cannot execute %s placeholders, so the literal is
    unchecked rather than observed from the profile."""
    warehouse = _PostgresDialectWarehouse([])
    column = _column(
        "District kind, e.g. 'COE'.",
        distinct_values='["COE  "]',
        data_type="char(10)",
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"COE": UNCHECKED}
    assert len(warehouse.statements) == 1


class _PaddedProbeWarehouse:
    """Answers every probe with one stored row, ``'COE  '`` — the padded
    value a Postgres CHAR(10) column returns for a filter on ``'COE'``."""

    dialect = "postgres"
    database_name = "bird_mini_dev"
    supports_statement_timeout = False

    def __init__(self) -> None:
        self.statements: list[str] = []
        self.parameters: list[Any] = []

    def qualify(self, schema: str | None, table: str) -> str:
        return qualified_name(schema, table, dialect=self.dialect)

    def relation_in_ingest_scope(self, schema: str | None, table: str) -> bool:
        return True

    def execute(self, sql: str, parameters: Any = None) -> pd.DataFrame:
        self.statements.append(sql)
        self.parameters.append(parameters)
        return pd.DataFrame([["COE  "]])


def test_padded_probe_value_settles_a_literal_on_a_postgres_char_column() -> None:
    """The probe's returned value carries the CHAR type's own padding, so
    it is stripped before the comparison — the literal is observed."""
    warehouse = _PaddedProbeWarehouse()
    column = _column(
        "District kind, e.g. 'COE'.",
        data_type="char(10)",
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"COE": OBSERVED}
    assert warehouse.parameters == [["COE"]]


def test_trailing_space_literal_settles_on_a_postgres_char_column() -> None:
    """A literal carrying its own trailing space ('COE ') is the same
    claim as 'COE' on a pad-insensitive CHAR column: the probe's padded
    returned value settles it, and the finding still reports the literal
    as written."""
    warehouse = _PaddedProbeWarehouse()
    column = _column(
        "District kind, e.g. 'COE '.",
        distinct_values='["COE  "]',
        data_type="char(10)",
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"COE ": OBSERVED}
    assert warehouse.parameters == [["COE "]]


def test_trailing_space_literal_is_found_by_the_probe_on_a_postgres_char_column() -> (
    None
):
    """The same claim, settled live: the probe binds the literal as
    written and the returned padded value settles it."""
    warehouse = _PaddedProbeWarehouse()
    column = _column(
        "District kind, e.g. 'COE '.",
        data_type="char(10)",
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"COE ": OBSERVED}
    assert warehouse.parameters == [["COE "]]


# ---------------------------------------------------------------------------
# PII: skipped columns are counted, and a failed tag read skips the table
# ---------------------------------------------------------------------------


def test_pii_tagged_column_is_skipped_and_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.pii_column_names",
        lambda columns: {"DOCType"},
    )
    warehouse = _SqliteWarehouse([COE_STORED])
    column = _column(f"Type of district; '{COE_PROSE}' is one value.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert report.findings == []
    assert report.skipped_columns == 1
    assert warehouse.statements == []


@pytest.mark.parametrize(
    "sibling",
    [
        # Same table, case-distinct column: SQLite resolves both names to
        # the one physical column, so the sibling's PII tag must protect it
        # even though the tag check reads the candidate's own catalog id.
        {
            "column_id": "c-tagged",
            "schema_name": "main",
            "table_name": "schools",
            "column_name": "DOCType",
        },
        # The same ambiguity one level up, at table and at schema.
        {
            "column_id": "c-tagged",
            "schema_name": "main",
            "table_name": "SCHOOLS",
            "column_name": "doctype",
        },
        {
            "column_id": "c-tagged",
            "schema_name": "MAIN",
            "table_name": "schools",
            "column_name": "doctype",
        },
        # Accent-insensitive collations resolve these to one column too.
        {
            "column_id": "c-tagged",
            "schema_name": "main",
            "table_name": "schools",
            "column_name": "dóctype",
        },
        # No schema named: qualify resolves in the default schema, which
        # is where the candidate's named schema may already point.
        {
            "column_id": "c-tagged",
            "schema_name": "",
            "table_name": "schools",
            "column_name": "doctype",
        },
    ],
)
def test_ambiguous_column_identity_is_skipped_not_probed(
    monkeypatch: pytest.MonkeyPatch, sibling: dict[str, Any]
) -> None:
    candidate = _column(
        "Status, e.g. 'Active'.", name="doctype", distinct_values='["Active"]'
    )
    identities = [
        {
            "column_id": candidate["column_id"],
            "schema_name": "main",
            "table_name": "schools",
            "column_name": "doctype",
        },
        sibling,
    ]
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.fetch_column_identities",
        lambda database_name: identities,
    )
    warehouse = _SqliteWarehouse(["Active"])
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[candidate]
    )
    assert report.findings == []
    assert report.skipped_columns == 1
    assert warehouse.statements == []


def test_distinct_column_identity_still_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = _column("Status, e.g. 'Active'.", distinct_values='["Active"]')
    identities = [
        {
            "column_id": candidate["column_id"],
            "schema_name": "main",
            "table_name": "schools",
            "column_name": "DOCType",
        },
        {
            "column_id": "c-phone",
            "schema_name": "main",
            "table_name": "schools",
            "column_name": "phone",
        },
        # Same table and column names in another schema are another
        # relation, not an ambiguous identity.
        {
            "column_id": "c-other-schema",
            "schema_name": "archive",
            "table_name": "schools",
            "column_name": "doctype",
        },
    ]
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.fetch_column_identities",
        lambda database_name: identities,
    )
    warehouse = _SqliteWarehouse(["Active"])
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[candidate]
    )
    assert _statuses(report) == {"Active": OBSERVED}
    assert report.skipped_columns == 0


def test_column_identity_lookup_failure_skips_the_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed: without the identity list, ambiguity cannot be ruled
    out, so nothing is probed on a guess."""

    def _boom(database_name: str) -> list[dict[str, Any]]:
        raise RuntimeError("identity store unreachable")

    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.fetch_column_identities",
        _boom,
    )
    warehouse = _SqliteWarehouse(["Active"])
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert report.findings == []
    assert report.skipped_columns == 1
    assert warehouse.statements == []


def test_pii_tag_lookup_failure_skips_the_table_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_lookup = validate_description_literals.__globals__["pii_column_names"]

    def _flaky(columns: list[dict[str, Any]]) -> set[str]:
        if any(col["id"].startswith("c-schools-") for col in columns):
            raise RuntimeError("tag store unreachable")
        return real_lookup(columns)

    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.pii_column_names", _flaky
    )
    warehouse = _SqliteWarehouse(["Active"])
    skipped = _column(f"Type of district; '{COE_PROSE}' is one value.")
    checked = _column(
        "Status, e.g. 'Active'.",
        distinct_values='["Active"]',
    )
    # A second catalog table over the same physical table, so its tag read
    # succeeds and its literal is settled by the live probe.
    checked["table_id"] = "t-other"
    checked["column_id"] = "c-other-DOCType"
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[skipped, checked]
    )
    assert _statuses(report) == {"Active": OBSERVED}
    assert report.skipped_columns == 1


# ---------------------------------------------------------------------------
# Unknown dialect and an open breaker: unchecked without a query
# ---------------------------------------------------------------------------


class _UnknownDialectWarehouse(_SqliteWarehouse):
    dialect = "oracle"


def test_unknown_dialect_reports_unchecked() -> None:
    warehouse = _UnknownDialectWarehouse([COE_STORED])
    column = _column(f"Type of district; '{COE_PROSE}' is one value.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {COE_PROSE: UNCHECKED}
    assert warehouse.statements == []


def test_open_breaker_reports_unchecked() -> None:
    from auto_ontology.semantic.visit_enter import _sampling_breaker

    warehouse = _SqliteWarehouse([COE_STORED])
    for _ in range(3):
        _sampling_breaker.record_failure(warehouse, TimeoutError("stalled"))
    assert _sampling_breaker.is_open(warehouse)
    column = _column(f"Type of district; '{COE_PROSE}' is one value.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {COE_PROSE: UNCHECKED}
    assert warehouse.statements == []


# ---------------------------------------------------------------------------
# Chunking, cancellation and the total time budget
# ---------------------------------------------------------------------------


def test_more_than_a_chunk_of_literals_is_probed_in_chunks() -> None:
    literals = [f"V{i:03d}" for i in range(105)]
    warehouse = _SqliteWarehouse(literals)
    description = "Codes: " + ", ".join(f"'{literal}'" for literal in literals) + "."
    column = _column(description)
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert {finding.status for finding in report.findings} == {OBSERVED}
    assert len(warehouse.statements) == 2
    assert [len(params) for params in warehouse.parameters] == [100, 5]


class _BreakerTrippingWarehouse(_SqliteWarehouse):
    """Answers the first probe, then trips the sampling breaker."""

    def execute(self, sql: str, parameters: Any = None) -> pd.DataFrame:
        frame = super().execute(sql, parameters)
        from auto_ontology.semantic.visit_enter import _sampling_breaker

        for _ in range(3):
            _sampling_breaker.record_failure(self, TimeoutError("stalled"))
        return frame


def test_breaker_opening_between_chunks_keeps_completed_results() -> None:
    """The first chunk's live results stand; only the unprobed chunk is
    unchecked, rather than the whole column losing its checked literals."""
    literals = [f"V{i:03d}" for i in range(150)]
    warehouse = _BreakerTrippingWarehouse(literals)
    description = "Codes: " + ", ".join(f"'{literal}'" for literal in literals) + "."
    column = _column(description)
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    statuses = _statuses(report)
    assert {statuses[literal] for literal in literals[:100]} == {OBSERVED}
    assert {statuses[literal] for literal in literals[100:]} == {UNCHECKED}
    assert len(warehouse.statements) == 1


def test_probe_budget_exhausted_between_chunks_keeps_completed_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One probe left and 101 literals: the first chunk is checked live,
    the literal past the budget is unchecked."""
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.MAX_PROBE_QUERIES", 1
    )
    literals = [f"V{i:03d}" for i in range(101)]
    warehouse = _SqliteWarehouse(literals)
    description = "Codes: " + ", ".join(f"'{literal}'" for literal in literals) + "."
    column = _column(description)
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    statuses = _statuses(report)
    assert {statuses[literal] for literal in literals[:100]} == {OBSERVED}
    assert statuses[literals[100]] == UNCHECKED
    assert len(warehouse.statements) == 1


def test_nocase_column_preserves_each_exact_spelling() -> None:
    """A NOCASE column stores both 'Active' and 'ACTIVE'; deduplicating
    under the column collation merges them into one returned spelling and
    reports the other not observed."""
    warehouse = _SqliteWarehouse([])
    warehouse.conn.execute("DROP TABLE schools")
    warehouse.conn.execute("CREATE TABLE schools (DOCType TEXT COLLATE NOCASE)")
    warehouse.conn.executemany(
        "INSERT INTO schools VALUES (?)", [("Active",), ("ACTIVE",)]
    )
    column = _column("Status is 'Active' or 'ACTIVE'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": OBSERVED, "ACTIVE": OBSERVED}


def test_qualify_failure_marks_the_probe_unchecked() -> None:
    """Qualifying a table can itself run connector work (a BigQuery
    wildcard family refresh); its failure leaves the literals unchecked
    instead of losing the whole report."""
    warehouse = _SqliteWarehouse(["Active"])

    def failing_qualify(schema: str | None, table: str) -> str:
        raise RuntimeError("metadata refresh failed")

    warehouse.qualify = failing_qualify  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": UNCHECKED}
    assert warehouse.statements == []


class _TwoStatusTablesWarehouse(_SqliteWarehouse):
    """Tables ``t1`` and ``t2``, each with a ``status`` column holding 'Active'."""

    def __init__(self) -> None:
        super().__init__([])
        for table in ("t1", "t2"):
            self.conn.execute(f"CREATE TABLE {table} (status TEXT)")
            self.conn.execute(f"INSERT INTO {table} VALUES ('Active')")


def test_cancellation_mid_pass_leaves_the_rest_unchecked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warehouse = _TwoStatusTablesWarehouse()

    def _cancelled_after_first() -> bool:
        return bool(warehouse.statements)

    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.is_cancelled",
        _cancelled_after_first,
    )
    first = _column("Status, e.g. 'Active'.", name="status", table="t1")
    second = _column("Status, e.g. 'Active'.", name="status", table="t2")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[first, second]
    )
    assert [finding.status for finding in report.findings] == [OBSERVED, UNCHECKED]
    assert len(warehouse.statements) == 1


def test_total_time_budget_leaves_everything_unchecked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.MAX_VALIDATION_SECONDS", 0.0
    )
    warehouse = _SqliteWarehouse(["Active"])
    column = _column("Status, e.g. 'Active'.", name="status")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": UNCHECKED}
    assert warehouse.statements == []


def test_unchecked_literals_are_named_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unchecked is a count in the summary; the log also names which literals."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.dialect = "oracle"  # no parameter style: never probed
    column = _column("Status, e.g. 'Active'.")
    with caplog.at_level(logging.INFO):
        report = validate_description_literals(
            "bird_mini_dev", connector=warehouse, columns=[column]
        )
    assert _statuses(report) == {"Active": UNCHECKED}
    assert any(
        record.levelno == logging.INFO
        and "schools.DOCType" in record.getMessage()
        and "could not be checked" in record.getMessage()
        and "Active" not in record.getMessage()
        for record in caplog.records
    )


def test_probe_timeout_is_bounded_by_the_remaining_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One probe may not stretch the pass past the total time budget."""
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.MAX_VALIDATION_SECONDS", 5.0
    )
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.supports_statement_timeout = True
    timeouts: list[float] = []
    execute = warehouse.execute

    def recording(sql: str, parameters: Any = None, timeout_s: float = 0) -> Any:
        timeouts.append(timeout_s)
        return execute(sql, parameters)

    warehouse.execute = recording  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": OBSERVED}
    assert timeouts and all(0 < timeout <= 5.0 for timeout in timeouts)


def test_probe_requests_read_only_mode_where_supported() -> None:
    """A probe can evaluate a view; read-only mode keeps its functions
    from writing on connectors that advertise the control."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.supports_read_only = True
    seen: list[dict[str, Any]] = []
    execute = warehouse.execute

    def recording(sql: str, parameters: Any = None, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return execute(sql, parameters)

    warehouse.execute = recording  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": OBSERVED}
    assert seen == [{"read_only": True}]


def test_probe_requires_the_timeout_where_the_connector_supports_it() -> None:
    """A connector that can enforce its cap is asked to: the probe must
    never be the statement that runs uncapped after a silent fallback."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.supports_statement_timeout = True
    warehouse.supports_required_timeout = True
    seen: list[dict[str, Any]] = []
    execute = warehouse.execute

    def recording(sql: str, parameters: Any = None, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return execute(sql, parameters)

    warehouse.execute = recording  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": OBSERVED}
    assert len(seen) == 1
    assert seen[0]["require_timeout"] is True
    assert seen[0]["timeout_s"] > 0


def test_unavailable_required_timeout_leaves_literals_unchecked() -> None:
    """When the cap cannot be enforced, no probe runs uncapped, the
    literals are unchecked (stored evidence does not settle them), and
    later columns are not retried against the same connector."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.supports_statement_timeout = True
    warehouse.supports_required_timeout = True
    calls: list[str] = []

    def refusing(sql: str, parameters: Any = None, **kwargs: Any) -> Any:
        calls.append(sql)
        raise StatementTimeoutUnavailable("cap refused")

    warehouse.execute = refusing  # type: ignore[method-assign]
    columns = [
        _column("Status, e.g. 'Active'.", sample_values='["Active"]'),
        _column("Kind, e.g. 'County'.", name="Kind"),
    ]
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=columns
    )
    assert _statuses(report) == {"Active": UNCHECKED, "County": UNCHECKED}
    assert len(calls) == 1


def test_skipped_probe_with_evidence_present_reports_unchecked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pre-merge check's case directly: evidence holds the literal,
    the probe budget is exhausted, so the literal is unchecked — stored
    evidence does not settle it in the probe's place."""
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.MAX_PROBE_QUERIES", 0
    )
    warehouse = _SqliteWarehouse(["Banned"])
    column = _column(
        "Status of the record, e.g. 'Banned'.",
        distinct_values='["Banned", "Active"]',
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Banned": UNCHECKED}
    assert warehouse.statements == []


def test_column_matched_by_a_pii_rule_is_skipped_before_tagging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rules replay after compilation, so a newly ingested column a PII
    rule matches is untagged during the check; it is skipped whole rather
    than probed."""
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation._pii_rule_column_ids",
        lambda column_ids: {"c-schools-DOCType"},
    )
    warehouse = _SqliteWarehouse(["Active"])
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert report.findings == []
    assert report.skipped_columns == 1
    assert warehouse.statements == []


def test_pii_rule_evaluation_failure_skips_the_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed: when the PII rules cannot be evaluated, nothing is
    probed on a guess."""

    def _boom(column_ids: set[str]) -> set[str]:
        raise RuntimeError("rule store unreachable")

    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation._pii_rule_column_ids", _boom
    )
    warehouse = _SqliteWarehouse(["Active"])
    columns = [
        _column("Status, e.g. 'Active'."),
        _column("Status, e.g. 'Active'.", table="other"),
    ]
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=columns
    )
    assert report.findings == []
    assert report.skipped_columns == 2
    assert warehouse.statements == []


def test_pii_rule_column_ids_evaluates_only_pii_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The helper itself: non-PII rules are never replayed, a PII rule
    with no column select is skipped, and matched ids come back as
    strings filtered to the columns asked about."""
    from sqlalchemy import literal, select

    from auto_ontology.semantic import literal_validation

    rules = [
        {"id": "r1", "tags": [{"name": "pii"}]},
        {"id": "r2", "tags": [{"name": "Finance"}]},
        {"id": "r3", "tags": [{"name": "PII"}]},
    ]
    replayed: list[str] = []

    def _replay(rule: dict[str, Any]) -> dict[str, Any]:
        replayed.append(rule["id"])
        if rule["id"] == "r3":
            return {}
        return {"column": select(literal("c1").label("id"))}

    class _Store:
        def query_read(self, statement: Any) -> list[dict[str, Any]]:
            return [{"id": "c1"}]

    monkeypatch.setattr(literal_validation, "list_rules", lambda: rules)
    monkeypatch.setattr(literal_validation, "replay_search", _replay)
    monkeypatch.setattr(literal_validation, "store", lambda: _Store())
    assert literal_validation._pii_rule_column_ids({"c1", "c2"}) == {"c1"}
    assert replayed == ["r1", "r3"]
    assert literal_validation._pii_rule_column_ids(set()) == set()


def test_pii_rule_column_ids_batches_the_id_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A catalogue wider than the bind-parameter cap must not fail the
    rule evaluation: the id filter goes out in IN_QUERY_BATCH chunks."""
    from sqlalchemy import literal, select

    from auto_ontology.semantic import literal_validation

    monkeypatch.setattr(literal_validation, "IN_QUERY_BATCH", 2, raising=False)
    monkeypatch.setattr(
        literal_validation,
        "list_rules",
        lambda: [{"id": "r1", "tags": [{"name": "PII"}]}],
    )
    monkeypatch.setattr(
        literal_validation,
        "replay_search",
        lambda rule: {"column": select(literal("c1").label("id"))},
    )
    batches: list[int] = []

    class _Store:
        def query_read(self, statement: Any) -> list[dict[str, Any]]:
            params = statement.compile().params
            batches.append(next(len(v) for v in params.values() if isinstance(v, list)))
            return [{"id": "c1"}]

    monkeypatch.setattr(literal_validation, "store", lambda: _Store())
    ids = {f"c{i}" for i in range(5)}
    assert literal_validation._pii_rule_column_ids(ids) == {"c1"}
    assert sorted(batches) == [1, 2, 2]


def test_pii_tag_applied_mid_pass_stops_the_next_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tag written while an earlier column probes must be seen before
    the next column's literals are sent: the decision is refreshed at
    dispatch, not only once per table."""
    second_id = "c-schools-second"

    def _lookup(columns: list[dict[str, Any]]) -> set[str]:
        if [col["id"] for col in columns] == [second_id]:
            return {"DOCType"}
        return set()

    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.pii_column_names", _lookup
    )
    warehouse = _SqliteWarehouse(["Active"])
    first = _column("Status, e.g. 'Active'.")
    second = _column("Status, e.g. 'Active'.")
    second["column_id"] = second_id
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[first, second]
    )
    assert _statuses(report) == {"Active": OBSERVED}
    assert report.skipped_columns == 1
    assert len(warehouse.statements) == 1


def test_case_folded_connector_match_is_not_probed() -> None:
    """Two connectors whose database names differ only by case: the
    resolver can hand back the wrong datasource, so a connector whose
    name does not match the catalog exactly is never probed through."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.database_name = "Bird_Mini_Dev"
    column = _column("Status, e.g. 'Active'.", distinct_values='["Active"]')
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert warehouse.statements == []
    assert _statuses(report) == {"Active": OBSERVED}


def test_exact_connector_wins_over_case_folded_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two connectors whose names differ only by case: the exact-name
    connector is probed, the case-folded one never sees the literals."""
    wrong = _SqliteWarehouse(["Active"])
    wrong.database_name = "Bird_Mini_Dev"
    right = _SqliteWarehouse(["Active"])
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.get_connectors",
        lambda: [wrong, right],
    )
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals("bird_mini_dev", columns=[column])
    assert _statuses(report) == {"Active": OBSERVED}
    assert len(right.statements) == 1
    assert wrong.statements == []


def test_pii_tag_landing_between_chunks_stops_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tag landing while a multi-chunk column probes stops the
    remaining chunks; checked literals keep their results."""
    warehouse = _SqliteWarehouse(["Active"])

    def _lookup(columns: list[dict[str, Any]]) -> set[str]:
        # The tag lands while the first chunk is probing.
        if warehouse.statements:
            return {"DOCType"}
        return set()

    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.pii_column_names", _lookup
    )
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.MAX_LITERALS_PER_PROBE", 1
    )
    column = _column("Status, one of 'Active', 'Banned'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": OBSERVED, "Banned": UNCHECKED}
    assert report.skipped_columns == 0
    assert len(warehouse.statements) == 1


def test_whitespace_padded_connector_name_is_not_probed() -> None:
    """Exact means exact: a connector name with surrounding whitespace
    is a different name and is never probed through."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.database_name = " bird_mini_dev "
    column = _column("Status, e.g. 'Active'.", distinct_values='["Active"]')
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert warehouse.statements == []
    assert _statuses(report) == {"Active": OBSERVED}


def test_probe_uses_the_connector_placeholder_not_its_dialect() -> None:
    """ODBC reports the DBMS dialect but pyodbc binds only ``?`` markers."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.dialect = "postgres"
    warehouse.parameter_placeholder = "?"  # type: ignore[attr-defined]
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": OBSERVED}
    assert "IN (?)" in warehouse.statements[0]


def test_connector_without_a_declared_placeholder_is_not_probed() -> None:
    """A dialect alias does not prove the driver's bind style."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.dialect = "postgres"
    warehouse.parameter_placeholder = None  # type: ignore[attr-defined]
    column = _column("Status, e.g. 'Active'.", distinct_values='["Active"]')
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": OBSERVED}
    assert warehouse.statements == []


def test_qualification_cannot_spend_the_probe_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qualification work counts against the same deadline as the query."""
    import time as time_module

    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.MAX_VALIDATION_SECONDS", 0.2
    )
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.supports_statement_timeout = True
    qualify = warehouse.qualify

    def slow_qualify(schema: str | None, table: str) -> str:
        time_module.sleep(0.25)
        return qualify(schema, table)

    warehouse.qualify = slow_qualify  # type: ignore[method-assign]
    execute = warehouse.execute

    def timed_execute(sql: str, parameters: Any = None, timeout_s: float = 0) -> Any:
        return execute(sql, parameters)

    warehouse.execute = timed_execute  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": UNCHECKED}
    assert warehouse.statements == []


def test_skipped_count_counts_a_physical_column_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A column description and its attribute description are one column."""
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.pii_column_names",
        lambda columns: {"DOCType"},
    )
    warehouse = _SqliteWarehouse(["Active"])
    columns = [
        _column("Status, e.g. 'Active'."),
        _column("Status, e.g. 'Active'.", attribute_name="status"),
    ]
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=columns
    )
    assert report.findings == []
    assert report.skipped_columns == 1
    assert warehouse.statements == []


def test_fabric_trino_and_databricks_declare_qmark_placeholder() -> None:
    """Each of these drivers binds positional ``?`` markers, so the probe
    must not treat their literals as unprobeable."""
    from auto_ontology.connectors.databricks import DatabricksDatabase
    from auto_ontology.connectors.fabric import FabricDatabase
    from auto_ontology.connectors.trino import TrinoDatabase

    assert FabricDatabase.parameter_placeholder == "?"
    assert TrinoDatabase.parameter_placeholder == "?"
    assert DatabricksDatabase.parameter_placeholder == "?"


def test_bigquery_wildcard_literal_is_not_reported_not_observed() -> None:
    """Qualifying a wildcard reads its schema table, one shard, so a
    literal absent there may still occur in another shard. Stored
    evidence can settle observed; anything else stays unchecked and no
    probe is sent."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.dialect = "bigquery"
    warehouse.parameter_placeholder = "?"  # type: ignore[attr-defined]
    column = _column(
        "Status, e.g. 'Active' or 'Archived'.",
        table="events_*",
        distinct_values='["Active"]',
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": OBSERVED, "Archived": UNCHECKED}
    assert warehouse.statements == []


@pytest.mark.parametrize(
    ("dialect", "expected_column"),
    [
        ("postgres", '"Discount %%"'),
        ("snowflake", '"Discount %%"'),
        ("mysql", "`Discount %`"),
    ],
)
def test_percent_in_identifier_is_escaped_only_for_percent_formatting_drivers(
    dialect: str, expected_column: str
) -> None:
    """psycopg and the Snowflake client %-format bound statements, so a
    literal ``%`` in an identifier must be doubled there. MySQL's driver
    does not collapse ``%%``, so it stays single."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.dialect = dialect
    warehouse.parameter_placeholder = "%s"  # type: ignore[attr-defined]

    def fake_execute(sql: str, parameters: Any = None) -> pd.DataFrame:
        warehouse.statements.append(sql)
        warehouse.parameters.append(parameters)
        return pd.DataFrame([["Active"]])

    warehouse.execute = fake_execute  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.", name="Discount %", table="sales%")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": OBSERVED}
    assert expected_column in warehouse.statements[0]
    expected_table = '"sales%%"' if dialect != "mysql" else "`sales%`"
    assert expected_table in warehouse.statements[0]
    assert "IN (%s)" in warehouse.statements[0]


def test_stop_during_qualification_does_not_dispatch_the_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qualification can run connector work; a stop arriving during it
    must not still send the membership query."""
    warehouse = _SqliteWarehouse(["Active"])
    stopped = {"value": False}
    monkeypatch.setattr(
        "auto_ontology.semantic.literal_validation.is_cancelled",
        lambda: stopped["value"],
    )
    qualify = warehouse.qualify

    def stopping_qualify(schema: str | None, table: str) -> str:
        stopped["value"] = True
        return qualify(schema, table)

    warehouse.qualify = stopping_qualify  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": UNCHECKED}
    assert warehouse.statements == []


# ---------------------------------------------------------------------------
# Ingest scope and stop-during-setup: stored rows must not select reads
# outside the operator's selection, and a stop inside execute() setup
# must keep the literals unsent.
# ---------------------------------------------------------------------------


def test_out_of_scope_relation_is_not_probed() -> None:
    """An imported row outside the selection: no qualify, no execute,
    and stored evidence settles what it can."""
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.relation_in_ingest_scope = (  # type: ignore[method-assign]
        lambda schema, table: False
    )
    column = _column(
        "Status, e.g. 'Active' or 'Missing'.",
        distinct_values='["Active"]',
    )
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": OBSERVED, "Missing": UNCHECKED}
    assert warehouse.statements == []


def test_connector_without_scope_predicate_is_not_probed() -> None:
    warehouse = _SqliteWarehouse(["Active"])
    warehouse.relation_in_ingest_scope = None  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": UNCHECKED}
    assert warehouse.statements == []


def test_scope_predicate_raising_is_not_probed() -> None:
    warehouse = _SqliteWarehouse(["Active"])

    def boom(schema: str | None, table: str) -> bool:
        raise RuntimeError("scope unreadable")

    warehouse.relation_in_ingest_scope = boom  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": UNCHECKED}
    assert warehouse.statements == []


def test_statement_cancelled_leaves_unchecked_without_tripping_breaker() -> None:
    from auto_ontology.semantic.visit_enter import _sampling_breaker

    warehouse = _SqliteWarehouse(["Active"])

    def cancelled_execute(sql: str, parameters: Any = None) -> pd.DataFrame:
        raise StatementCancelled("stop during setup")

    warehouse.execute = cancelled_execute  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.")
    report = validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert _statuses(report) == {"Active": UNCHECKED}
    assert not _sampling_breaker.is_open(warehouse)


def test_cancel_check_passed_only_to_advertisers() -> None:
    warehouse = _SqliteWarehouse(["Active"])
    seen: list[dict[str, Any]] = []
    execute = warehouse.execute

    def recording_execute(
        sql: str, parameters: Any = None, **kwargs: Any
    ) -> pd.DataFrame:
        seen.append(kwargs)
        return execute(sql, parameters)

    warehouse.execute = recording_execute  # type: ignore[method-assign]
    column = _column("Status, e.g. 'Active'.")
    validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert seen == [{}]

    warehouse.supports_cancel_check = True  # type: ignore[attr-defined]
    validate_description_literals(
        "bird_mini_dev", connector=warehouse, columns=[column]
    )
    assert callable(seen[-1]["cancel_check"])
    assert seen[-1]["cancel_check"]() is False
