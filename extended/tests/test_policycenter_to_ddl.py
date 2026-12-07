# ABOUTME: Tests for policycenter_to_ddl: parsing a PolicyCenter data-dictionary page and emitting Postgres DDL.
# ABOUTME: The fixture is a real generated page (AsyncQuoteIssue, table pc_asyncquoteissue).
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import policycenter_to_ddl as pc

FIXTURE = Path(__file__).parent / "fixtures" / "AsyncQuoteIssue.html"
# The fixture is a page of a vendor data dictionary, so it is not in the repository: put one generated page there to run.
pytestmark = pytest.mark.skipif(not FIXTURE.exists(), reason="vendor data-dictionary page not in the repository")


def test_page_gives_entity_table_and_description() -> None:
    e = pc.parse_page(FIXTURE.read_text(encoding="utf-8"))

    assert e.name == "AsyncQuoteIssue"
    assert e.table == "pc_asyncquoteissue"
    assert e.description == "Issue found during an asynchronous quote"


def test_fields_carry_kind_physical_name_target_and_nullability() -> None:
    e = pc.parse_page(FIXTURE.read_text(encoding="utf-8"))
    f = {c.name: c for c in e.columns}

    assert list(f) == [
        "ID",
        "ArchivePartition",
        "Description",
        "FrozenSet",
        "IssueSequence",
        "IssueType",
        "PolicyPeriod",
        "PublicID",
    ]
    assert f["PolicyPeriod"].kind == "foreign key"
    assert f["PolicyPeriod"].column == "PolicyPeriodID"
    assert f["PolicyPeriod"].target == "PolicyPeriod"
    assert f["PolicyPeriod"].nullable is False
    assert f["IssueType"].kind == "type key"
    assert f["IssueType"].target == "AsyncQuoteIssueType"
    assert f["Description"].kind == "mediumtext"
    assert f["Description"].size == 1333
    assert f["Description"].nullable is True
    assert f["IssueSequence"].description.startswith("A sequence number")


def test_ddl_has_primary_key_foreign_keys_typelist_and_comments() -> None:
    e = pc.parse_page(FIXTURE.read_text(encoding="utf-8"))
    tables = {"AsyncQuoteIssue": "pc_asyncquoteissue", "PolicyPeriod": "pc_policyperiod"}
    codes = {"AsyncQuoteIssueType": ["blocking", "warning"]}

    sql, fks = pc.table_ddl(e, tables, codes)

    assert "create table pc_asyncquoteissue (" in sql
    assert "id bigint primary key" in sql
    assert "policyperiodid bigint not null" in sql
    assert fks == [
        "alter table pc_asyncquoteissue add foreign key (policyperiodid) references pc_policyperiod (id);"
    ]
    assert "frozensetid bigint" in sql
    assert "description varchar(1333)" in sql
    assert "issuetype varchar(50) not null" in sql
    assert "comment on column pc_asyncquoteissue.issuetype is 'Typelist AsyncQuoteIssueType: blocking, warning.'" in sql
    assert "comment on table pc_asyncquoteissue is 'Issue found during an asynchronous quote'" in sql


def test_platform_columns_are_the_ones_most_tables_share() -> None:
    names = [["ID", "PublicID", "Name"], ["ID", "PublicID", "Amount"], ["ID", "Status"]]

    assert pc.platform_columns(names, share=0.6) == {"ID", "PublicID"}


def test_extension_fields_are_parsed_and_flagged() -> None:
    page = FIXTURE.read_text(encoding="utf-8").replace(
        '<span class="coltitle">IssueSequence</span>', '<span class="exttitle">IssueSequence</span>'
    )
    f = {c.name: c for c in pc.parse_page(page).columns}

    assert f["IssueSequence"].extension is True
    assert f["IssueType"].extension is False


def test_subtype_targets_resolve_to_their_supertype_table() -> None:
    tables = {"PolicyLine": "pc_policyline"}
    supertypes = {"PersonalAutoLine": "PolicyLine", "PALineExt": "PersonalAutoLine"}

    assert pc.resolve_table("PALineExt", tables, supertypes) == "pc_policyline"
    assert pc.resolve_table("User", tables, supertypes) is None
