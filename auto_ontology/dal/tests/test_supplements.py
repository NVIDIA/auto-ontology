# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``dal.supplements``: Prisma's Supplements and the notes digested from them."""

from __future__ import annotations

import os
import uuid

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import func, text  # noqa: E402

from auto_ontology.dal import datasources as d  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal import supplements as sup  # noqa: E402
from auto_ontology.dal.session import store, write_transaction  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM supplement_note LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture
def supplements():
    """``frontend.acronyms`` with the columns the digest uses, emptied around each test.

    Prisma owns the table; a store it never migrated gets a minimal one, and
    one migrated before the digest gets its ``digests`` column.
    """
    store().query_write("CREATE SCHEMA IF NOT EXISTS frontend")
    store().query_write(
        "CREATE TABLE IF NOT EXISTS frontend.acronyms ("
        "id uuid PRIMARY KEY DEFAULT gen_random_uuid(), "
        "name text NOT NULL UNIQUE, "
        "description text NOT NULL DEFAULT '', "
        "created_at timestamptz NOT NULL DEFAULT now(), "
        "updated_at timestamptz NOT NULL DEFAULT now())"
    )
    store().query_write(
        "ALTER TABLE frontend.acronyms "
        "ADD COLUMN IF NOT EXISTS digests jsonb NOT NULL DEFAULT '{}'::jsonb"
    )
    store().query_write("DELETE FROM frontend.acronyms")
    yield
    store().query_write("DELETE FROM frontend.acronyms")


def _supplement(content: str, digests: str = "{}") -> str:
    """A Supplement whose text, ``name: description``, is *content*."""
    name, _, description = content.partition(": ")
    pid = str(uuid.uuid4())
    store().query_write(
        text(
            "INSERT INTO frontend.acronyms (id, name, description, digests) "
            "VALUES (CAST(:id AS uuid), :n, :d, CAST(:g AS jsonb))"
        ),
        {"id": pid, "n": name, "d": description, "g": digests},
    )
    return pid


def _digests(pid: str) -> dict:
    return store().query_read(
        text("SELECT digests FROM frontend.acronyms WHERE id = CAST(:id AS uuid)"),
        {"id": pid},
    )[0]["digests"]


def _undigested(database: str) -> list[str]:
    return [r["id"] for r in sup.fetch_undigested_supplements(database)]


def _add(table, **values) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


class World:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        db = _add(s.catalog_database, name=prefix)
        self.schema = _add(s.catalog_schema, database_id=db, name="gfn")
        self.tables: dict[str, str] = {}
        self.columns: dict[str, str] = {}

    def table(self, name: str) -> str:
        tid = _add(
            s.catalog_table, schema_id=self.schema, name=name, table_type="base table"
        )
        self.tables[name] = tid
        return tid

    def column(self, table: str, name: str, position: int) -> str:
        cid = _add(
            s.catalog_column,
            table_id=self.tables[table],
            name=name,
            ordinal_position=position,
        )
        self.columns[f"{table}.{name}"] = cid
        return cid

    def attribute(self, column: str, *, description=None, certified=False) -> str:
        aid = _add(
            s.column_attribute,
            name=f"{self.prefix}-{column}",
            description=description,
            certified=certified,
            source_column=column,
            term_name=column,
            table_id="",
        )
        store().query_write(
            s.column__has_attribute.insert().values(
                column_id=self.columns[column], attribute_id=aid
            )
        )
        return aid

    def term(self, table: str, name: str) -> str:
        tid = _add(s.term, name=f"{self.prefix}-{name}", description="d")
        store().query_write(
            s.table__term.insert().values(table_id=self.tables[table], term_id=tid)
        )
        return tid


@pytest.fixture
def world():
    w = World(f"t-{uuid.uuid4().hex[:8]}")
    w.table("balance_v")
    w.column("balance_v", "zone", 1)
    w.column("balance_v", "High_SeatsDesired", 2)
    w.table("zones")
    yield w
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name == w.prefix)
    )
    for table in (s.term, s.column_attribute):
        store().query_write(table.delete().where(table.c.name.like(f"{w.prefix}%")))


# --------------------------------------------------------------------------
# Supplements
# --------------------------------------------------------------------------


def test_only_supplements_this_database_has_not_digested_are_pulled(
    supplements,
) -> None:
    fresh = _supplement("Tiers: Paid tiers are High and Highest.")
    _supplement("Blank:    ")
    elsewhere = _supplement("Db b: About db b.", '{"b": {"digested_at": "2026-01-01"}}')
    _supplement("In: Already in.", '{"a": {"digested_at": "2026-01-01"}}')
    failed = _supplement("Failed: Failed.", '{"a": {"error": "LLM down"}}')

    rows = sup.fetch_undigested_supplements("a")

    assert {r["id"]: r["content"] for r in rows} == {
        fresh: "Tiers: Paid tiers are High and Highest.",
        elsewhere: "Db b: About db b.",
        failed: "Failed: Failed.",
    }


def test_each_database_records_its_own_digest(supplements) -> None:
    pid = _supplement("X: x")
    assert sup.mark_supplement_failed(pid, "a", "X: x", "LLM down") is True

    assert sup.mark_supplement_digested(pid, "a", "X: x", {"notes": [{"text": "x"}]})
    assert sup.mark_supplement_digested(pid, "b", "X: x", {"notes": []})

    digests = _digests(pid)
    assert digests["a"]["result"] == {"notes": [{"text": "x"}]}
    assert "error" not in digests["a"] and digests["a"]["digested_at"]
    assert digests["b"]["result"] == {"notes": []}
    assert _undigested("a") == _undigested("b") == []
    assert _undigested("c") == [pid]


def test_a_failed_supplement_stays_undigested(supplements) -> None:
    pid = _supplement("X: x")

    sup.mark_supplement_failed(pid, "a", "X: x", "a description rewrite failed")

    assert _digests(pid)["a"]["error"] == "a description rewrite failed"
    assert _undigested("a") == [pid]


def test_a_retry_reads_back_what_the_failed_digest_saved(supplements) -> None:
    pid = _supplement("X: x")
    pending = {"notes": [], "sql_attributes": [{"item": {}, "entry": None}]}

    sup.mark_supplement_failed(pid, "a", "X: x", "no Term yet", pending)

    (row,) = sup.fetch_undigested_supplements("a")
    assert row["previous"]["error"] == "no Term yet"
    assert row["previous"]["pending"] == pending
    (other,) = sup.fetch_undigested_supplements("b")
    assert other["previous"] is None


def test_text_edited_during_the_digest_is_not_recorded(supplements) -> None:
    pid = _supplement("Edited: new text")

    assert sup.mark_supplement_digested(pid, "a", "Edited: old text", {}) is False
    assert sup.mark_supplement_failed(pid, "a", "Edited: old text", "x") is False

    assert _digests(pid) == {}
    assert _undigested("a") == [pid]


# --------------------------------------------------------------------------
# Catalog, Terms and notes
# --------------------------------------------------------------------------


def test_the_catalog_lists_every_column_with_its_semantic_attributes(world) -> None:
    attr = world.attribute("balance_v.High_SeatsDesired")

    rows = sup.fetch_supplement_catalog(world.prefix)

    by_column = {(r["table_name"], r["column_name"]): r for r in rows}
    assert by_column[("balance_v", "High_SeatsDesired")]["attribute_ids"] == [attr]
    assert by_column[("balance_v", "zone")]["attribute_ids"] == []
    assert by_column[("zones", None)]["column_id"] is None
    assert {r["schema_name"] for r in rows} == {"gfn"}


def test_table_terms_and_attribute_terms(world) -> None:
    term = world.term("balance_v", "Seats")
    attr = world.attribute("balance_v.zone")
    store().query_write(
        s.column_attribute__term.insert().values(attribute_id=attr, term_id=term)
    )

    (row,) = sup.fetch_table_terms([world.tables["balance_v"]])
    assert row["term_id"] == term and row["description_certified"] is False
    assert sup.fetch_attribute_terms([attr, "nope"]) == {attr: term}


def test_notes_are_replaced_per_supplement_and_read_table_first(
    world, supplements
) -> None:
    table = world.tables["balance_v"]
    column = world.columns["balance_v.High_SeatsDesired"]
    p1, p2 = _supplement("One: one"), _supplement("Two: two")
    sup.replace_supplement_notes(
        p1, [table], [{"table_id": table, "column_id": None, "text": "old"}]
    )
    sup.replace_supplement_notes(
        p2, [table], [{"table_id": table, "column_id": None, "text": "other"}]
    )

    sup.replace_supplement_notes(
        p1,
        [table],
        [
            {"table_id": table, "column_id": column, "text": "High is paid."},
            {"table_id": table, "column_id": None, "text": "One row per zone."},
        ],
    )

    notes = sup.fetch_notes_for_tables([table])[table]
    assert {n["text"] for n in notes[:2]} == {"other", "One row per zone."}
    assert notes[2] == {
        "column_id": column,
        "column_name": "High_SeatsDesired",
        "text": "High is paid.",
    }
    assert d.fetch_table_context(table)["notes"] == notes


def test_replacing_notes_returns_the_tables_whose_notes_changed(
    world, supplements
) -> None:
    zones, balance = world.tables["zones"], world.tables["balance_v"]
    pid = _supplement("X: x")
    sup.replace_supplement_notes(
        pid, [zones], [{"table_id": zones, "column_id": None, "text": "old"}]
    )

    touched = sup.replace_supplement_notes(
        pid,
        [zones, balance],
        [{"table_id": balance, "column_id": None, "text": "new"}],
    )

    assert touched == {zones, balance}
    assert sup.replace_supplement_notes(pid, [zones, balance], []) == {balance}


def test_notes_are_read_by_term_and_by_column(world, supplements) -> None:
    table = world.tables["balance_v"]
    column = world.columns["balance_v.High_SeatsDesired"]
    term = world.term("balance_v", "Seats")
    other = world.term("zones", "Zone")
    sup.replace_supplement_notes(
        _supplement("X: x"),
        [table],
        [
            {"table_id": table, "column_id": None, "text": "One row per zone."},
            {"table_id": table, "column_id": column, "text": "High is paid."},
        ],
    )

    assert sup.fetch_notes_for_terms([term, other]) == {
        term: [{"column_id": None, "column_name": None, "text": "One row per zone."}]
    }
    assert sup.fetch_notes_for_columns([column, world.columns["balance_v.zone"]]) == {
        column: [
            {
                "column_id": column,
                "column_name": "High_SeatsDesired",
                "text": "High is paid.",
            }
        ]
    }


def test_notes_go_with_their_table(world, supplements) -> None:
    table = world.tables["zones"]
    sup.replace_supplement_notes(
        _supplement("X: x"),
        [table],
        [{"table_id": table, "column_id": None, "text": "x"}],
    )

    store().query_write(s.catalog_table.delete().where(s.catalog_table.c.id == table))

    assert sup.fetch_notes_for_tables([table]) == {}


def test_notes_of_a_deleted_supplement_are_purged(world, supplements) -> None:
    table = world.tables["zones"]
    kept, deleted = _supplement("Kept: kept"), _supplement("Deleted: deleted")
    for pid in (kept, deleted):
        sup.replace_supplement_notes(
            pid, [table], [{"table_id": table, "column_id": None, "text": pid}]
        )
    store().query_write(
        text("DELETE FROM frontend.acronyms WHERE id = CAST(:id AS uuid)"),
        {"id": deleted},
    )

    assert sup.delete_orphan_supplement_notes() == [table]
    assert [n["text"] for n in sup.fetch_notes_for_tables([table])[table]] == [kept]


def test_notes_of_a_blanked_supplement_are_purged(world, supplements) -> None:
    table = world.tables["zones"]
    pid = _supplement("X: x")
    sup.replace_supplement_notes(
        pid, [table], [{"table_id": table, "column_id": None, "text": "x"}]
    )
    store().query_write(
        text(
            "UPDATE frontend.acronyms SET description = '  ' WHERE id = CAST(:id AS uuid)"
        ),
        {"id": pid},
    )

    assert sup.delete_orphan_supplement_notes() == [table]


def test_notes_of_an_older_text_do_not_replace_the_newer(world, supplements) -> None:
    table = world.tables["zones"]
    pid = _supplement("Note: new text")
    sup.replace_supplement_notes(
        pid,
        [table],
        [{"table_id": table, "column_id": None, "text": "new"}],
        "Note: new text",
    )

    written = sup.replace_supplement_notes(
        pid,
        [table],
        [{"table_id": table, "column_id": None, "text": "old"}],
        "Note: old text",
    )

    assert written == set()
    assert [n["text"] for n in sup.fetch_notes_for_tables([table])[table]] == ["new"]


def test_the_pages_read_notes_with_their_supplement(world, supplements) -> None:
    table = world.tables["balance_v"]
    column = world.columns["balance_v.High_SeatsDesired"]
    term = world.term("balance_v", "Seats")
    pid = _supplement("Tiers: High is paid.")
    sup.replace_supplement_notes(
        pid,
        [table],
        [
            {"table_id": table, "column_id": None, "text": "One row per zone."},
            {"table_id": table, "column_id": column, "text": "High is paid."},
        ],
    )

    (term_note,) = sup.fetch_supplement_notes_of_term(term)
    assert term_note == {
        "id": term_note["id"],
        "supplement_id": pid,
        "supplement_name": "Tiers",
        "table_name": "balance_v",
        "text": "One row per zone.",
    }
    (column_note,) = sup.fetch_supplement_notes_of_column(column)
    assert sup.fetch_supplement_notes_of_table(table) == [
        {
            "id": term_note["id"],
            "supplement_id": pid,
            "supplement_name": "Tiers",
            "column_name": None,
            "text": "One row per zone.",
        },
        {
            "id": column_note["id"],
            "supplement_id": pid,
            "supplement_name": "Tiers",
            "column_name": "High_SeatsDesired",
            "text": "High is paid.",
        },
    ]
    assert column_note == {
        "id": column_note["id"],
        "supplement_id": pid,
        "supplement_name": "Tiers",
        "text": "High is paid.",
    }
    assert sup.fetch_supplement_notes_of_column(world.columns["balance_v.zone"]) == []
    assert sup.fetch_supplement_notes_of_attributes(
        {"a1": column, "a2": world.columns["balance_v.zone"], "a3": None}
    ) == {"a1": [column_note]}

    store().query_write(
        text("DELETE FROM frontend.acronyms WHERE id = CAST(:id AS uuid)"), {"id": pid}
    )
    (note,) = sup.fetch_supplement_notes_of_term(term)
    assert note["supplement_name"] is None


def _note_on_each_page(world) -> tuple[dict[str, str], str, str]:
    """A table note on two pages and a column note on three; returns the page ids, and the notes' ids."""
    table = world.tables["balance_v"]
    column = world.columns["balance_v.High_SeatsDesired"]
    term = world.term("balance_v", "Seats")
    attribute = world.attribute("balance_v.High_SeatsDesired")
    store().query_write(
        s.column_attribute__term.insert().values(attribute_id=attribute, term_id=term)
    )
    pid = _supplement("Tiers: High is paid.")
    sup.replace_supplement_notes(
        pid,
        [table],
        [
            {"table_id": table, "column_id": None, "text": "One row per zone."},
            {"table_id": table, "column_id": column, "text": "High is paid."},
        ],
    )
    pages = {"table": table, "column": column, "term": term, "attribute": attribute}
    (table_note,) = sup.fetch_supplement_notes_of_term(term)
    (column_note,) = sup.fetch_supplement_notes_of_column(column)
    return pages, table_note["id"], column_note["id"]


def test_a_note_removed_from_one_page_stays_on_the_others(world, supplements) -> None:
    pages, table_note, column_note = _note_on_each_page(world)

    assert sup.hide_supplement_note(column_note, pages["attribute"]) == {
        "table_id": pages["table"],
        "deleted": False,
    }
    assert (
        sup.fetch_supplement_notes_of_attributes({pages["attribute"]: pages["column"]})
        == {}
    )
    assert [n["id"] for n in sup.fetch_supplement_notes_of_column(pages["column"])] == [
        column_note
    ]

    sup.hide_supplement_note(table_note, pages["term"])
    assert sup.fetch_supplement_notes_of_term(pages["term"]) == []
    assert sup.fetch_notes_for_terms([pages["term"]]) == {}
    assert [n["id"] for n in sup.fetch_supplement_notes_of_table(pages["table"])] == [
        table_note,
        column_note,
    ]

    sup.hide_supplement_note(column_note, pages["table"])
    assert [n["id"] for n in sup.fetch_supplement_notes_of_table(pages["table"])] == [
        table_note
    ]

    (enrichment,) = [
        e
        for e in sup.fetch_supplement_enrichments()
        if any(t["id"] == pages["table"] for t in e["tables"])
    ]
    assert enrichment["terms"] == [] and enrichment["column_attributes"] == []
    assert [c["id"] for c in enrichment["columns"]] == [pages["column"]]


def test_a_note_removed_from_its_last_page_is_deleted(world, supplements) -> None:
    pages, table_note, column_note = _note_on_each_page(world)

    sup.hide_supplement_note(column_note, pages["column"])
    assert sup.hide_supplement_note(column_note, pages["column"])["deleted"] is False
    assert sup.hide_supplement_note(column_note, pages["table"])["deleted"] is False
    assert sup.hide_supplement_note(column_note, pages["attribute"]) == {
        "table_id": pages["table"],
        "deleted": True,
    }
    assert sup.hide_supplement_note(column_note, pages["column"]) is None
    with pytest.raises(ValueError):
        sup.hide_supplement_note(table_note, pages["column"])
    assert len(sup.fetch_supplement_notes_of_table(pages["table"])) == 1


@pytest.fixture
def sql_attributes():
    """Make SqlAttributes by name; deleted after the test."""
    made: list[str] = []

    def make(name: str) -> str:
        attribute_id = str(uuid.uuid4())
        store().query_write(
            s.sql_attribute.insert().values(
                id=attribute_id, name=name, expression="SELECT 1", source="supplement"
            )
        )
        made.append(attribute_id)
        return attribute_id

    yield make
    store().query_write(s.sql_attribute.delete().where(s.sql_attribute.c.id.in_(made)))


def test_sql_attributes_are_linked_per_database_and_orphans_found(
    supplements, sql_attributes
) -> None:
    kept, deleted = _supplement("Kept: kept"), _supplement("Deleted: deleted")
    mine, other_db, gone = (
        sql_attributes(f"supp_link_{uuid.uuid4().hex}") for _ in range(3)
    )
    sup.link_supplement_sql_attribute(kept, "gfn", mine)
    sup.link_supplement_sql_attribute(kept, "other", other_db)
    sup.link_supplement_sql_attribute(deleted, "gfn", gone)
    store().query_write(
        text("DELETE FROM frontend.acronyms WHERE id = CAST(:id AS uuid)"),
        {"id": deleted},
    )

    assert sup.fetch_supplement_sql_attributes(kept, "gfn") == [mine]
    assert sup.fetch_orphan_supplement_sql_attributes() == [gone]


def test_a_sql_attribute_names_the_supplement_it_came_from(
    supplements, sql_attributes
) -> None:
    pid = _supplement("Tiers: High is paid.")
    drafted, written = (
        sql_attributes(f"supp_origin_{uuid.uuid4().hex}") for _ in range(2)
    )
    sup.link_supplement_sql_attribute(pid, "gfn", drafted)

    assert sup.fetch_supplement_of_sql_attribute(drafted) == {
        "id": pid,
        "name": "Tiers",
    }
    assert sup.fetch_supplement_of_sql_attribute(written) is None

    store().query_write(
        text("DELETE FROM frontend.acronyms WHERE id = CAST(:id AS uuid)"), {"id": pid}
    )
    assert sup.fetch_supplement_of_sql_attribute(drafted) == {"id": pid, "name": None}


def test_enrichments_name_the_pages_each_supplement_enriched(
    world, supplements, sql_attributes
) -> None:
    table = world.tables["balance_v"]
    column = world.columns["balance_v.High_SeatsDesired"]
    term = world.term("balance_v", "Seats")
    attribute = world.attribute("balance_v.High_SeatsDesired")
    store().query_write(
        s.column_attribute__term.insert().values(attribute_id=attribute, term_id=term)
    )
    sql_attribute = sql_attributes(f"supp_enrich_{uuid.uuid4().hex}")
    store().query_write(
        s.sql_attribute__term.insert().values(attribute_id=sql_attribute, term_id=term)
    )
    unlinked = sql_attributes(f"supp_enrich_{uuid.uuid4().hex}")
    pid, quiet = _supplement("Tiers: High is paid."), _supplement("Quiet: nothing")
    emptied = _supplement(
        "Emptied: its notes were removed",
        '{"gfn": {"digested_at": "2026-12-30T00:00:00+00:00", "result": {}}}',
    )
    sup.replace_supplement_notes(
        pid,
        [table],
        [
            {"table_id": table, "column_id": None, "text": "One row per zone."},
            {"table_id": table, "column_id": column, "text": "High is paid."},
        ],
    )
    sup.link_supplement_sql_attribute(pid, "gfn", sql_attribute)
    sup.link_supplement_sql_attribute(pid, "other", unlinked)

    enrichments = {e["supplement_id"]: e for e in sup.fetch_supplement_enrichments()}

    assert quiet not in enrichments
    assert enrichments[emptied] == {
        "supplement_id": emptied,
        "terms": [],
        "column_attributes": [],
        "sql_attributes": [],
        "tables": [],
        "columns": [],
    }
    mine = enrichments[pid]
    assert mine["terms"] == [{"id": term, "name": f"{world.prefix}-Seats"}]
    assert mine["column_attributes"] == [
        {
            "id": attribute,
            "name": f"{world.prefix}-balance_v.High_SeatsDesired",
            "term_id": term,
        }
    ]
    assert [a["id"] for a in mine["sql_attributes"]] == [sql_attribute]
    assert mine["sql_attributes"][0]["term_id"] == term
    (noted_table,) = mine["tables"]
    assert noted_table["id"] == table and noted_table["schema_id"] == world.schema
    (noted_column,) = mine["columns"]
    assert noted_column["id"] == column
    assert noted_column["table_name"] == "balance_v"
    assert noted_column["database_id"] == noted_table["database_id"]


def test_a_deleted_sql_attribute_drops_its_link(supplements, sql_attributes) -> None:
    pid, attribute_id = (
        _supplement("X: x"),
        sql_attributes(f"supp_link_{uuid.uuid4().hex}"),
    )
    sup.link_supplement_sql_attribute(pid, "gfn", attribute_id)

    store().query_write(
        s.sql_attribute.delete().where(s.sql_attribute.c.id == attribute_id)
    )

    assert sup.fetch_supplement_sql_attributes(pid, "gfn") == []


def test_digests_that_named_missing_tables_are_found_and_cleared(supplements) -> None:
    missing = _supplement(
        "X: x",
        '{"gfn": {"digested_at": "t", "result": {"missing_tables": ["gfn.b"]}},'
        ' "other": {"digested_at": "t"}}',
    )
    _supplement("Y: y", '{"gfn": {"digested_at": "t", "result": {"dropped": []}}}')
    _supplement(
        "Z: z", '{"gfn": {"failed_at": "t", "result": {"missing_tables": ["a"]}}}'
    )
    _supplement(
        "W: w", '{"other": {"digested_at": "t", "result": {"missing_tables": ["a"]}}}'
    )

    assert sup.fetch_digested_supplements_with_missing_tables("gfn") == [
        {"id": missing, "missing_tables": ["gfn.b"]}
    ]

    assert sup.clear_supplement_digest(missing, "gfn") is True
    assert _digests(missing) == {"other": {"digested_at": "t"}}
    assert sup.clear_supplement_digest(missing, "gfn") is False
    assert sup.fetch_digested_supplements_with_missing_tables("gfn") == []


def test_a_reset_forgets_the_digests_of_its_database(supplements) -> None:
    both = _supplement(
        "X: x", '{"gfn": {"digested_at": "t"}, "other": {"digested_at": "t"}}'
    )
    untouched = _supplement("Y: y", '{"other": {"digested_at": "t"}}')

    assert sup.clear_supplement_digests("gfn") == 1
    assert _digests(both) == {"other": {"digested_at": "t"}}
    assert _digests(untouched) == {"other": {"digested_at": "t"}}
    assert [r["id"] for r in sup.fetch_undigested_supplements("gfn")] == sorted(
        [both, untouched]
    )

    assert sup.clear_supplement_digests() == 2
    assert _digests(both) == {} and _digests(untouched) == {}


def test_only_an_uncurated_sql_attribute_is_locked_for_deletion(sql_attributes) -> None:
    plain, certified = (
        sql_attributes(f"supp_lock_{uuid.uuid4().hex}") for _ in range(2)
    )
    store().query_write(
        s.sql_attribute.update()
        .where(s.sql_attribute.c.id == certified)
        .values(certified=True)
    )

    with write_transaction():
        assert sup.lock_uncurated_sql_attribute(plain)
        assert not sup.lock_uncurated_sql_attribute(certified)
        assert not sup.lock_uncurated_sql_attribute(str(uuid.uuid4()))


@pytest.mark.parametrize(
    "curated",
    [{"certified": True}, {"modified": func.now()}],
    ids=["certified", "edited"],
)
def test_a_curated_sql_attribute_is_released_from_its_supplement(
    supplements, sql_attributes, curated
) -> None:
    pid = _supplement("X: x")
    plain, kept = (sql_attributes(f"supp_link_{uuid.uuid4().hex}") for _ in range(2))
    sup.link_supplement_sql_attribute(pid, "gfn", plain)
    sup.link_supplement_sql_attribute(pid, "gfn", kept)
    store().query_write(
        s.sql_attribute.update().where(s.sql_attribute.c.id == kept).values(**curated)
    )

    assert sup.fetch_supplement_sql_attributes(pid, "gfn") == [plain]
    assert sup.unlink_curated_supplement_sql_attributes() == 1
    store().query_write(
        text("DELETE FROM frontend.acronyms WHERE id = CAST(:id AS uuid)"), {"id": pid}
    )
    assert sup.fetch_orphan_supplement_sql_attributes() == [plain]


# --------------------------------------------------------------------------
# Attribute descriptions
# --------------------------------------------------------------------------


def test_only_curated_described_attributes_of_the_columns_are_returned(world) -> None:
    world.column("balance_v", "Low_SeatsDesired", 3)
    world.column("balance_v", "region", 4)
    world.attribute("balance_v.High_SeatsDesired", description="Seats.")
    certified = world.attribute(
        "balance_v.Low_SeatsDesired", description="Paid.", certified=True
    )
    edited = world.attribute("balance_v.zone", description="Zone.")
    world.attribute("balance_v.region", certified=True)
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == edited)
        .values(modified=func.now())
    )

    rows = sup.fetch_curated_attributes_of_columns(world.columns.values())

    assert {r["attribute_id"]: (r["certified"], r["edited"]) for r in rows} == {
        certified: (True, False),
        edited: (False, True),
    }


def test_an_edited_term_is_marked_edited(world) -> None:
    edited = world.term("balance_v", "Zone")
    store().query_write(
        s.term.update().where(s.term.c.id == edited).values(modified=func.now())
    )

    (term,) = sup.fetch_table_terms([world.tables["balance_v"]])
    assert term["edited"] is True
