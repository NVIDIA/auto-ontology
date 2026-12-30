# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sqlite3
from contextlib import closing

import pytest
from auto_ontology.retrieval.text_to_sql.react.preserved_sum import (
    previous_sum,
    count_extension,
)

PRIOR = "SELECT engineer AS staff, SUM(minutes) AS worked FROM main.jobs GROUP BY engineer ORDER BY worked DESC"
ASK = "Keep those totals and add the number of job visits for each engineer. Show zero when there are none."


def bound(
    q: str = ASK, prior: str = PRIOR, db: str = "ledger"
) -> dict[str, str] | None:
    return previous_sum(q, [dict(sql_code=prior, target_db="ledger")], db, "sqlite")


def tbl(name: str, cols: list[str], pk: list[str]) -> dict:
    return dict(
        id=name,
        database_name="ledger",
        schema_name="main",
        name=name,
        pk=pk,
        columns=[dict(name=n, description=n) for n in cols],
    )


def catalog() -> tuple[dict, dict, list[dict]]:
    p = tbl("jobs", ["site", "job_no", "engineer", "minutes"], ["site", "job_no"])
    d = tbl("visits", ["id", "site_ref", "job_ref"], ["id"])
    edges = [{"fk": "site_ref", "pk": "site"}, {"fk": "job_ref", "pk": "job_no"}]
    d["composite_fks"] = [
        {
            "referenced_table_id": "jobs",
            "pairs": [
                dict(source_column=e["fk"], target_column=e["pk"], shared=False)
                for e in edges
            ],
        }
    ]
    return p, d, edges


@pytest.mark.parametrize("dialect", ["sqlite", "postgres"])
def test_constructs_from_both_parts_of_one_declared_key(dialect: str) -> None:
    p, d, edges = catalog()
    query = count_extension(bound(), p, d, edges, dialect)
    assert query
    assert (
        'p."site" = d."site_ref"' in query
        and 'p."job_no" = d."job_ref"' in query
        and "ORDER BY 2 DESC" in query
    )


def test_equal_measures_empty_details_null_group_and_repeat_rows() -> None:
    p, d, edges = catalog()
    query = count_extension(bound(), p, d, edges, "sqlite")
    assert query
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(
            """PRAGMA foreign_keys=ON; CREATE TABLE jobs(site TEXT, job_no INTEGER,engineer TEXT,minutes INTEGER,PRIMARY KEY(site,job_no));CREATE TABLE visits(id INTEGER PRIMARY KEY,site_ref TEXT,job_ref INTEGER,FOREIGN KEY(site_ref,job_ref) REFERENCES jobs(site,job_no));INSERT INTO jobs VALUES ('a',1,'M',7),('a',2,'M',11),('b',1,'M',7),('a',3,NULL,5),('b',3,'N',2);INSERT INTO visits VALUES (1,'a',1),(2,'a',1),(3,'b',1),(4,'b',1),(5,'a',3);"""
        )
        cur = db.execute(query)
        assert [x[0] for x in cur.description] == ["staff", "worked", "detail_count"]
        assert cur.fetchall() == [("M", 25, 4), (None, 5, 1), ("N", 2, 0)]
        db.execute("INSERT INTO jobs VALUES('a',4,'M',3)")
        assert db.execute(query).fetchone() == ("M", 28, 4)
        db.execute("DELETE FROM visits")
        assert db.execute(query).fetchall() == [("M", 28, 0), (None, 5, 0), ("N", 2, 0)]


@pytest.mark.parametrize(
    "prior",
    [
        PRIOR + " LIMIT 1",
        PRIOR.replace("SUM(minutes)", "SUM(DISTINCT minutes)"),
        PRIOR.replace("GROUP BY", "WHERE minutes>10 GROUP BY"),
        PRIOR + "; SELECT 2",
        PRIOR.replace("ORDER BY worked DESC", "ORDER BY random()"),
        "not SQL",
    ],
)
def test_prior_must_be_a_complete_plain_rollup(prior: str) -> None:
    assert not bound(prior=prior)


@pytest.mark.parametrize(
    "q",
    [
        "Now group the same measures by delivery account instead.",
        "List each amount once per line. Keep repeated rows.",
        "Keep those totals and add the number of visits where paid = true.",
        "Keep those totals and add an average.",
        "Keep those totals and add the number of visits for each region instead; drop inactive rows.",
    ],
)
def test_other_operations_use_the_normal_agent(q: str) -> None:
    assert not bound(q=q)


@pytest.mark.parametrize(
    "q",
    [
        "Keep those totals and add the number of paid visits.",
        "Keep those totals and add the number of distinct visits.",
        "Keep those totals and add the number of visits for each customer.",
        "Keep those other totals and add the number of visits.",
    ],
)
def test_modified_detail_or_group_is_not_an_unfiltered_count(q: str) -> None:
    p, d, e = catalog()
    b = bound(q)
    assert b is None or count_extension(b, p, d, e, "sqlite") is None


def test_only_an_unambiguous_complete_declared_relationship_is_used() -> None:
    p, d, e = catalog()
    b = bound()
    assert b
    assert not count_extension(b, p, d, e[:1], "sqlite")
    assert not count_extension(b, p, d, [*e, {"fk": "id", "pk": "job_no"}], "sqlite")
    d["composite_fks"][0]["pairs"][0]["shared"] = True
    assert not count_extension(b, p, d, e, "sqlite")
    d["composite_fks"].clear()
    assert not count_extension(b, p, d, e, "sqlite")


def test_hidden_columns_or_a_different_database_are_not_used() -> None:
    p, d, e = catalog()
    assert not bound(db="other")
    assert not count_extension(bound(), p, {**d, "database_name": "other"}, e, "sqlite")
    d["columns"][1]["is_not_useful"] = True
    assert not count_extension(bound(), p, d, e, "sqlite")
    assert not count_extension(bound(), p, d, e, "snowflake")


def test_renamed_table_columns_do_not_establish_a_prior_measure() -> None:
    assert not bound(
        prior="SELECT engineer,SUM(minutes) FROM main.jobs AS j(engineer,minutes) GROUP BY 1"
    )


def test_unaliased_single_key_nullable_owner_group() -> None:
    p, d, e = catalog()
    p["pk"] = ["job_no"]
    q = count_extension(
        bound(prior="SELECT engineer,SUM(minutes) FROM jobs GROUP BY 1"),
        p,
        d,
        e[1:],
        "sqlite",
    )
    assert q and 'AS "engineer"' in q and 'AS "total"' in q
