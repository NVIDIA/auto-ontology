# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sqlite3
from contextlib import closing

import pytest

from auto_ontology.retrieval.text_to_sql.react.report_followup import (
    continue_report,
    historical_binding,
)

PRIOR = "SELECT opened AS team,SUM(minutes) AS minutes FROM main.jobs GROUP BY opened"
ADD = "Keep those totals and add the number of visits for each team."
MOVE = "Regroup the same measures by resolving team. Return the team ID, minutes and visit count."
DETAIL = "List the opening team and minutes once per visit. Keep repeated rows."


def table(name: str, cols: dict[str, str], pk: list[str]) -> dict:
    return dict(
        id=name,
        name=name,
        schema_name="main",
        database_name="service",
        pk=pk,
        columns=[
            dict(name=k, description=v, own_description=v) for k, v in cols.items()
        ],
    )


def setup() -> tuple[dict, dict, list[dict], list[dict]]:
    p = table(
        "jobs",
        {
            "site": "Site",
            "job": "Job number",
            "opened": "Opening team",
            "closed": "Team resolving the job",
            "minutes": "Minutes worked",
        },
        ["site", "job"],
    )
    d = table("visits", {"id": "ID", "site": "Site", "ref": "Job reference"}, ["id"])
    edges = [{"fk": "site", "pk": "site"}, {"fk": "ref", "pk": "job"}]
    d["composite_fks"] = [
        {
            "referenced_table_id": "jobs",
            "pairs": [
                dict(source_column=e["fk"], target_column=e["pk"], shared=False)
                for e in edges
            ],
        }
    ]
    history = [{"question": "Time by team?", "target_db": "service", "sql_code": PRIOR}]
    b = historical_binding(ADD, history, "service", "sqlite")
    assert b
    sql, why = continue_report(b, p, d, edges, "sqlite")
    assert sql and not why
    history.append(dict(question=ADD, target_db="service", sql_code=sql))
    return p, d, edges, history


def test_regroup_preserves_measures_without_copying_old_results() -> None:
    p, d, e, h = setup()
    b = historical_binding(MOVE, h, "service", "sqlite")
    assert b
    changed, why = continue_report(b, p, d, e, "sqlite")
    assert changed and not why
    with closing(sqlite3.connect(":memory:")) as c:
        c.executescript(
            """CREATE TABLE jobs(site text,job int,opened text,closed text,minutes int,primary key(site,job)); CREATE TABLE visits(id integer primary key,site text,ref int,foreign key(site,ref) references jobs(site,job));INSERT INTO jobs VALUES ('a',1,'Red','Blue',60),('b',1,'Red','Red',60),('a',2,'Red','Red',10),('c',7,'Blue','Blue',30),('a',8,'Desk','Desk',20);INSERT INTO visits VALUES(1,'a',1),(2,'a',1),(3,'b',1),(4,'b',1),(5,'a',2),(6,'c',7);"""
        )
        assert sorted(c.execute(h[-1]["sql_code"])) == [
            ("Blue", 30, 1),
            ("Desk", 20, 0),
            ("Red", 130, 5),
        ]
        assert sorted(c.execute(changed)) == [
            ("Blue", 90, 3),
            ("Desk", 20, 0),
            ("Red", 70, 3),
        ]
        c.execute("UPDATE jobs SET minutes=61 WHERE site='a' AND job=1")
        assert ("Blue", 91, 3) in c.execute(changed).fetchall()
    h.append(dict(question=MOVE, target_db="service", sql_code=changed))
    # A detail request must not inherit this aggregate, whichever entity's ID the user wants.
    assert historical_binding(DETAIL, h, "service", "sqlite") is None
    assert (
        historical_binding(
            "List the visit ID and minutes once per visit. Keep repeated rows.",
            h,
            "service",
            "sqlite",
        )
        is None
    )


@pytest.mark.parametrize(
    "change", ["missing", "ambiguous", "negated", "hidden", "alias_collision"]
)
def test_unclear_role_does_not_become_a_sql_guess(change: str) -> None:
    p, d, e, h = setup()
    b = historical_binding(MOVE, h, "service", "sqlite")
    assert b
    col = p["columns"][3]
    if change == "missing":
        col["own_description"] = "Team"
    if change == "ambiguous":
        p["columns"].append({"name": "another", "own_description": "Resolving team"})
    if change == "negated":
        col["own_description"] = "Not the resolving team"
    if change == "hidden":
        col["is_not_useful"] = True
    if change == "alias_collision":
        col["name"] = "Minutes"
    sql, why = continue_report(b, p, d, e, "sqlite")
    assert sql is None and why and "resolving team" in why


@pytest.mark.parametrize(
    "changed", ["previous_sql", "database", "full_key", "unrelated_turn"]
)
def test_no_auto_regroup_on_different_provenance(changed: str) -> None:
    p, d, e, h = setup()
    if changed == "previous_sql":
        h[-1]["sql_code"] += " LIMIT 1"
    if changed == "database":
        h[-1]["target_db"] = "other"
    if changed == "full_key":
        e = e[:1]
    if changed == "unrelated_turn":
        h.append(
            dict(question="Other topic?", target_db="service", sql_code="SELECT 1")
        )
    b = historical_binding(MOVE, h, "service", "sqlite")
    assert not b or continue_report(b, p, d, e, "sqlite") == (None, None)


@pytest.mark.parametrize(
    "question",
    [
        "Regroup the same measures by resolving team for May",
        "Regroup the same measures by resolving team. Include unresolved jobs only.",
        "List another dataset once per shipment. Keep repeated rows.",
        "Do not show a row once per visit. Keep repeated rows.",
        "Now show me all teams.",
    ],
)
def test_filters_and_unrelated_detail_are_not_automated(question: str) -> None:
    _, _, _, h = setup()
    assert historical_binding(question, h, "service", "sqlite") is None


@pytest.mark.parametrize(
    ("name", "description"),
    [
        ("tickets", "Number of tickets sent to the resolving team"),
        ("team", "Timestamp of resolving the job"),
        ("team_resolving_duration", "Duration of the resolution"),
    ],
)
def test_column_mentioning_a_role_is_not_necessarily_that_role(
    name: str, description: str
) -> None:
    p, d, e, h = setup()
    p["columns"][3].update(name=name, own_description=description)
    b = historical_binding(MOVE, h, "service", "sqlite")
    assert b
    sql, clarification = continue_report(b, p, d, e, "sqlite")
    assert sql is None and clarification


def test_physical_role_key_without_description() -> None:
    p, d, e, h = setup()
    p["columns"][3].update(name="resolving_team_id", own_description=None)
    b = historical_binding(MOVE, h, "service", "sqlite")
    assert b
    sql, clarification = continue_report(b, p, d, e, "sqlite")
    assert sql and 'p."resolving_team_id"' in sql and not clarification


def test_output_cannot_be_changed_as_a_side_effect() -> None:
    p, d, e, h = setup()
    q = MOVE.replace("minutes and visit count", "average minutes and visit count")
    b = historical_binding(q, h, "service", "sqlite")
    assert b and continue_report(b, p, d, e, "sqlite") == (None, None)
