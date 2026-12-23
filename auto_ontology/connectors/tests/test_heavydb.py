# SPDX-FileCopyrightText: Copyright (c) 2026, kodespire
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for HeavyDB schema-qualifier stripping."""

from __future__ import annotations

from typing import Any

import pytest

from sqlglot.errors import SqlglotError

from auto_ontology.connectors import heavydb as heavydb_module
from auto_ontology.connectors.heavydb import (
    HeavyDBDatabase,
    _build_schema_qualifier_re,
    _strip_schema_qualifiers,
)


def _strip(sql: str, database: str = "flights") -> str:
    return _strip_schema_qualifiers(sql, database, _build_schema_qualifier_re(database))


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        (
            "SELECT * FROM flights WHERE url = 'docs/public.html'",
            "SELECT * FROM flights WHERE url = 'docs/public.html'",
        ),
        (
            "SELECT * FROM flights WHERE url = 'docs/public.html';",
            "SELECT * FROM flights WHERE url = 'docs/public.html';",
        ),
        (
            "SELECT flights.id, airports.id FROM flights "
            "JOIN airports ON flights.airport_id = airports.id",
            "SELECT flights.id, airports.id FROM flights "
            "JOIN airports ON flights.airport_id = airports.id",
        ),
        (
            "SELECT flights.* FROM flights",
            "SELECT flights.* FROM flights",
        ),
        (
            "SELECT * FROM public.flights",
            "SELECT * FROM flights",
        ),
        (
            "SELECT * FROM flights.flights",
            "SELECT * FROM flights",
        ),
        (
            "SELECT * FROM flights.flights.flights",
            "SELECT * FROM flights",
        ),
        (
            "SELECT * FROM flights.flights.flights.flights",
            "SELECT * FROM flights",
        ),
        (
            "SELECT * FROM flights.flights.flights.flights.flights",
            "SELECT * FROM flights",
        ),
        (
            "SELECT * FROM public.flights.public.flights",
            "SELECT * FROM flights",
        ),
        (
            "SELECT * FROM flights.public.flights.airports",
            "SELECT * FROM airports",
        ),
        (
            "SELECT * FROM flights.flights.flights.other",
            "SELECT * FROM other",
        ),
        (
            'SELECT * FROM "flights"."flights"."flights"."flights"',
            'SELECT * FROM "flights"',
        ),
        (
            'SELECT * FROM "FLIGHTS"."PUBLIC".Flights."airports"',
            'SELECT * FROM "airports"',
        ),
        (
            'SELECT * FROM "public" . "flights" . "public" . "flights"',
            'SELECT * FROM "flights"',
        ),
        (
            'SELECT * FROM"flights"."flights"."flights".airports',
            "SELECT * FROM airports",
        ),
        (
            'SELECT * FROM"public".flights',
            "SELECT * FROM flights",
        ),
        (
            'SELECT * FROM "flights.flights"',
            'SELECT * FROM "flights.flights"',
        ),
        (
            'SELECT * FROM flights."flights.flights"',
            'SELECT * FROM "flights.flights"',
        ),
        (
            "SELECT * FROM other.flights.flights",
            "SELECT * FROM other.flights.flights",
        ),
        (
            "SELECT * FROM other.flights.flights.flights",
            "SELECT * FROM other.flights.flights.flights",
        ),
        (
            "SELECT * FROM flights.other.flights.flights",
            "SELECT * FROM other.flights.flights",
        ),
        (
            "SELECT * FROM flights.flights.other.flights",
            "SELECT * FROM other.flights",
        ),
        (
            "SELECT other.flights.flights.id FROM other.flights.flights",
            "SELECT other.flights.flights.id FROM other.flights.flights",
        ),
        (
            "SELECT flights.flights.flights.flights.id "
            "FROM flights.flights.flights.flights",
            "SELECT flights.id FROM flights",
        ),
        (
            "SELECT flights.flights.flights.flights.* "
            "FROM flights.flights.flights.flights",
            "SELECT flights.* FROM flights",
        ),
        (
            "SELECT flights.id FROM flights.flights.flights.flights",
            "SELECT flights.id FROM flights",
        ),
        (
            "SELECT flights.flights.flights.flights FROM flights",
            "SELECT flights.flights FROM flights",
        ),
        (
            "SELECT (flights.flights).id FROM flights",
            "SELECT (flights.flights).id FROM flights",
        ),
        (
            "SELECT f.id FROM flights.flights.flights.flights AS f",
            "SELECT f.id FROM flights AS f",
        ),
        (
            "SELECT public.id FROM flights.flights.flights.flights AS public",
            "SELECT public.id FROM flights AS public",
        ),
        (
            "SELECT flights.flights.flights.flights.id, "
            "public.flights.flights.airports.code "
            "FROM flights.flights.flights.flights "
            "JOIN public.flights.flights.airports "
            "ON flights.flights.flights.flights.airport_id = "
            "public.flights.flights.airports.id",
            "SELECT flights.id, airports.code "
            "FROM flights JOIN airports "
            "ON flights.airport_id = airports.id",
        ),
        (
            "WITH flights AS (SELECT id FROM flights.flights.flights.flights) "
            "SELECT flights.id FROM flights",
            "WITH flights AS (SELECT id FROM flights) SELECT flights.id FROM flights",
        ),
        (
            "SELECT sub.id FROM ("
            "SELECT flights.flights.flights.flights.id "
            "FROM flights.flights.flights.flights"
            ") AS sub",
            "SELECT sub.id FROM (SELECT flights.id FROM flights) AS sub",
        ),
        (
            "SELECT * FROM flights /* c1 */ . flights /* c2 */ . flights . flights",
            "SELECT * FROM /* c1 */ /* c2 */ flights",
        ),
        (
            "SELECT * FROM public /* outer /* inner */ */ . flights",
            "SELECT * FROM /* outer /* inner */ */ flights",
        ),
        (
            "SELECT * FROM flights -- c1\n. flights . flights . flights",
            "SELECT * FROM -- c1\nflights",
        ),
        (
            'SELECT flights.flights.flights."order"."select" '
            'FROM flights.flights.flights."order"',
            'SELECT "order"."select" FROM "order"',
        ),
        (
            "SELECT 'flights.flights.flights.flights' "
            "FROM flights.flights.flights.flights "
            "-- flights.flights.flights.flights",
            "SELECT 'flights.flights.flights.flights' "
            "FROM flights "
            "-- flights.flights.flights.flights",
        ),
        (
            "SELECT * FROM flights.flights.flights.my_tvf(1)",
            "SELECT * FROM my_tvf(1)",
        ),
        (
            "SELECT '日本語🚀', flights.flights.flights.flights.id "
            "FROM flights.flights.flights.flights",
            "SELECT '日本語🚀', flights.id FROM flights",
        ),
        (
            "SELECT public.flights.id FROM public.flights",
            "SELECT flights.id FROM flights",
        ),
        (
            "SELECT flights.flights.id FROM flights.flights",
            "SELECT flights.id FROM flights",
        ),
        (
            "SELECT flights.flights.flights.id FROM flights",
            "SELECT flights.id FROM flights",
        ),
        (
            "SELECT public.flights.* FROM public.flights",
            "SELECT flights.* FROM flights",
        ),
        (
            "SELECT * FROM PUBLIC . flights f WHERE f.note = 'see flights.flights'",
            "SELECT * FROM flights f WHERE f.note = 'see flights.flights'",
        ),
        (
            'SELECT "public"."flights"."id" FROM "flights"."flights"',
            'SELECT "flights"."id" FROM "flights"',
        ),
        (
            "SELECT * FROM public.flights -- was public.flights\n"
            "WHERE x = 'it''s public.x'",
            "SELECT * FROM flights -- was public.flights\nWHERE x = 'it''s public.x'",
        ),
        (
            "SELECT /* public.flights */ flights.id FROM public.flights "
            "WHERE flights.id = :id",
            "SELECT /* public.flights */ flights.id FROM flights "
            "WHERE flights.id = :id",
        ),
        (
            "SELECT public.flights.id FROM public.flights; "
            "SELECT flights.id FROM flights.flights;",
            "SELECT flights.id FROM flights; SELECT flights.id FROM flights;",
        ),
        (
            "SELECT * FROM other_schema.flights",
            "SELECT * FROM other_schema.flights",
        ),
        (
            "WITH flights AS (SELECT id FROM raw_flights) "
            "SELECT flights.id FROM flights",
            "WITH flights AS (SELECT id FROM raw_flights) "
            "SELECT flights.id FROM flights",
        ),
        (
            "SELECT public.id FROM airports AS public",
            "SELECT public.id FROM airports AS public",
        ),
        ("", ""),
        ("   ", "   "),
        (";", ";"),
    ],
)
def test_strip_schema_qualifiers(sql: str, expected: str) -> None:
    assert _strip(sql) == expected


def test_strip_schema_qualifiers_database_name_variants() -> None:
    assert (
        _strip('SELECT * FROM heavyai.HEAVYAI."heavyai".flights', database="HEAVYAI")
        == "SELECT * FROM flights"
    )
    assert (
        _strip('SELECT * FROM "my-db"."my-db"."my-db".flights', database="my-db")
        == "SELECT * FROM flights"
    )
    assert (
        _strip("SELECT * FROM public.public.public.flights", database="")
        == "SELECT * FROM flights"
    )
    assert (
        _strip("SHOW CREATE TABLE other.flights", database="")
        == "SHOW CREATE TABLE other.flights"
    )


def test_strip_schema_qualifiers_falls_back_for_command_statements() -> None:
    assert _strip("SHOW CREATE TABLE public.flights") == "SHOW CREATE TABLE flights"


def test_strip_schema_qualifiers_falls_back_on_parse_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _strip("SELECT ((( FROM public.flights") == "SELECT ((( FROM flights"

    def _fail(*args: Any, **kwargs: Any) -> Any:
        raise SqlglotError("forced parse error")

    monkeypatch.setattr(heavydb_module.sqlglot, "parse", _fail)
    assert _strip("SELECT * FROM public.flights") == "SELECT * FROM flights"


def test_execute_strips_qualifiers_without_rewriting_literals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[tuple[str, Any]] = []

    class _Cursor:
        description = [("id",)]

        def __enter__(self) -> "_Cursor":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql, params))

        def fetchall(self) -> list[tuple[int]]:
            return [(1,)]

    class _Conn:
        def cursor(self) -> _Cursor:
            return _Cursor()

        def close(self) -> None:
            return None

    monkeypatch.setattr(heavydb_module, "_connect_with_timeout", lambda *args: _Conn())
    database = HeavyDBDatabase("heavydb://admin:pw@h.example.com:6274/flights")

    database.execute(
        "SELECT flights.id FROM public.flights WHERE url = 'docs/public.html' "
        "AND flights.id = :id",
        parameters={"id": 1},  # type: ignore[arg-type]
    )

    assert executed == [
        (
            "SELECT flights.id FROM flights WHERE url = 'docs/public.html' "
            "AND flights.id = :id",
            {"id": 1},
        )
    ]


def test_execute_strips_nested_dot_table_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[str] = []

    class _Cursor:
        description = [("id",)]

        def __enter__(self) -> "_Cursor":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            executed.append(sql)

        def fetchall(self) -> list[tuple[int]]:
            return [(1,)]

    class _Conn:
        def cursor(self) -> _Cursor:
            return _Cursor()

        def close(self) -> None:
            return None

    monkeypatch.setattr(heavydb_module, "_connect_with_timeout", lambda *args: _Conn())
    database = HeavyDBDatabase("heavydb://admin:pw@h.example.com:6274/flights")

    database.execute("SELECT * FROM flights.flights.flights.flights")

    assert executed == ["SELECT * FROM flights"]
