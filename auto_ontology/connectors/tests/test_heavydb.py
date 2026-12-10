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
