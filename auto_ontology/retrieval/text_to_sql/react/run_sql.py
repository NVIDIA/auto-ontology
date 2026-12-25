# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ReAct agent's ``run_sql`` tool: check a query against the catalog, then run it.

Checking comes first and is deterministic. A query naming a table or column
the catalog does not have is answered with exactly which names are unknown —
and the closest real ones — without touching the database. The fixed
pipeline's parser cannot do this: :func:`parse_query_slim` skips names it
cannot resolve rather than reporting them, because it was written to record
queries, not to judge them.

A query that passes runs read-only under the chat statement timeout, and the
first rows come back as text. The model uses the same tool to look at stored
values (``SELECT DISTINCT status FROM ...``) and to try a draft, so nothing
here assumes which of the two it is doing.
"""

from __future__ import annotations

import difflib
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.dal.datasources import (
    fetch_all_schema_ids,
    fetch_schema_ids_for_database,
)
from auto_ontology.retrieval.data_access.graph_schemas import get_schemas_by_ids
from auto_ontology.retrieval.text_to_sql.agents.sql_execution import (
    _deduplicate_result_columns,
    _sanitize_sql_for_dialect,
)
from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql
from auto_ontology.retrieval.text_to_sql.connector_routing import (
    databases_for_sql,
    resolve_connector_for_sql,
    wildcard_for,
)
from auto_ontology.retrieval.text_to_sql.react import config, fanout, replayable
from auto_ontology.retrieval.text_to_sql.react.context import SqlRun, ToolContext

logger = logging.getLogger(__name__)

_MAX_PROBLEMS = 10
_MAX_CELL_CHARS = 120

# Nodes that write or lock even under a SELECT root: Postgres runs DML inside a
# CTE, ``SELECT ... INTO`` creates a table, ``FOR UPDATE``/``FOR SHARE`` lock rows.
_WRITING_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Command,
    exp.Into,
    exp.Lock,
)

# A read-only transaction does not stop these: session advisory locks outlive
# the transaction and return to the pool, backend signalling and server file
# access ignore it, dblink writes over a connection of its own, and
# query_to_xml runs SQL from a string this check never sees.
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "currval",
        "lastval",
        "nextval",
        "setval",
        "set_config",
        "query_to_xml",
        "query_to_xmlschema",
        "query_to_xml_and_xmlschema",
        "cursor_to_xml",
        "cursor_to_xmlschema",
    }
)
_FORBIDDEN_FUNCTION_PREFIXES = ("pg_", "dblink", "lo_")
_ALLOWED_PG_FUNCTIONS = frozenset({"pg_typeof", "pg_column_size", "pg_size_pretty"})


class CatalogNames(Protocol):
    """What the hallucination check needs to know about the catalog."""

    def columns(self, table: str, schema: str | None) -> list[str] | None:
        """Column names of *table*, or ``None`` when the catalog has no such table."""

    def schemas_with(self, table: str) -> list[str]:
        """The schemas that have a table named *table*."""


class SchemaCatalog:
    """:class:`CatalogNames` over the catalog's in-memory :class:`Schema` objects."""

    def __init__(self, schemas: dict[str, Any]):
        self._schemas = schemas

    def _owners(self, table: str, schema: str | None) -> list[Any]:
        return [
            candidate
            for key, candidate in self._schemas.items()
            if (not schema or (key or "").lower() == schema.lower())
            and candidate.table_exists(table)
        ]

    def columns(self, table: str, schema: str | None) -> list[str] | None:
        """Column names of *table*; of every copy when no *schema* picks one.

        Which copy an unqualified name reads is the database's search path to
        decide, so none is guessed here: a column any copy has is known, and
        :func:`tables_not_shown` asks for the schema where it matters.
        """
        owners = self._owners(table, schema)
        if not owners:
            return None
        return list(dict.fromkeys(c for o in owners for c in _table_columns(o, table)))

    def schemas_with(self, table: str) -> list[str]:
        return [
            key
            for key, candidate in self._schemas.items()
            if key and candidate.table_exists(table)
        ]


def _table_columns(owner: Any, table: str) -> list[str]:
    columns_map = getattr(owner, "columns_map", None)
    if columns_map is not None:
        return list(columns_map.get(table.lower(), {}))
    node = owner.get_table_node(table)
    return list(owner.tables_to_columns.get(node, []))

    def schemas_with(self, table: str) -> list[str]:
        return [
            key
            for key, candidate in self._schemas.items()
            if key and candidate.table_exists(table)
        ]


@dataclass
class CheckResult:
    """A parsed query, or why it cannot run."""

    problems: list[str]
    statement: exp.Expression | None = None


def _derived_names(statement: exp.Expression) -> set[str]:
    """Names that are not catalog tables: CTEs and aliased subqueries."""
    names = {cte.alias_or_name.lower() for cte in statement.find_all(exp.CTE)}
    names |= {sq.alias.lower() for sq in statement.find_all(exp.Subquery) if sq.alias}
    return names


def _suggest(name: str, options: list[str]) -> str:
    close = difflib.get_close_matches(name.lower(), [o.lower() for o in options], n=3)
    return f" (did you mean: {', '.join(close)}?)" if close else ""


def catalog_table(name: str, schema: str | None, catalog: CatalogNames) -> str:
    """*name*, or the catalog's wildcard table when *name* reads some of its shards.

    BigQuery reads ``events_20210131`` and ``events_2021*`` from the same
    shards as ``events_*``, the one table the catalog holds for them; the
    query still runs as written.
    """
    if catalog.columns(name, schema) is not None:
        return name
    wildcard = wildcard_for(name)
    if wildcard and catalog.columns(wildcard, schema) is not None:
        return wildcard
    return name


# A CTE can read the ones before it, and itself with RECURSIVE. Some databases let
# it read itself without RECURSIVE, or later ones, always or only with RECURSIVE.
# MySQL lets it read no later ones, but MariaDB, which shares its dialect, does.
_READS_ITSELF = frozenset({"fabric", "oracle", "snowflake", "sqlite", "tsql"})
_READS_LATER = frozenset({"clickhouse", "hive", "sqlite", "teradata"})
_READS_LATER_IF_RECURSIVE = frozenset({"bigquery", "mysql", "postgres"})
# Names that differ only in case are the same in Dremio and Teradata, even in quotes.
# In the others, a setting of the server decides, so they can be the same. Snowflake
# has one for quoted names, but it is off by default, and its docs advise against it.
_IGNORES_CASE = frozenset(
    {"doris", "dremio", "fabric", "mysql", "singlestore", "starrocks", "teradata"}
)


def is_real_table(table: exp.Table, dialect: str | None) -> bool:
    """Whether *table* is a table of the database, not a CTE's name or an alias.

    Databases differ in when a name means a CTE, so this goes by *dialect*.

    SQL never qualifies a CTE's name, except for DuckDB's ``recurring.t``: inside
    the recursive CTE ``t``, all its rows so far. A name in a hint, like
    ``/*+ BROADCAST(o) */``, is an alias, and SQLGlot also makes a Table of the
    name of a function declared in WITH.
    """
    if not table.name or table.find_ancestor(exp.Hint, exp.UserDefinedFunction):
        return False
    ctes = _known_ctes(table, dialect)
    if table.args.get("db") or table.args.get("catalog"):
        if dialect != "duckdb" or table.db.lower() != "recurring":
            return True
        ctes = (cte for cte in ctes if _contains(cte, table))
    name = _folded(table.this, dialect)
    return not any(
        _folded(cte.args["alias"].this, dialect) == name
        for cte in ctes
        if not cte.args.get("scalar")  # a value, which ClickHouse can name in WITH
    )


def _folded(name: exp.Expression, dialect: str | None) -> str:
    """*name* as *dialect* compares it: in some, quotes keep its case."""
    if dialect in _IGNORES_CASE:
        return name.name.lower()
    return normalize_identifiers(name.copy(), dialect=dialect).name


def _known_ctes(table: exp.Table, dialect: str | None) -> Iterator[exp.CTE]:
    """The CTEs that can be read where *table* stands.

    Those of a WITH are known in its query, and to the CTEs after them.
    """
    node: exp.Expression = table
    while node.parent is not None:
        inner, node = node, node.parent
        if not isinstance(node, exp.With):
            clause = node.args.get("with_") or node.args.get("with")
            if clause is not None and clause is not inner:
                yield from clause.expressions
            continue
        if not isinstance(inner, exp.CTE):
            continue  # a function, which Trino can declare in WITH
        recursive = bool(node.args.get("recursive"))
        yield from node.expressions[: inner.index]
        if dialect in _READS_LATER or (
            recursive and dialect in _READS_LATER_IF_RECURSIVE
        ):
            yield from node.expressions[inner.index + 1 :]
        if (recursive or dialect in _READS_ITSELF) and _recurses(inner, table, dialect):
            yield inner


def _recurses(cte: exp.CTE, table: exp.Table, dialect: str | None) -> bool:
    """Whether *table* stands where *cte* can read itself.

    That is any branch of a UNION but the first, which starts the recursion. In
    DuckDB, it is only the last one, and none in a UNION BY NAME. In MariaDB, which
    shares MySQL's dialect, it can be any.
    """
    if dialect == "mysql":
        return True
    body = cte.this.unnest()
    if dialect == "duckdb":
        return (
            isinstance(body, exp.Union)
            and not body.args.get("by_name")
            and _contains(body.expression, table)
        )
    while isinstance(body, exp.SetOperation):
        body = body.this
    return not _contains(body, table)


def _contains(part: exp.Expression, table: exp.Table) -> bool:
    return any(t is table for t in part.find_all(exp.Table))


def scope_tables(select: exp.Select | None) -> list[exp.Expression]:
    """The FROM and JOIN sources of *select*, not of its subqueries."""
    if select is None:
        return []
    from_ = select.args.get("from_") or select.args.get("from")
    sources = [from_.this] if from_ is not None else []
    return sources + [join.this for join in select.args.get("joins") or []]


def _in_input(column: exp.Column, source: exp.Expression) -> bool:
    """Whether *column* is in what *source* reads, where its alias is unknown.

    SQLGlot hangs joins and pivots on a source too, but those can use the alias.
    """
    node: exp.Expression | None = column
    while node is not None and node.parent is not source:
        node = node.parent
    return node is not None and node.arg_key in ("this", "expressions")


def _joined(source: exp.Expression, column: exp.Column) -> Iterator[exp.Expression]:
    """*source* and the sources joined to it, as far as *column* can name them.

    SQLGlot parses ``(a JOIN b)`` as a Subquery, but its tables can be named
    outside it, unlike those of a SELECT; in SQLite, even if it has an alias.
    ClickHouse's ``a FINAL`` is wrapped too.
    """
    if isinstance(source, exp.Final) or (
        isinstance(source, exp.Subquery)
        and not isinstance(source.this, (exp.Select, exp.SetOperation))
    ):
        yield from _joined(source.this, column)
    if not _in_input(column, source):
        yield source
    for join in source.args.get("joins") or []:
        yield from _joined(join.this, column)


def _names(source: exp.Expression) -> list[str]:
    """What a column can call *source*, in lower case.

    BigQuery's ``UNNEST(...) AS c`` names the value, which SQLGlot keeps as the
    alias of a column.
    """
    name = source.alias_or_name
    return [n.lower() for n in ([name] if name else source.alias_column_names)]


def _selects_around(column: exp.Column) -> Iterator[exp.Select]:
    """The SELECTs whose sources *column* may be able to name, nearest first."""
    query = column.find_ancestor(exp.Select, exp.SetOperation)
    if isinstance(query, exp.SetOperation):
        # In its ORDER BY, some databases know what its branches read.
        yield from query.find_all(exp.Select)
    while query is not None:
        if isinstance(query, exp.Select):
            yield query
        query = query.find_ancestor(exp.CTE, exp.Select)
        while isinstance(query, exp.CTE):
            # A CTE knows nothing of the query that has it in its WITH.
            query = query.parent.parent.find_ancestor(exp.CTE, exp.Select)


def _sources_named(column: exp.Column) -> list[exp.Expression]:
    """The FROM and JOIN sources *column*'s qualifier can name.

    There can be several. If the nearest ``o`` lacks the column, some databases look
    for an ``o`` further out, and some let a query in FROM name the sources beside
    it. Same-named tables of two schemas, joined without aliases, all count as well,
    unless *column* says which schema it means.
    """
    schema = column.db.lower()
    sources: list[exp.Expression] = []
    for select in _selects_around(column):
        named = [
            source
            for top in scope_tables(select) + (select.args.get("laterals") or [])
            for source in _joined(top, column)
            if column.table.lower() in _names(source)
        ]
        if schema:
            # An alias hides the table's own name, so it is not the one meant.
            named = [s for s in named if not s.alias]
            named = [s for s in named if s.text("db").lower() == schema] or [
                s for s in named if not s.text("db")
            ]
        sources += named
    return sources


def find_unknown_names(
    statement: exp.Expression, catalog: CatalogNames, dialect: str | None = None
) -> list[str]:
    """Tables and columns *statement* names that the catalog does not have.

    A qualified column is checked against every source its qualifier can mean.
    An unqualified column is checked against every catalog table the query
    reads, and only when the query has no CTE or subquery that could be
    supplying it — a name that might be an inner query's output is not
    reported, because a false "unknown column" sends the model after a mistake
    it did not make.
    """
    derived = _derived_names(statement)
    output_aliases = {a.alias.lower() for a in statement.find_all(exp.Alias) if a.alias}

    problems: list[str] = []
    columns_of: dict[int, list[str] | None] = {}
    tables: dict[str, list[str] | None] = {}
    for table in statement.find_all(exp.Table):
        if not is_real_table(table, dialect):
            continue
        name = catalog_table(table.name, table.db or None, catalog)
        columns = catalog.columns(name, table.db or None)
        columns_of[id(table)] = columns
        tables[table.alias_or_name.lower()] = columns
        tables.setdefault(name.lower(), columns)
        if columns is None:
            note = ""
            if not table.db and table.name.lower() in derived:
                note = " (a CTE or subquery has this name, but cannot be read there)"
            problems.append(f"Unknown table: {table.sql()}{note}")

    known_columns = {
        c.lower() for columns in columns_of.values() if columns for c in columns
    }
    for column in statement.find_all(exp.Column):
        name = column.name
        if not name or isinstance(column.this, exp.Star):
            continue
        if column.find_ancestor(exp.FunctionSpecification):
            continue  # a parameter of a function declared in WITH
        qualifier = (column.table or "").lower()
        if qualifier:
            if sources := _sources_named(column):
                found = [columns_of.get(id(source)) for source in sources]
            else:
                found = [None if qualifier in derived else tables.get(qualifier)]
            if None in found:
                # A CTE or subquery, whose columns the catalog doesn't have, or a
                # table it doesn't have, which is already reported.
                continue
            columns = [c for cols in found for c in cols or []]
            if name.lower() not in {c.lower() for c in columns}:
                problems.append(
                    f"Unknown column: {column.table}.{name}{_suggest(name, columns)}"
                )
        elif (
            not derived
            and name.lower() not in output_aliases
            and tables
            and None not in columns_of.values()
            and name.lower() not in known_columns
        ):
            problems.append(
                f"Unknown column: {name}{_suggest(name, sorted(known_columns))}"
            )
    return list(dict.fromkeys(problems))[:_MAX_PROBLEMS]


def _function_name(func: exp.Func) -> str:
    name = func.name if isinstance(func, exp.Anonymous) else func.sql_name()
    return (name or "").lower()


def _is_forbidden_function(name: str) -> bool:
    if name in _ALLOWED_PG_FUNCTIONS:
        return False
    return name in _FORBIDDEN_FUNCTIONS or name.startswith(_FORBIDDEN_FUNCTION_PREFIXES)


def find_side_effects(statement: exp.Expression) -> list[str]:
    """Writes, locks and side-effecting calls anywhere in *statement*.

    A SELECT root is not enough to make a query read-only, so the whole tree is
    walked. This is the first line only: the database also runs agent SQL in a
    read-only transaction where it can (see ``execute_chat_sql``).
    """
    problems = [
        f"Not allowed in a read query: {type(node).__name__.upper()}"
        for node in statement.find_all(*_WRITING_NODES)
    ]
    problems += [
        f"Not allowed in a read query: function {name}()"
        for func in statement.find_all(exp.Func)
        if _is_forbidden_function(name := _function_name(func))
    ]
    return list(dict.fromkeys(problems))[:_MAX_PROBLEMS]


def check_read_query(sql: str, dialect: str | None) -> CheckResult:
    """Parse *sql* and refuse anything but one side-effect-free read.

    The gate for every model-written statement, wherever it is run from.
    """
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect or None) if s]
    except sqlglot.errors.ParseError as error:
        return CheckResult([f"SQL does not parse: {str(error).splitlines()[0]}"])
    if len(statements) != 1:
        return CheckResult(["Send exactly one SQL statement."])
    statement = statements[0]
    if not isinstance(statement, exp.Query):
        return CheckResult(["Only read queries (SELECT or WITH … SELECT) can run."])
    return CheckResult(find_side_effects(statement), statement)


def check_sql(sql: str, dialect: str | None, catalog: CatalogNames) -> CheckResult:
    """Parse *sql*, refuse anything but one side-effect-free read, find unknown names."""
    check = check_read_query(sql, dialect)
    if check.problems:
        return CheckResult(check.problems)
    return CheckResult(
        find_unknown_names(check.statement, catalog, dialect), check.statement
    )


def catalog_for(ctx: ToolContext, connector: SQLDatabase) -> CatalogNames:
    """The catalog of *connector*'s database, loaded once per episode.

    Scoped to one database because the schema map is keyed by schema name
    alone: two databases that both have ``public`` would otherwise merge into
    one entry, and a query could pass on a table only the other one has.
    """
    database_name = getattr(connector, "database_name", None)
    if database_name not in ctx.schemas:
        if not database_name:
            schemas = get_schemas_by_ids(fetch_all_schema_ids())
        elif schema_ids := fetch_schema_ids_for_database(database_name):
            schemas = get_schemas_by_ids(schema_ids)
        else:
            # A named database with no schemas has no tables. It must not borrow
            # every other database's: the loader reads an empty id list as "all".
            schemas = {}
        ctx.schemas[database_name] = schemas
    return SchemaCatalog(ctx.schemas[database_name])


def tables_not_shown(
    statement: exp.Expression,
    ctx: ToolContext,
    catalog: CatalogNames,
    dialect: str | None = None,
) -> list[str]:
    """Catalog tables *statement* reads that no ``retrieve`` result named.

    The prompt tells the model to use only what ``retrieve`` showed, and this
    is what holds it to that: a real table it never retrieved comes without
    its description, its term or the SIMILAR line that says it is one of two
    copies. A name is matched as the table it resolves to, so neither side can
    stand in for a same-named table in another schema.
    """
    problems = []
    for table in statement.find_all(exp.Table):
        if not is_real_table(table, dialect):
            continue
        name = catalog_table(table.name, table.db or None, catalog)
        owners = catalog.schemas_with(name)
        if ctx.was_shown(table.db or None, name, owners):
            continue
        if not table.db and len(owners) > 1:
            problems.append(
                f"Ambiguous: {table.name} is in {', '.join(sorted(owners))}. "
                "Name its schema."
            )
            continue
        problems.append(
            f"Not in view: {'.'.join(p for p in (table.db, table.name) if p)}. "
            "Retrieve it (its exact name works) before using it."
        )
    return list(dict.fromkeys(problems))[:_MAX_PROBLEMS]


def bound_catalog(connector: SQLDatabase) -> str | None:
    """The catalog *connector* is bound to; ``None`` on a two-level engine.

    Read from the connector's own :meth:`qualify`, which is the one place that
    knows its naming rule. ``database_name`` cannot stand in for it: that is
    the catalog on Trino, Databricks and Kyuubi but the database everywhere else.
    """
    qualify = getattr(connector, "qualify", None)
    if qualify is None:
        return None
    try:
        reference = qualify("probe_schema", "probe_table")
        dialect = getattr(connector, "dialect", None) or None
        return exp.to_table(reference, dialect=dialect).catalog or None
    except (ValueError, sqlglot.errors.ParseError):
        return None


def foreign_catalogs(statement: exp.Expression, catalog: str) -> list[str]:
    """Tables *statement* names under a catalog other than *catalog*.

    The connection is bound to one catalog, so ``other.sales.orders`` would read
    a catalog the agent was never given, wherever the credential can reach.
    """
    problems = [
        f"Not allowed: catalog {table.catalog!r} in {table.catalog}.{table.db}."
        f"{table.name}. This database's catalog is {catalog!r}; leave the catalog "
        "out or use it."
        for table in statement.find_all(exp.Table)
        if table.catalog and table.catalog.lower() != catalog.lower()
    ]
    return list(dict.fromkeys(problems))[:_MAX_PROBLEMS]


def check_query(ctx: ToolContext, connector: SQLDatabase, sql: str) -> CheckResult:
    """:func:`check_sql` against *connector*'s catalog, then against what is in view."""
    catalog = catalog_for(ctx, connector)
    dialect = getattr(connector, "dialect", None)
    check = check_sql(sql, dialect, catalog)
    if check.problems or check.statement is None:
        return check
    if bound := bound_catalog(connector):
        if problems := foreign_catalogs(check.statement, bound):
            return CheckResult(problems, check.statement)
    if problems := _stale_reviewed_sql(ctx, connector, sql):
        return CheckResult(problems, check.statement)
    return CheckResult(
        tables_not_shown(check.statement, ctx, catalog, dialect), check.statement
    )


def _stale_reviewed_sql(
    ctx: ToolContext, connector: SQLDatabase, sql: str
) -> list[str]:
    """Remembered per episode, so submit does not repeat the run_sql lookup.

    A store failure skips the guard instead of failing the tool; the warehouse
    still rejects SQL that no longer binds. Failures are not remembered.
    """
    database_name = getattr(connector, "database_name", None)
    if not database_name or ctx.incompatible_reviewed_sql is None:
        return []
    key = (database_name, sql.strip(" ;\r\n\t"))
    if key not in ctx.reviewed_sql_checks:
        try:
            ctx.reviewed_sql_checks[key] = ctx.incompatible_reviewed_sql(*key)
        except Exception:  # noqa: BLE001 — the store must not end the episode
            logger.warning("Reviewed SQL drift check failed", exc_info=True)
            return []
    return ctx.reviewed_sql_checks[key]


def join_fanouts(
    ctx: ToolContext, connector: SQLDatabase, statement: exp.Expression | None
) -> list[fanout.Fanout]:
    """Aggregates in *statement* that a join repeats (:mod:`.fanout`)."""
    if statement is None:
        return []
    database_name = getattr(connector, "database_name", None)
    catalog = catalog_for(ctx, connector)
    return fanout.safe_find_fanouts(statement, catalog, ctx, database_name)


def connector_for(ctx: ToolContext, sql: str | None = None) -> SQLDatabase | None:
    """The database the episode's SQL runs on.

    The target database when the caller named one; otherwise the only one
    configured, or the connector that owns the tables ``retrieve`` has shown.
    When those span several databases, *sql* decides: the one database
    holding every table it reads.
    """
    if ctx.database_name:
        for connector in ctx.connectors:
            if getattr(connector, "database_name", None) == ctx.database_name:
                return connector
    if len(ctx.connectors) == 1:
        return ctx.connectors[0]
    return resolve_connector_for_sql(
        list(ctx.seen_tables.values()), ctx.connectors, sql
    )


def no_database_error(ctx: ToolContext, sql: str) -> str:
    """Why :func:`connector_for` found no database for *sql*."""
    candidates = databases_for_sql(list(ctx.seen_tables.values()), ctx.connectors, sql)
    if len(candidates) > 1:
        return (
            "Error: the tables this query reads are in more than one database "
            f"({', '.join(candidates)}), and the query cannot say which. Use "
            "tables only one of them has."
        )
    shown = sorted(
        {
            str(name)
            for t in ctx.seen_tables.values()
            if (name := t.get("database_name"))
        }
    )
    if len(shown) > 1:
        return (
            "Error: no single shown database holds every table this query reads. "
            f"Shown databases: {', '.join(shown)}. Query one database at a time."
        )
    return "Error: no database to run on. Retrieve the tables you need first."


def _cell(value: Any) -> str:
    text = "NULL" if value is None else str(value)
    return text if len(text) <= _MAX_CELL_CHARS else text[: _MAX_CELL_CHARS - 1] + "…"


def render_rows(frame: Any) -> str:
    """The first rows of *frame* as pipe-separated text, with the total count."""
    total = len(frame)
    if total == 0:
        return (
            "0 rows. If rows were expected, check the filter literals against the "
            "stored values (SELECT DISTINCT <column> ...)."
        )
    shown = frame.head(config.max_result_rows())
    header = " | ".join(str(c) for c in shown.columns)
    lines = [header] + [
        " | ".join(_cell(v) for v in row) for row in shown.itertuples(index=False)
    ]
    summary = f"{total} rows" + (
        f", first {len(shown)} shown" if total > len(shown) else ""
    )
    return summary + "\n" + "\n".join(lines)


def _clip(text: str, reserve: int = 0) -> str:
    """*text* within the observation limit, less *reserve* chars kept for a note."""
    limit = config.max_observation_chars() - reserve
    return text if len(text) <= limit else text[: max(limit - 1, 0)] + "…"


def run_sql(ctx: ToolContext, sql: str) -> str:
    """Check *sql* against the catalog and, if it passes, run it."""
    sql = (sql or "").strip().rstrip(";")
    if not sql:
        return "Error: sql is empty."
    if ctx.sql_runs >= config.max_sql_runs():
        if config.submit_tool_enabled():
            return (
                "Error: no run_sql calls left in this episode. Submit your best query."
            )
        return (
            "Error: no exploratory run_sql calls left in this episode. Run your "
            "best query with final=true."
        )
    connector = connector_for(ctx, sql)
    if connector is None:
        return no_database_error(ctx, sql)
    dialect = getattr(connector, "dialect", None)
    check = check_query(ctx, connector, sql)
    if check.problems:
        return "Not run. Fix these first:\n- " + "\n- ".join(check.problems)

    ctx.sql_runs += 1
    try:
        frame = execute_chat_sql(
            connector,
            _sanitize_sql_for_dialect(sql, dialect or ""),
            kind="ReAct agent SQL",
        )
    except Exception as error:  # noqa: BLE001 — the model must see the failure
        logger.info("ReAct run_sql failed: %s", error)
        return _clip(f"Error from the database: {' '.join(str(error).split())}")
    if (
        config.empty_result_check_enabled()
        and replayable.found_nothing(replayable.frame_rows(frame))
        and replayable.reads_data(check.statement) is True
    ):
        ctx.saw_empty_source_probe = True
    ctx.last_run = SqlRun(sql, connector, frame)
    frame = _deduplicate_result_columns(frame)
    hint = fanout.run_sql_hint(
        join_fanouts(ctx, connector, check.statement),
        config.max_observation_chars() // 2,
    )
    text = render_rows(frame)
    if config.grep_enabled():
        text = _save_page(ctx, frame, text, reserve=len(hint))
    return _clip(text, reserve=len(hint)) + hint


def _save_page(ctx: ToolContext, frame: Any, text: str, reserve: int = 0) -> str:
    """Keep a result too long to show for ``grep``, and say so on its first line.

    The note goes on the summary line because clipping keeps the start.
    *reserve* is room :func:`_clip` will keep for a note after the rows.
    """
    if (
        len(frame) <= config.max_result_rows()
        and len(text) <= config.max_observation_chars() - reserve
    ):
        return text
    kept = frame.head(config.max_page_rows())
    ctx.pages.append(kept)
    page = len(ctx.pages)
    rows = (
        f"all {len(kept)} rows"
        if len(kept) == len(frame)
        else f"its first {len(kept)} rows"
    )
    summary, _, rest = text.partition("\n")
    note = (
        f"{summary}. Saved as page {page}: grep(page={page}, pattern=...) "
        f"searches {rows}, and offset reads further rows."
    )
    return note + "\n" + rest
