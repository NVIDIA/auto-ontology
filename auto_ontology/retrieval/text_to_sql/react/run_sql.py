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
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, build_scope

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
from auto_ontology.retrieval.text_to_sql.chat_sql import (
    ReadOnlyViolation,
    check_read_tokens,
    execute_chat_sql,
)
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
# CTE, ``SELECT ... INTO`` creates a table, ``FOR UPDATE``/``FOR SHARE`` lock
# rows, and ``NEXT VALUE FOR`` advances a sequence.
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
    exp.NextValueFor,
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
_SQL_SERVER_PASS_THROUGH_FUNCTIONS = frozenset(
    {"openquery", "openrowset", "opendatasource"}
)
# A SQL Server base-table method needs both a known method name and a
# verified receiver. A name alone cannot distinguish it from a catalog call.
_SQL_SERVER_COLUMN_METHODS = frozenset(
    {
        "exist",
        "nodes",
        "query",
        "value",
        "asbinaryzm",
        "asgml",
        "astextzm",
        "bufferwithcurves",
        "bufferwithtolerance",
        "curven",
        "curvetolinewithtolerance",
        "envelopeangle",
        "envelopecenter",
        "filter",
        "getancestor",
        "getdescendant",
        "getlevel",
        "getreparentedvalue",
        "hasm",
        "hasz",
        "instanceof",
        "isdescendantof",
        "isnull",
        "lat",
        "long",
        "m",
        "makevalid",
        "numcurves",
        "reduce",
        "reorientobject",
        "shortestlineto",
        "starea",
        "stasbinary",
        "stastext",
        "stboundary",
        "stbuffer",
        "stcentroid",
        "stcontains",
        "stconvexhull",
        "stcrosses",
        "stdifference",
        "stdimension",
        "stdisjoint",
        "stdistance",
        "stendpoint",
        "stenvelope",
        "stequals",
        "stexteriorring",
        "stgeometryn",
        "stgeometrytype",
        "stinteriorringn",
        "stintersection",
        "stintersects",
        "stisclosed",
        "stisempty",
        "stisring",
        "stissimple",
        "stisvalid",
        "stlength",
        "stnumcurves",
        "stnumgeometries",
        "stnuminteriorring",
        "stnumpoints",
        "stoverlaps",
        "stpointn",
        "stpointonsurface",
        "strelate",
        "stsrid",
        "ststartpoint",
        "stsymdifference",
        "sttouches",
        "stunion",
        "stwithin",
        "stx",
        "sty",
        "tostring",
        "z",
    }
)


class CatalogNames(Protocol):
    """What the hallucination check needs to know about the catalog."""

    def columns(self, table: str, schema: str | None) -> list[str] | None:
        """Column names of *table*, or ``None`` when the catalog has no such table."""

    def schemas_with(self, table: str) -> list[str]:
        """The schemas that have a table named *table*."""


class SchemaCatalog:
    """:class:`CatalogNames` over the catalog's in-memory :class:`Schema` objects."""

    def __init__(
        self, schemas: dict[str, Any], *, identifier_case_sensitive: bool = True
    ) -> None:
        self._schemas = schemas
        self._identifier_key = str if identifier_case_sensitive else str.lower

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

    def original_columns(self, table: str, schema: str | None) -> set[str]:
        """Use a single physical table for T-SQL receivers, never the folded union."""
        # An unqualified name can bind to the login's default schema, including
        # one omitted from the ingested allowlist. Do not guess the search path.
        if not schema:
            return set()
        key = self._identifier_key
        # The graph loader folds the dictionary key even for case-sensitive
        # databases. Only the physical schema/table pair can prove ownership.
        matches = [
            (owner, physical_schema, name)
            for owner in self._schemas.values()
            if getattr(owner, "tables_df", None) is not None
            for physical_schema, name in owner.tables_df[
                ["table_schema", "table_name"]
            ].itertuples(index=False, name=None)
            if key(physical_schema) == key(schema) and key(name) == key(table)
        ]
        if len(matches) != 1:
            return set()
        owner, physical_schema, name = matches[0]
        columns = getattr(owner, "columns_df", None)
        if columns is None:
            return set()
        selected = (columns["table_schema"] == physical_schema) & (
            columns["table_name"] == name
        )
        return set(columns.loc[selected, "column_name"])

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


def find_unknown_names(statement: exp.Expression, catalog: CatalogNames) -> list[str]:
    """Tables and columns *statement* names that the catalog does not have.

    Qualified columns are checked against the table their qualifier points at.
    An unqualified column is checked against every catalog table the query
    reads, and only when the query has no CTE or subquery that could be
    supplying it — a name that might be an inner query's output is not
    reported, because a false "unknown column" sends the model after a mistake
    it did not make.
    """
    derived = _derived_names(statement)
    output_aliases = {a.alias.lower() for a in statement.find_all(exp.Alias) if a.alias}

    problems: list[str] = []
    tables: dict[str, list[str] | None] = {}
    for table in statement.find_all(exp.Table):
        name = table.name
        if not name or name.lower() in derived:
            continue
        name = catalog_table(name, table.db or None, catalog)
        columns = catalog.columns(name, table.db or None)
        tables[table.alias_or_name.lower()] = columns
        tables.setdefault(name.lower(), columns)
        if columns is None:
            problems.append(f"Unknown table: {table.sql()}")

    known_columns = {
        c.lower() for columns in tables.values() if columns for c in columns
    }
    for column in statement.find_all(exp.Column):
        name = column.name
        if not name or isinstance(column.this, exp.Star):
            continue
        qualifier = (column.table or "").lower()
        if qualifier:
            if qualifier in derived or qualifier not in tables:
                continue
            columns = tables[qualifier]
            if columns is not None and name.lower() not in {c.lower() for c in columns}:
                problems.append(
                    f"Unknown column: {column.table}.{name}{_suggest(name, columns)}"
                )
        elif (
            not derived
            and name.lower() not in output_aliases
            and tables
            and all(cols is not None for cols in tables.values())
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
        if dialect == "tsql":
            check_read_tokens(sql, dialect)
        statements = [s for s in sqlglot.parse(sql, read=dialect or None) if s]
    except ReadOnlyViolation as error:
        return CheckResult([str(error)])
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
    return CheckResult(find_unknown_names(check.statement, catalog), check.statement)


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
    return SchemaCatalog(
        ctx.schemas[database_name],
        identifier_case_sensitive=getattr(connector, "identifier_case_sensitive", True)
        is not False,
    )


def tables_not_shown(
    statement: exp.Expression, ctx: ToolContext, catalog: CatalogNames
) -> list[str]:
    """Catalog tables *statement* reads that no ``retrieve`` result named.

    The prompt tells the model to use only what ``retrieve`` showed, and this
    is what holds it to that: a real table it never retrieved comes without
    its description, its term or the SIMILAR line that says it is one of two
    copies. A name is matched as the table it resolves to, so neither side can
    stand in for a same-named table in another schema.
    """
    derived = _derived_names(statement)
    problems = []
    for table in statement.find_all(exp.Table):
        if not table.name or table.name.lower() in derived:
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
    """The catalog or database *connector* binds for multipart references.

    Use the explicit binding when the connector provides it. Otherwise, read
    the catalog from the connector's own :meth:`qualify` naming rule.
    """
    catalog = getattr(connector, "bound_catalog", None)
    if isinstance(catalog, str) and catalog:
        return catalog
    qualify = getattr(connector, "qualify", None)
    if qualify is None:
        return None
    try:
        reference = qualify("probe_schema", "probe_table")
        dialect = getattr(connector, "dialect", None) or None
        return exp.to_table(reference, dialect=dialect).catalog or None
    except (ValueError, sqlglot.errors.ParseError):
        return None


def _dot_chain(dot: exp.Dot) -> list[exp.Expression]:
    """Return every segment of a left-nested ``Dot`` chain from root to leaf."""
    parts: list[exp.Expression] = []
    current: exp.Expression = dot
    while isinstance(current, exp.Dot):
        parts.append(current.expression)
        current = current.this
    parts.append(current)
    parts.reverse()
    return parts


def _is_sql_server_column_method(name: str) -> bool:
    return name in _SQL_SERVER_COLUMN_METHODS


def _declared_column_aliases(
    node: exp.Expression | None, src: Scope, key: Callable[[str], str]
) -> set[str] | None:
    """Return visible column aliases declared on a CTE or derived table."""
    if node is not None:
        node_aliases = getattr(node, "alias_column_names", None)
        if node_aliases:
            return {key(name) for name in node_aliases if name}
    parent = src.expression.parent
    while isinstance(parent, (exp.Subquery, exp.CTE)):
        parent_aliases = getattr(parent, "alias_column_names", None)
        if parent_aliases:
            return {key(name) for name in parent_aliases if name}
        if parent.args.get("alias") is not None:
            break
        parent = parent.parent
    return None


# T-SQL built-in table-valued functions whose positional arguments name tables
# (which sqlglot parses as Column expressions) rather than scalar column values.
_SQL_SERVER_TABLE_ARG_TVFS: dict[str, tuple[int, ...]] = {
    "containstable": (0,),
    "freetexttable": (0,),
    "semantickeyphrasetable": (0,),
    "semanticsimilaritytable": (0,),
    "semanticsimilaritydetailstable": (0, 3),
}


def _enclosing_on_join_under(
    expr: exp.Expression | None, select_expr: exp.Expression
) -> exp.Join | None:
    """Return the innermost ``JOIN`` under *select_expr* whose ``ON`` clause holds *expr*."""
    node = expr
    while node is not None and node is not select_expr:
        parent = node.parent
        if isinstance(parent, exp.Join) and parent.args.get("on") is node:
            return parent
        node = parent
    return None


def _source_visible_at_join(
    source_node: exp.Expression | None,
    target_join: exp.Join,
    select_expr: exp.Expression,
    *,
    include_target: bool,
) -> bool:
    """True when *source_node* is bound before (or at) *target_join* in its join group.

    Handles both direct ``SELECT`` joins and joins attached to the leading
    ``Table`` or ``Subquery`` of a parenthesized ``FROM`` / ``JOIN`` group.
    """
    owner = target_join.parent
    if owner is None or source_node is None:
        return False
    joins = owner.args.get("joins") or []
    if target_join not in joins:
        return False
    cutoff = joins.index(target_join)
    if source_node is owner:
        return True
    child: exp.Expression | None = source_node
    while child is not None and child is not select_expr:
        if child.parent is owner:
            if child in joins:
                idx = joins.index(child)
                return idx <= cutoff if include_target else idx < cutoff
            if owner is select_expr:
                return child is select_expr.args.get("from_")
            return child is owner.this
        child = child.parent
    return False


def _visible_sources_for_dot(
    dot: exp.Dot, scopes_by_expr: dict[int, Scope], key: Callable[[str], str]
) -> dict[str, tuple[exp.Expression | None, exp.Table | Scope]]:
    """Return only table/derived-table sources visible in *dot*'s lexical scope."""
    current_node = dot.parent
    scope: Scope | None = None
    while current_node is not None:
        if (found := scopes_by_expr.get(id(current_node))) is not None:
            scope = found
            break
        current_node = current_node.parent
    if scope is None:
        return {}

    sources: dict[str, tuple[exp.Expression | None, exp.Table | Scope]] = {}
    current_scope: Scope | None = scope
    origin_expr: exp.Expression = dot
    while current_scope is not None:
        # In SQL Server, a JOIN ... ON condition can only see sources bound at
        # or before that JOIN within its join group; later joins (including in
        # parenthesized FROM groups) and outside groups are out of scope.
        on_join = (
            _enclosing_on_join_under(origin_expr, current_scope.expression)
            if isinstance(current_scope.expression, exp.Select)
            else None
        )

        for name, (node, src) in current_scope.selected_sources.items():
            if on_join is not None and not _source_visible_at_join(
                node, on_join, current_scope.expression, include_target=True
            ):
                continue
            sources.setdefault(key(name), (node, src))
        parent_selected = (
            current_scope.parent.selected_sources
            if current_scope.parent is not None
            else {}
        )
        apply_join = (
            current_scope.expression.parent
            if current_scope.is_udtf
            and current_scope.parent is not None
            and isinstance(current_scope.parent.expression, exp.Select)
            and isinstance(current_scope.expression.parent, exp.Join)
            else None
        )
        for name, src in current_scope.lateral_sources.items():
            parent_entry = parent_selected.get(name)
            node = (
                parent_entry[0]
                if parent_entry is not None and parent_entry[1] is src
                else None
            )
            if apply_join is not None and current_scope.parent is not None:
                if not _source_visible_at_join(
                    node,
                    apply_join,
                    current_scope.parent.expression,
                    include_target=False,
                ):
                    continue
            sources.setdefault(key(name), (node, src))
        if not current_scope.can_be_correlated:
            break
        if current_scope.is_udtf and current_scope.parent is not None:
            # A lateral/APPLY source sees only earlier siblings (already added
            # from lateral_sources) and scopes enclosing the parent SELECT, not
            # itself or later sibling joins in parent.selected_sources.
            if not current_scope.parent.can_be_correlated:
                break
            origin_expr = current_scope.parent.expression
            current_scope = current_scope.parent.parent
            continue
        origin_expr = current_scope.expression
        current_scope = current_scope.parent
    return sources


def _source_columns(
    node: exp.Expression | None,
    src: exp.Table | Scope,
    scopes_by_expr: dict[int, Scope],
    schema_catalog: CatalogNames | None,
    seen: frozenset[int],
    key: Callable[[str], str],
) -> set[str]:
    """Return visible column names proven to exist on *src* (empty if unknown)."""
    if isinstance(src, Scope):
        return _scope_output_columns(
            node, src, scopes_by_expr, schema_catalog, seen, key
        )
    if isinstance(src, exp.Table) and schema_catalog is not None:
        if key is str and isinstance(schema_catalog, SchemaCatalog):
            return schema_catalog.original_columns(src.name, src.db or None)
        resolved = catalog_table(src.name, src.db or None, schema_catalog)
        columns = schema_catalog.columns(resolved, src.db or None)
        if columns is not None:
            return {key(c) for c in columns}
    return set()


def _scope_output_columns(
    node: exp.Expression | None,
    src: Scope,
    scopes_by_expr: dict[int, Scope],
    schema_catalog: CatalogNames | None,
    seen: frozenset[int],
    key: Callable[[str], str],
) -> set[str]:
    """Return visible column names proven to be exposed by a derived/CTE/APPLY scope."""
    scope_id = id(src)
    if scope_id in seen:
        return set()
    next_seen = seen | {scope_id}

    declared = _declared_column_aliases(node, src, key)
    if declared is not None:
        return declared

    output_expr = src.expression
    inner_scope: Scope | None = src
    if isinstance(output_expr, exp.Lateral) and isinstance(
        output_expr.this, (exp.Subquery, exp.Query)
    ):
        output_expr = output_expr.this
        query_node: exp.Expression = output_expr
        while isinstance(query_node, exp.Subquery) and query_node.this is not None:
            query_node = query_node.this
        inner_scope = scopes_by_expr.get(id(query_node))

    columns = {key(name) for name in output_expr.named_selects if name and name != "*"}
    if inner_scope is not None:
        branch_scope = (
            inner_scope.union_scopes[0]
            if getattr(inner_scope, "union_scopes", None)
            else inner_scope
        )
        for select_expr in getattr(output_expr, "selects", ()):
            if isinstance(select_expr, exp.Star):
                for _name, (
                    child_node,
                    child_src,
                ) in branch_scope.selected_sources.items():
                    columns |= _source_columns(
                        child_node,
                        child_src,
                        scopes_by_expr,
                        schema_catalog,
                        next_seen,
                        key,
                    )
            elif isinstance(select_expr, exp.Column) and isinstance(
                select_expr.this, exp.Star
            ):
                qualifier = key(select_expr.table or "")
                for name, (
                    child_node,
                    child_src,
                ) in branch_scope.selected_sources.items():
                    if key(name) == qualifier:
                        columns |= _source_columns(
                            child_node,
                            child_src,
                            scopes_by_expr,
                            schema_catalog,
                            next_seen,
                            key,
                        )
    return columns


def _is_scoped_column_method(
    dot: exp.Dot,
    receiver_name: str,
    column_name: str,
    func_name: str,
    scopes_by_expr: dict[int, Scope],
    schema_catalog: CatalogNames | None,
    key: Callable[[str], str] = str,
) -> bool:
    """True when ``receiver.column.func(...)`` resolves to a column in *dot*'s scope."""
    # A different spelling may denote a catalog on a case-sensitive server.
    entry = _visible_sources_for_dot(dot, scopes_by_expr, key).get(key(receiver_name))
    if entry is None:
        return False
    node, src = entry
    if (
        isinstance(src, exp.Table)
        and key is str
        and not _is_sql_server_column_method(func_name)
    ):
        return False
    return key(column_name) in _source_columns(
        node, src, scopes_by_expr, schema_catalog, frozenset(), key
    )


def catalog_scope_problems(
    statement: exp.Expression,
    catalog: str,
    dialect: str | None,
    *,
    schema_catalog: CatalogNames | None = None,
    case_sensitive: bool = False,
) -> list[str]:
    """Check multipart table and function names against the connector's catalog binding."""
    is_sql_server = dialect == "tsql"
    # SQL Server can use a case-sensitive server collation for database names.
    normalize = str if case_sensitive else str.lower
    bound_name = normalize(catalog)
    problems = []
    for table in statement.find_all(exp.Table):
        # sqlglot stores the extra component of a server-qualified reference in
        # a Dot under the Table, with the server itself in the catalog position.
        if is_sql_server and isinstance(table.this, exp.Dot):
            problems.append(
                "Not allowed: SQL Server table references must omit the server name."
            )
            continue
        name = normalize(table.catalog)
        if name and name != bound_name:
            problems.append(
                f"Not allowed: catalog {table.catalog!r} in {table.catalog}.{table.db}."
                f"{table.name}. This database's catalog is {catalog!r}; leave the catalog "
                "out or use it."
            )
    if not is_sql_server:
        return list(dict.fromkeys(problems))[:_MAX_PROBLEMS]
    # Table-referencing TVFs such as FREETEXTTABLE(OtherDb.dbo.docs, ...) parse
    # three-part table names as Column(db=OtherDb, table=dbo, this=docs) in
    # specific table-argument positions. Decode only those positions as table
    # references so scalar column arguments (e.g. STRING_SPLIT(dbo.orders.tags, ','))
    # go through ordinary four-part column validation below.
    tvf_table_arg_ids: set[int] = set()
    for container in statement.find_all((exp.Table, exp.Lateral)):
        func = container.this
        if not isinstance(func, exp.Func):
            continue
        func_name = (
            func.name.lower()
            if isinstance(func, exp.Anonymous)
            else func.sql_name().lower()
        )
        arg_positions = _SQL_SERVER_TABLE_ARG_TVFS.get(func_name)
        if not arg_positions:
            continue
        func_args = (
            list(func.expressions)
            if isinstance(func, exp.Anonymous)
            else list(func.iter_expressions())
        )
        for pos in arg_positions:
            if pos >= len(func_args):
                continue
            arg = func_args[pos]
            if not isinstance(arg, exp.Column):
                continue
            tvf_table_arg_ids.add(id(arg))
            if arg.catalog:
                problems.append(
                    "Not allowed: SQL Server table references must omit the server name."
                )
                continue
            if arg.db:
                arg_cat = normalize(arg.db)
                if arg_cat != bound_name:
                    problems.append(
                        f"Not allowed: catalog {arg.db!r} in {arg.db}.{arg.table}."
                        f"{arg.name}. This database's catalog is {catalog!r}; leave the "
                        "catalog out or use it."
                    )
    for column in statement.find_all(exp.Column):
        if id(column) in tvf_table_arg_ids or not column.catalog:
            continue
        col_cat = normalize(column.catalog)
        if col_cat != bound_name:
            problems.append(
                f"Not allowed: catalog {column.catalog!r} in {column.catalog}."
                f"{column.db}.{column.table}.{column.name}. This database's catalog "
                f"is {catalog!r}; leave the catalog out or use it."
            )
    root_scope = build_scope(statement)
    scopes_by_expr = (
        {id(scope.expression): scope for scope in root_scope.traverse()}
        if root_scope is not None
        else {}
    )
    for dot in statement.find_all(exp.Dot):
        if not isinstance(dot.expression, exp.Func):
            continue
        parts = _dot_chain(dot)
        if len(parts) >= 4:
            # A chain has calls after alias.column. A server-qualified
            # function has a third identifier instead. Nested calls are
            # visited independently, including any arguments they contain.
            if all(
                isinstance(part, exp.Func) for part in parts[2:]
            ) and _is_scoped_column_method(
                dot,
                parts[0].name,
                parts[1].name,
                _function_name(parts[2]),
                scopes_by_expr,
                schema_catalog,
            ):
                continue
            problems.append(
                "Not allowed: SQL Server function references must omit the server name."
            )
            continue
        if len(parts) == 3:
            cat_raw = parts[0].name
            schema_raw = parts[1].name
            func_raw = _function_name(dot.expression)
            if _is_scoped_column_method(
                dot,
                cat_raw,
                schema_raw,
                func_raw,
                scopes_by_expr,
                schema_catalog,
            ):
                # Column method call on a column visible in this lexical scope
                # (e.g. o.payload.value(...)), not a catalog.schema.function().
                continue
            cat_name = normalize(cat_raw)
            if cat_name and cat_name != bound_name:
                entry = _visible_sources_for_dot(dot, scopes_by_expr, str).get(cat_raw)
                if (
                    entry
                    and isinstance(entry[1], exp.Table)
                    and not entry[1].db
                    and _is_sql_server_column_method(func_raw)
                ):
                    problems.append(
                        f"Cannot verify SQL Server column method {cat_raw}.{schema_raw}.{func_raw}(). "
                        f"Qualify table {entry[1].name!r} with its schema and retry."
                    )
                    continue
                problems.append(
                    f"Not allowed: catalog {cat_raw!r} in "
                    f"{cat_raw}.{schema_raw}.{func_raw}(). This database's "
                    f"catalog is {catalog!r}; leave the catalog out or use it."
                )
    return list(dict.fromkeys(problems))[:_MAX_PROBLEMS]


def sql_server_catalog_scope_problems(
    statement: exp.Expression,
    connector: SQLDatabase,
    *,
    schema_catalog: CatalogNames | None = None,
) -> list[str]:
    """Reject remote query sources and enforce the connector's catalog binding.

    Only connectors that opt into ``requires_bound_catalog`` (such as
    :class:`~auto_ontology.connectors.mssql.MSSQLDatabase`) fail closed when
    no bound catalog is reported, so other ``tsql``-dialect connectors (such as
    Fabric on its ``tsql`` fallback) are not blocked.
    """
    pass_through = [
        f"Not allowed: SQL Server pass-through function {name.upper()}()."
        for func in statement.find_all(exp.Func)
        if (name := _function_name(func)) in _SQL_SERVER_PASS_THROUGH_FUNCTIONS
    ]
    if pass_through:
        return list(dict.fromkeys(pass_through))[:_MAX_PROBLEMS]

    catalog = bound_catalog(connector)
    if not catalog:
        if getattr(connector, "requires_bound_catalog", False):
            return ["Could not verify the SQL Server database binding."]
        return []
    # Kumo has no episode catalog. Load only the bound database and only
    # when a multipart function could be a column method. With no metadata
    # a base table cannot establish the receiver, even for a familiar method.
    if (
        schema_catalog is None
        and getattr(connector, "database_name", None)
        and any(
            isinstance(dot.expression, exp.Func)
            and _is_sql_server_column_method(_function_name(dot.expression))
            for dot in statement.find_all(exp.Dot)
        )
    ):
        schema_catalog = catalog_for(ToolContext(connectors=[connector]), connector)
    return catalog_scope_problems(
        statement,
        catalog,
        "tsql",
        schema_catalog=schema_catalog,
        case_sensitive=getattr(connector, "catalog_case_sensitive", False) is True,
    )


def check_query(ctx: ToolContext, connector: SQLDatabase, sql: str) -> CheckResult:
    """:func:`check_sql` against *connector*'s catalog, then against what is in view."""
    catalog = catalog_for(ctx, connector)
    dialect = getattr(connector, "dialect", None)
    check = check_sql(sql, dialect, catalog)
    if check.problems or check.statement is None:
        return check
    if dialect == "tsql":
        if problems := sql_server_catalog_scope_problems(
            check.statement, connector, schema_catalog=catalog
        ):
            return CheckResult(problems, check.statement)
    elif bound := bound_catalog(connector):
        if problems := catalog_scope_problems(
            check.statement, bound, dialect, schema_catalog=catalog
        ):
            return CheckResult(problems, check.statement)
    if problems := _stale_reviewed_sql(ctx, connector, sql):
        return CheckResult(problems, check.statement)
    return CheckResult(tables_not_shown(check.statement, ctx, catalog), check.statement)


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
