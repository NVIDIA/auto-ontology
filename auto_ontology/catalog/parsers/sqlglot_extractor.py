# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Extract tables, columns and joins from SQL via sqlglot.

Extract tables and columns referenced in a SQL query.

Strategy
--------
sqlglot parses the full query into an AST, then the ``qualify`` optimizer
pass annotates every ``Column`` node with its resolved source table by
propagating schema information through CTEs and subquery scopes.

A pre-pass builds an alias→table map so that table aliases
(``SELECT o.id FROM orders AS o``) are transparently resolved when reading
``col.table`` from the qualified AST.

Columns that remain unresolved after qualification are looked up in
``all_schemas`` (catalog metadata) and attributed when the match is
unambiguous within the query's source tables.

Pass ``all_schemas={}`` (the default) to skip schema-assisted resolution
and rely solely on ``qualify()``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import logging

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, ParseError, TokenError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope, walk_in_scope

from auto_ontology.catalog.model import Schema

logger = logging.getLogger(__name__)


# The caller owns the source snapshot and its connector's naming rules.
CatalogCheck = Callable[[exp.Table, Schema | None, list[str]], None]


class SQLSyntaxError(ValueError):
    """Raised when ``sqlglot`` cannot parse the SQL with any of the given dialects.

    Distinguishes pure syntax/tokenization failures from later resolution
    issues (e.g. unknown tables, schema mismatches), so callers can classify
    validation outcomes precisely instead of treating an unparseable query
    the same as a parseable query that references no known tables.
    """


@dataclass
class TableMatch:
    """Extraction result for a single source table.

    Attributes
    ----------
    columns:
        Set of column names referenced in the SQL for this table.
    schema_name:
        The ``all_schemas`` key (schema name) that owns this table,
        or ``None`` when the owning schema could not be determined.
    """

    columns: set[str] = field(default_factory=set)
    schema_name: str | None = None


@dataclass
class JoinPair:
    """A single join condition between two resolved columns.

    Both table references are resolved through the alias map to their
    real (non-CTE, non-alias) qualified table names.
    """

    left_table: str
    left_column: str
    right_table: str
    right_column: str
    operator: str = "="


@dataclass
class UnionPair:
    """Two columns aligned at the same position in a UNION/UNION ALL.

    Represents the semantic equivalence implied by positional alignment
    in set operations (UNION, UNION ALL, INTERSECT, EXCEPT).
    """

    left_table: str
    left_column: str
    right_table: str
    right_column: str


@dataclass
class ExtractionResult:
    """Container for the full output of :func:`extract_tables_and_columns`.

    Attributes
    ----------
    tables:
        ``{table_key: TableMatch}`` mapping.
    ast_node_count:
        Total number of nodes in the sqlglot AST.  Cheap structural
        fingerprint used to pre-filter duplicate candidates.
    joins:
        Equi-join column pairs extracted from explicit ``JOIN … ON``
        and ``JOIN … USING`` clauses, with aliases fully resolved.
    unions:
        Column pairs aligned at the same position in UNION/UNION ALL
        set operations, with aliases fully resolved.
    """

    tables: dict[str, TableMatch] = field(default_factory=dict)
    ast_node_count: int = 0
    joins: list[JoinPair] = field(default_factory=list)
    unions: list[UnionPair] = field(default_factory=list)
    dialect_used: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _qualified_table_name(table: exp.Table) -> str:
    """Return the fully-qualified table name as ``schema.table`` when a schema is
    present in the AST, or just ``table`` otherwise."""
    schema = table.meta.get("catalog_schema", table.db.lower())
    return ".".join(part for part in (schema, table.name.lower()) if part)


def _is_cte_reference(table: exp.Table, cte_names: set[str]) -> bool:
    """Only an unqualified table name can refer to a CTE."""
    return not table.catalog and not table.db and table.name.lower() in cte_names


# Marker used in the per-scope alias maps for sources that are not real
# tables (derived tables, CTE references).  The alias still owns its scope
# and shadows any same-named alias in enclosing scopes, so the
# enclosing-scope walk stops at the marker instead of resolving through an
# outer alias; resolution of the reference continues via derived_map.
_DERIVED_SHADOW = "<derived>"


_OUTPUT_CLAUSES = (exp.Group, exp.Having, exp.Order, exp.Qualify)


def _is_output_reference(col: exp.Column, outputs: set[str] | None = None) -> bool:
    """Whether a bare name refers to an output of its own SELECT."""
    # Stop at a subquery or aggregate. ORDER BY inside a window or WITHIN
    # GROUP reads inputs, while ORDER BY ABS(total) can use an output alias.
    clause = col.find_ancestor(exp.AggFunc, exp.Select, *_OUTPUT_CLAUSES)
    if not isinstance(clause, _OUTPUT_CLAUSES) or not isinstance(
        clause.parent, exp.Select
    ):
        return False
    return col.name in (outputs if outputs is not None else clause.parent.named_selects)


def _infer_single_table_columns(expression: exp.Expression) -> None:
    """Point each bare column at its table when its SELECT reads exactly one table.

    ``qualify()`` did this itself when given no schema, until sqlglot 30.22.0
    removed its schema inference (tobymao/sqlglot#8552).  Without it, every bare
    column of a schema-less query was left unattributed and then dropped.  Done
    per scope, as ``qualify()`` did, so subqueries and CTE bodies are covered too.
    """
    for scope in traverse_scope(expression):
        # What its FROM and JOINs read, not every CTE it can see.
        selected = list(scope.selected_sources.values())
        if len(selected) != 1:
            continue
        _, source = selected[0]
        if not isinstance(source, exp.Table):
            continue
        query = scope.expression
        outputs = set(query.named_selects) if isinstance(query, exp.Query) else set()
        columns = [
            node for node in walk_in_scope(query) if isinstance(node, exp.Column)
        ]
        for column in columns:
            if column.table or _is_output_reference(column, outputs):
                continue
            column.set("table", exp.to_identifier(source.alias_or_name))


def _alias_to_table_map(
    statement: exp.Expression, cte_names: set[str]
) -> dict[str, str]:
    """Return ``{alias_or_bare_name: qualified_table_name}`` for every real table.

    Qualified names are ``schema.table`` when the SQL references a schema prefix,
    or plain ``table`` otherwise.  Both the alias *and* the bare table name are
    registered so that ``col.table`` from the qualified AST always resolves,
    regardless of whether an alias was used.
    """
    mapping: dict[str, str] = {}
    for table in statement.find_all(exp.Table):
        if _is_cte_reference(table, cte_names):
            continue
        qualified = _qualified_table_name(table)
        alias = table.alias.lower() if table.alias else table.name.lower()
        mapping[alias] = qualified
        mapping[table.name.lower()] = (
            qualified  # fallback for unaliased bare references
        )
    return mapping


def _build_scoped_alias_maps(
    expression: exp.Expression, cte_names: set[str]
) -> tuple[dict[int, str], dict[int, dict[str, str]], set[str]]:
    """Resolve table aliases per scope instead of per statement.

    The statement-wide ``_alias_to_table_map`` lets the last table win when
    two scopes reuse one alias (two CTEs, or an outer query and a correlated
    subquery), attributing every column and join on that alias to the wrong
    table.  Here each scope resolves aliases through its own
    ``selected_sources``, the same per-scope model
    ``unresolved_columns`` uses, and a column whose alias is not in its own
    scope walks up through enclosing scopes, so correlated references still
    reach an outer alias.

    Returns ``(column_tables, select_sources, unresolved)``:

    * ``column_tables`` — ``id(Column) -> real table name`` for every
      qualified column reference that resolved.
    * ``select_sources`` — ``id(Select) -> {alias_or_name: real table}`` for
      the sources that SELECT's own FROM/JOINs read.
    * ``unresolved`` — CTE column names still needing a schema lookup.
    """
    scopes = list(traverse_scope(expression))
    local_maps: dict[int, dict[str, str]] = {}
    wildcard_cte_outputs: dict[tuple[int, str], set[str]] = {}
    for scope in scopes:
        local: dict[str, str] = {}
        for name, (_node, source) in scope.selected_sources.items():
            if not isinstance(source, exp.Table):
                # Derived table / CTE reference, not a real table.  It still
                # owns this alias in its scope and shadows a same-named alias
                # in enclosing scopes: skipping it let the walk below climb
                # out and attribute the reference to the outer table.
                local[name.lower()] = _DERIVED_SHADOW
                if (
                    source.is_cte
                    and isinstance(source.expression, exp.Query)
                    and any(item.is_star for item in source.expression.selects)
                ):
                    wildcard_cte_outputs[id(scope), name.lower()] = {
                        output.lower() for output in source.expression.named_selects
                    }
                continue
            if _is_cte_reference(source, cte_names):
                local[name.lower()] = _DERIVED_SHADOW
                continue
            local[name.lower()] = _qualified_table_name(source)
        local_maps[id(scope)] = local

    select_sources: dict[int, dict[str, str]] = {}
    for scope in scopes:
        if isinstance(scope.expression, exp.Select):
            select_sources[id(scope.expression)] = local_maps[id(scope)]

    column_tables: dict[int, str] = {}
    unresolved: set[str] = set()
    for scope in scopes:
        query = scope.expression
        if not isinstance(query, exp.Select):
            continue
        for col in query.find_all(exp.Column):
            # Nested subquery columns resolve in their own scope.
            if col.find_ancestor(exp.Select) is not query:
                continue
            ref = col.table.lower() if col.table else None
            if not ref:
                continue
            current = scope
            real = None
            while current is not None:
                if ref in local_maps[id(current)]:
                    real = local_maps[id(current)][ref]
                    break
                if not current.can_be_correlated:
                    break
                current = current.parent
            if real is not None:
                column_tables[id(col)] = real
            if real == _DERIVED_SHADOW and ref in cte_names:
                # The CTE body already accounts for explicit outputs' inputs.
                # Only an unexpanded star can supply another column.
                outputs = wildcard_cte_outputs.get((id(current), ref))
                if outputs is not None and col.name.lower() not in outputs:
                    unresolved.add(col.name.lower())
    return column_tables, select_sources, unresolved


def _build_schema_dict(all_schemas: dict) -> dict[str, dict[str, str]]:
    """Build a flat ``{table: {col: "TEXT"}}`` dict for sqlglot's qualify pass.

    qualify() resolves bare column references using this flat mapping.  A flat
    dict works for both unqualified SQL (``FROM orders``) and schema-qualified
    SQL (``FROM schema_a.orders AS a``): in the latter case qualify() resolves
    columns through the alias, so the schema prefix is not needed here.
    Multi-schema disambiguation is handled separately via ``alias_map`` and
    ``source_table_names`` (which use fully-qualified keys).
    """
    schema: dict[str, dict[str, str]] = {}
    for s in all_schemas.values():
        df = s.columns_df
        if df is None or df.empty:
            continue
        for _, row in df.iterrows():
            tbl = str(row["table_name"]).lower()
            col = str(row["column_name"]).lower()
            schema.setdefault(tbl, {})[col] = "TEXT"
    return schema


_BINARY_CMP = (exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.NEQ)

_OP_SYMBOL: dict[type, str] = {
    exp.EQ: "=",
    exp.GT: ">",
    exp.GTE: ">=",
    exp.LT: "<",
    exp.LTE: "<=",
    exp.NEQ: "!=",
}


def _unwrap_column(node: exp.Expression) -> exp.Column | None:
    """Return the single ``Column`` inside *node*, unwrapping functions/casts.

    When *node* contains zero or more than one ``Column`` the reference is
    ambiguous (e.g. ``col_a + col_b``), so ``None`` is returned.
    """
    if isinstance(node, exp.Column):
        return node
    cols = list(node.find_all(exp.Column))
    return cols[0] if len(cols) == 1 else None


def _build_derived_col_map(
    qualified: exp.Expression,
    alias_map: dict[str, str],
    source_table_names: set[str],
    cte_names: set[str],
    column_tables: dict[int, str] | None = None,
) -> dict[str, dict[str, tuple[str, str]]]:
    """Map derived-table/CTE aliases to their output columns' real source.

    For ``(SELECT order_items.order_id, ... FROM order_items) AS d``, produces:
    ``{"d": {"order_id": ("order_items", "order_id"), ...}}``

    Also handles CTEs:
    ``WITH stats AS (SELECT customer_id FROM orders) ... JOIN stats s``
    produces ``{"stats": {"customer_id": ("orders", "customer_id")}}``
    and registers any outer-query aliases (``"s"``) pointing to the same map.

    Only maps columns that are direct references (not wrapped in functions
    or aggregations).  Computed columns like ``SUM(price) AS total`` are
    excluded — they don't represent real table columns.
    """
    derived: dict[str, dict[str, tuple[str, str]]] = {}

    def _map_select(inner_select: exp.Select) -> dict[str, tuple[str, str]]:
        """Extract pass-through column mappings from a SELECT list."""
        col_map: dict[str, tuple[str, str]] = {}
        for expr in inner_select.expressions:
            if isinstance(expr, exp.Alias):
                output_name = expr.alias.lower()
                source_expr = expr.this
            else:
                source_expr = expr
                output_name = None
            # Only bare column references pass; functions/aggregations
            # (SUM, COUNT, CONCAT, etc.) are excluded — they don't
            # represent real table columns.
            if not isinstance(source_expr, exp.Column):
                continue
            if output_name is None:
                output_name = source_expr.name.lower() if source_expr.name else None
            if not output_name:
                continue
            # Resolve through the column's own scope first (an alias reused
            # across scopes points at different tables), then the alias map.
            tbl_ref = source_expr.table.lower() if source_expr.table else None
            real_table = (column_tables or {}).get(id(source_expr))
            if real_table == _DERIVED_SHADOW:
                # A derived table or CTE owns this alias in the column's
                # scope; the flat alias map would point at the outer table
                # it shadows.
                real_table = None
            elif real_table is None:
                real_table = alias_map.get(tbl_ref) if tbl_ref else None
            if real_table and real_table in source_table_names:
                col_map[output_name] = (real_table, source_expr.name.lower())
        return col_map

    # Inline derived tables: (SELECT ...) AS d
    for subq in qualified.find_all(exp.Subquery):
        alias = subq.alias.lower() if subq.alias else None
        if not alias:
            continue
        inner_select = subq.find(exp.Select)
        if not inner_select:
            continue
        col_map = _map_select(inner_select)
        if col_map:
            derived[alias] = col_map

    # CTEs: WITH cte_name AS (SELECT ...)
    for cte in qualified.find_all(exp.CTE):
        cte_name = cte.alias.lower() if cte.alias else None
        if not cte_name:
            continue
        inner_select = (
            cte.this if isinstance(cte.this, exp.Select) else cte.this.find(exp.Select)
        )
        if not inner_select:
            continue
        col_map = _map_select(inner_select)
        if col_map:
            derived[cte_name] = col_map

    # Register outer-query aliases that reference CTEs (e.g. JOIN stats AS s → "s")
    for table in qualified.find_all(exp.Table):
        name = table.name.lower()
        if _is_cte_reference(table, cte_names) and table.alias:
            tbl_alias = table.alias.lower()
            if name in derived and tbl_alias != name:
                derived[tbl_alias] = derived[name]

    return derived


def _extract_join_pairs(
    qualified: exp.Expression,
    alias_map: dict[str, str],
    source_table_names: set[str],
    cte_names: set[str],
    column_tables: dict[int, str] | None = None,
    select_sources: dict[int, dict[str, str]] | None = None,
) -> list[JoinPair]:
    """Extract join column pairs from the (post-qualify) AST.

    After ``qualify()``, ``USING`` clauses are rewritten into ``ON``, so
    walking ``JOIN … ON`` covers both syntaxes.  Falls back to raw
    ``USING`` args when ``ON`` is absent (``qualify()`` failed or the
    dialect preserved ``USING``).

    Handled condition types:

    * Binary comparisons (``=``, ``>``, ``>=``, ``<``, ``<=``, ``!=``)
    * ``BETWEEN … AND …``
    * Function-wrapped / cast-wrapped columns (e.g. ``LOWER(t.col)``)
    * Columns referencing derived tables / CTEs (traced back to source real table)
    """
    derived_map = _build_derived_col_map(
        qualified, alias_map, source_table_names, cte_names, column_tables
    )
    pairs: list[JoinPair] = []
    seen: set[tuple[str, str, str, str]] = set()

    def _resolve_col(col: exp.Column) -> tuple[str | None, str]:
        """Resolve a column to (real_table, col_name), using derived_map as fallback."""
        col_name = col.name.lower()
        tbl_ref = col.table.lower() if col.table else None
        real_table = (column_tables or {}).get(id(col))
        if real_table == _DERIVED_SHADOW:
            # A derived table or CTE owns this alias in the column's scope;
            # the flat alias map would point at an outer table it shadows.
            real_table = None
        elif real_table is None:
            real_table = alias_map.get(tbl_ref) if tbl_ref else None
        if real_table and real_table in source_table_names:
            return real_table, col_name
        if tbl_ref and tbl_ref in derived_map:
            entry = derived_map[tbl_ref].get(col_name)
            if entry:
                return entry
        return None, col_name

    def _try_add(lc: exp.Column, rc: exp.Column, op: str = "=") -> None:
        """Resolve aliases and append a canonically-ordered, deduplicated ``JoinPair``."""
        lt, l_col = _resolve_col(lc)
        rt, r_col = _resolve_col(rc)
        if not lt or not rt:
            return
        if lt == rt and l_col == r_col:
            return
        if (lt, l_col) > (rt, r_col):
            lt, l_col, rt, r_col = rt, r_col, lt, l_col
        key = (lt, l_col, rt, r_col)
        if key not in seen:
            seen.add(key)
            pairs.append(
                JoinPair(
                    left_table=lt,
                    left_column=l_col,
                    right_table=rt,
                    right_column=r_col,
                    operator=op,
                )
            )

    for select_node in qualified.find_all(exp.Select):
        from_clause = select_node.args.get("from_")
        join_nodes = select_node.args.get("joins") or []
        if not join_nodes:
            continue

        # Sources this SELECT's own FROM/JOINs read; the statement-wide
        # alias map mis-resolves an alias another scope reuses.
        scope_map = (select_sources or {}).get(id(select_node), alias_map)

        chain: list[str] = []
        if from_clause:
            ft = from_clause.this
            if isinstance(ft, exp.Table):
                resolved = scope_map.get((ft.alias or ft.name).lower())
                if resolved and resolved != _DERIVED_SHADOW:
                    chain.append(resolved)

        for join_node in join_nodes:
            right_ast = join_node.this
            right_resolved = None
            if isinstance(right_ast, exp.Table):
                right_resolved = scope_map.get(
                    (right_ast.alias or right_ast.name).lower()
                )
                if right_resolved == _DERIVED_SHADOW:
                    right_resolved = None

            on_expr = join_node.args.get("on")
            if on_expr:
                for cmp in on_expr.find_all(*_BINARY_CMP):
                    lc = _unwrap_column(cmp.left)
                    rc = _unwrap_column(cmp.right)
                    if lc and rc:
                        _try_add(lc, rc, _OP_SYMBOL.get(type(cmp), "="))

                for between in on_expr.find_all(exp.Between):
                    main_c = _unwrap_column(between.this)
                    low_arg = between.args.get("low")
                    high_arg = between.args.get("high")
                    low_c = _unwrap_column(low_arg) if low_arg else None
                    high_c = _unwrap_column(high_arg) if high_arg else None
                    if main_c and low_c:
                        _try_add(main_c, low_c, "BETWEEN")
                    if main_c and high_c:
                        _try_add(main_c, high_c, "BETWEEN")
            else:
                using_cols = join_node.args.get("using") or []
                if using_cols and chain and right_resolved:
                    left_table = chain[-1]
                    for col_ident in using_cols:
                        col_name = col_ident.name.lower()
                        if (
                            left_table in source_table_names
                            and right_resolved in source_table_names
                        ):
                            lt, lc, rt, rc = (
                                left_table,
                                col_name,
                                right_resolved,
                                col_name,
                            )
                            if (lt, lc) > (rt, rc):
                                lt, lc, rt, rc = rt, rc, lt, lc
                            key = (lt, lc, rt, rc)
                            if key not in seen:
                                seen.add(key)
                                pairs.append(
                                    JoinPair(
                                        left_table=lt,
                                        left_column=lc,
                                        right_table=rt,
                                        right_column=rc,
                                    )
                                )

            if right_resolved:
                chain.append(right_resolved)

    return pairs


def _extract_union_pairs(
    qualified: exp.Expression,
    alias_map: dict[str, str],
    source_table_names: set[str],
    column_tables: dict[int, str] | None = None,
) -> list[UnionPair]:
    """Extract positionally-aligned column pairs from UNION/UNION ALL/INTERSECT/EXCEPT.

    For each set operation, columns at the same SELECT-list position across
    all branches are paired.  Only direct column references are included;
    computed expressions (functions, aggregations) are skipped.
    """

    def _flatten_union(node: exp.Expression) -> list[exp.Select]:
        """Recursively collect all SELECT branches from nested set operations."""
        if isinstance(node, exp.Select):
            return [node]
        if isinstance(node, (exp.Union, exp.Intersect, exp.Except)):
            return _flatten_union(node.left) + _flatten_union(node.right)
        return []

    def _resolve_select_col(
        expr: exp.Expression,
    ) -> tuple[str | None, str | None]:
        """Resolve a SELECT-list expression to (real_table, col_name) or (None, None)."""
        if isinstance(expr, exp.Alias):
            source_expr = expr.this
        else:
            source_expr = expr
        if not isinstance(source_expr, exp.Column):
            return None, None
        col_name = source_expr.name.lower()
        tbl_ref = source_expr.table.lower() if source_expr.table else None
        real_table = (column_tables or {}).get(id(source_expr))
        if real_table == _DERIVED_SHADOW:
            real_table = None
        elif real_table is None:
            real_table = alias_map.get(tbl_ref) if tbl_ref else None
        if real_table and real_table in source_table_names:
            return real_table, col_name
        return None, None

    pairs: list[UnionPair] = []
    seen: set[tuple[str, str, str, str]] = set()

    for union_node in qualified.find_all(exp.Union, exp.Intersect, exp.Except):
        # Only process from the top-level set-op to avoid double-counting
        # nested unions (the flatten call handles recursion).
        if isinstance(union_node.parent, (exp.Union, exp.Intersect, exp.Except)):
            continue

        branches = _flatten_union(union_node)
        if len(branches) < 2:
            continue

        # Resolve each branch's SELECT list to (table, col) tuples
        resolved_branches: list[list[tuple[str | None, str | None]]] = []
        for branch in branches:
            resolved_branches.append(
                [_resolve_select_col(expr) for expr in branch.expressions]
            )

        # Pair columns across branches at each position
        n_cols = min(len(b) for b in resolved_branches)
        for pos in range(n_cols):
            resolved_at_pos = [
                (tbl, col)
                for b in resolved_branches
                if (tbl := b[pos][0]) is not None and (col := b[pos][1]) is not None
            ]
            # Create pairs between all distinct resolved columns at this position
            for i in range(len(resolved_at_pos)):
                for j in range(i + 1, len(resolved_at_pos)):
                    lt, lc = resolved_at_pos[i]
                    rt, rc = resolved_at_pos[j]
                    if lt == rt and lc == rc:
                        continue
                    # Canonical order
                    if (lt, lc) > (rt, rc):
                        lt, lc, rt, rc = rt, rc, lt, lc
                    key = (lt, lc, rt, rc)
                    if key not in seen:
                        seen.add(key)
                        pairs.append(
                            UnionPair(
                                left_table=lt,
                                left_column=lc,
                                right_table=rt,
                                right_column=rc,
                            )
                        )

    return pairs


# ---------------------------------------------------------------------------
# Main extraction function
# ---------------------------------------------------------------------------


def extract_tables_and_columns(
    sql: str,
    dialects: list[str],
    all_schemas: dict,
    *,
    check_catalog: CatalogCheck | None = None,
) -> ExtractionResult:
    """Return an :class:`ExtractionResult` for all real source tables in *sql*.

    Parameters
    ----------
    sql:
        Raw SQL string.
    dialects:
        sqlglot dialects to try in order (e.g. ``["postgres", "duckdb"]``).
        At least one dialect must be supplied; an empty list raises
        :class:`SQLSyntaxError` for any input.
    all_schemas:
        ``{schema_name: Schema}`` dict from the catalog.  Pass ``{}`` (default) to
        skip schema-assisted resolution and rely solely on ``qualify()``.
    check_catalog:
        Check each physical reference against its resolved schema before
        qualification rewrites names or binding uses a shared table key.

    Returns
    -------
    ExtractionResult
        ``.tables`` — ``{table_key: TableMatch}`` where *table_key* is
        ``"schema.table"`` when the SQL uses a schema prefix, or bare
        ``"table"`` otherwise.  Each ``TableMatch.schema_name`` carries
        the *all_schemas* key that owns the table (``None`` when
        undetermined).

        ``.ast_node_count`` — total number of sqlglot AST nodes; used as
        a cheap structural fingerprint to pre-filter duplicate candidates.

    Raises
    ------
    SQLSyntaxError
        When *sql* cannot be parsed with any dialect in *dialects* (including
        empty/whitespace-only input).
    """
    statement = None
    dialect_used: str = ""
    last_err: Exception | None = None
    for i, dialect in enumerate(dialects):
        try:
            statement = sqlglot.parse_one(sql, dialect=dialect)
            dialect_used = dialect
            break
        except (ParseError, TokenError) as err:
            last_err = err
            is_last_dialect = i == len(dialects) - 1
            if is_last_dialect:
                raise SQLSyntaxError(
                    f"Invalid query syntax or unsupported dialect. Supported dialects: {','.join(dialects)}. "
                    f"Last parser error: {err}"
                ) from err

    if statement is None:
        raise SQLSyntaxError(
            f"Invalid query syntax or unsupported dialect. Supported dialects: {','.join(dialects)}."
            + (f" Last parser error: {last_err}" if last_err else "")
        )

    dialect = dialect_used

    # CTE names are virtual — not real source tables.
    cte_names: set[str] = {cte.alias.lower() for cte in statement.find_all(exp.CTE)}

    # Real (non-CTE) table names referenced anywhere in the query.
    # Uses qualified names (``schema.table``) when the SQL includes a schema prefix,
    # so that same-named tables from different schemas are kept distinct.
    sources = [
        t for t in statement.find_all(exp.Table) if not _is_cte_reference(t, cte_names)
    ]
    for table in sources:
        if not table.db and not table.catalog:
            continue
        candidates = (
            [table.db]
            if table.db in all_schemas
            else [key for key in all_schemas if key.casefold() == table.db.casefold()]
        )
        schema_name = candidates[0] if len(candidates) == 1 else table.db
        if all_schemas:
            table.meta["catalog_schema"] = schema_name

    ast_node_count = sum(1 for _ in statement.walk())

    source_table_names = {_qualified_table_name(t) for t in sources}

    if not source_table_names:
        return ExtractionResult(
            ast_node_count=ast_node_count, dialect_used=dialect_used
        )

    # alias → real table name (e.g. "o" → "orders")
    alias_map = _alias_to_table_map(statement, cte_names)

    # Pre-build table_key → schema_key so every TableMatch knows its owner.
    #
    # Two-pass strategy to avoid scanning every table in every schema:
    #   1. Schema-qualified keys ("schema_a.orders") — the schema name is
    #      already embedded; resolve directly against all_schemas keys.
    #   2. Bare keys ("orders") — only look up the tables we actually need,
    #      stopping as soon as all are resolved.
    table_to_schema: dict[str, str] = {}
    bare_tables: set[str] = set()
    for tbl_key in source_table_names:
        if "." in tbl_key:
            schema_part, _ = tbl_key.split(".", 1)
            if schema_part in all_schemas:
                table_to_schema[tbl_key] = schema_part
        else:
            bare_tables.add(tbl_key)

    for schema_key, s in all_schemas.items():
        if not bare_tables:
            break
        for tbl in list(bare_tables):
            if s.table_exists(tbl):
                table_to_schema[tbl] = schema_key
                bare_tables.discard(tbl)

    if check_catalog is not None:
        # Different catalogs can collapse to the same schema.table key.
        # Check every occurrence, including both sides of a self-join.
        for table in sources:
            key = _qualified_table_name(table)
            check_catalog(table, all_schemas.get(table_to_schema.get(key)), dialects)

    result: dict[str, TableMatch] = {
        t: TableMatch(schema_name=table_to_schema.get(t)) for t in source_table_names
    }

    # qualify() mutates the AST in-place, rewriting USING into ON — extract
    # join keys now, before qualify destroys them.
    # Maps each USING column to the set of real tables joined on that column,
    # derived from the ordered FROM + JOIN chain of each SELECT scope.
    join_keys: dict[str, set[str]] = {}
    for select in statement.find_all(exp.Select):
        from_clause = select.args.get(
            "from_"
        )  # sqlglot uses "from_" — "from" is a Python keyword
        joins = select.args.get("joins") or []
        if not from_clause or not joins:
            continue
        # Build the ordered list of real tables for this SELECT's join chain.
        chain: list[str] = []
        ft = from_clause.this
        if isinstance(ft, exp.Table):
            n = alias_map.get((ft.alias or ft.name).lower())
            if n:
                chain.append(n)
        for join in joins:
            right = join.this
            right_name = None
            if isinstance(right, exp.Table):
                right_name = alias_map.get((right.alias or right.name).lower())

            # Collect join-key column names from USING or equivalent ON conditions.
            # Some dialects (or sqlglot itself) convert USING to ON during parsing,
            # so we check both: USING args first, then ON equalities where both sides
            # share the same column name (t1.col = t2.col ≡ USING (col)).
            key_cols: list[str] = [
                c.name.lower() for c in (join.args.get("using") or [])
            ]
            if not key_cols:
                on_expr = join.args.get("on")
                if on_expr:
                    for eq in on_expr.find_all(exp.EQ):
                        lc, rc = eq.left, eq.right
                        if (
                            isinstance(lc, exp.Column)
                            and isinstance(rc, exp.Column)
                            and lc.name.lower() == rc.name.lower()
                        ):
                            key_cols.append(lc.name.lower())

            for col_name in key_cols:
                participants = {t for t in chain if t in source_table_names}
                if right_name and right_name in source_table_names:
                    participants.add(right_name)
                if participants:
                    join_keys.setdefault(col_name, set()).update(participants)

            if right_name:
                chain.append(right_name)

    # qualify() annotates every Column node with its resolved source table.
    schema_dict = _build_schema_dict(all_schemas) if all_schemas else {}
    try:
        qualified = qualify(
            statement,
            dialect=dialect,
            schema=schema_dict,
            qualify_columns=True,
            validate_qualify_columns=False,
            expand_stars=bool(schema_dict),
        )
    except Exception:
        qualified = statement  # fall back to unqualified AST if optimizer fails
    if not schema_dict:
        try:
            _infer_single_table_columns(qualified)
        except OptimizeError:
            pass  # e.g. a duplicate alias: keep the tables found, as qualify() did

    # Per-scope alias resolution: an alias reused by another scope (two
    # CTEs, or an outer query and a correlated subquery) points each column
    # at the table its own scope reads, not the last one parsed.  Falls back
    # to the statement-wide map for references scopes don't cover.
    try:
        column_tables, select_sources, unresolved = _build_scoped_alias_maps(
            qualified, cte_names
        )
    except Exception:
        # e.g. OptimizeError on a duplicate alias in one scope: keep the
        # tables found, resolved through the statement-wide map as before.
        logger.debug(
            "per-scope alias resolution failed; using the statement-wide map",
            exc_info=True,
        )
        column_tables, select_sources, unresolved = {}, {}, set()

    # Walk every Column node; after qualify, col.table names the resolved table/alias.
    for col in qualified.find_all(exp.Column):
        col_name = col.name.lower() if col.name else None
        if not col_name:
            continue
        table_ref = col.table.lower() if col.table else None
        real_table = column_tables.get(id(col))
        if real_table == _DERIVED_SHADOW:
            # Column of a derived table / CTE; join extraction traces it to a
            # real table through derived_map.  It is not a real table's own.
            continue
        if real_table is None:
            real_table = alias_map.get(table_ref) if table_ref else None
        if real_table and real_table in source_table_names:
            result[real_table].columns.add(col_name)
        elif not table_ref or table_ref in cte_names:
            # qualify() may leave a projected CTE column bare in ORDER BY.
            if not table_ref and _is_output_reference(col):
                continue
            unresolved.add(col_name)
        # else: alias or subquery reference that doesn't map to a real table — skip.

    # Schema-assisted resolution for columns not attributed by qualify.
    if unresolved and all_schemas:
        col_to_tables: dict[str, list[str]] = {}
        for schema_name, s in all_schemas.items():
            df = s.columns_df
            if df is None or df.empty:
                continue
            skey = schema_name
            for _, row in df.iterrows():
                col_n = str(row["column_name"]).lower()
                tbl_n = str(row["table_name"]).lower()
                # Try the qualified name first (schema.table); fall back to bare
                # table name for SQL that doesn't prefix tables with a schema.
                qualified_name = f"{skey}.{tbl_n}"
                matched = (
                    qualified_name
                    if qualified_name in source_table_names
                    else (tbl_n if tbl_n in source_table_names else None)
                )
                if matched and matched not in col_to_tables.get(col_n, []):
                    col_to_tables.setdefault(col_n, []).append(matched)

        for col_name in unresolved:
            candidates = col_to_tables.get(col_name, [])
            if len(candidates) == 1:
                result[candidates[0]].columns.add(col_name)
            elif len(candidates) > 1 and col_name in join_keys:
                matched = [t for t in candidates if t in join_keys[col_name]]
                for tbl in matched or candidates:
                    result[tbl].columns.add(col_name)
            # else: ambiguous — omit rather than guess.

    join_pairs = _extract_join_pairs(
        qualified,
        alias_map,
        source_table_names,
        cte_names,
        column_tables,
        select_sources,
    )
    union_pairs = _extract_union_pairs(
        qualified, alias_map, source_table_names, column_tables
    )

    return ExtractionResult(
        tables=result,
        ast_node_count=ast_node_count,
        joins=join_pairs,
        unions=union_pairs,
        dialect_used=dialect_used,
    )
