# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that literals a description presents as source values occur there.

Compilation writes descriptions from source samples, and a description that
quotes a value — ``'County Office of Education'`` — presents it as usable in
SQL. Nothing checked that the named column actually stores it: the column
stored ``County Office of Education (COE)``, and a filter on the quoted prose
label silently omitted rows (a replayed gold query returned 46 rows instead
of 50, and the nonempty result tripped no guard). This check runs at publish
time and reports each explicit literal as ``observed``, ``not observed in
source`` or ``unchecked``. It only ever warns: a missing value can still be
an allowed but unused code, so publishing proceeds either way.

The descriptions checked are the ones a compilation publishes: catalog
column descriptions and ColumnAttribute descriptions — the attribute stage
is the last one that writes descriptions — each attribute mapped through
``column__has_attribute`` to the physical column that owns it, whose stored
evidence and live values settle its literals. (The schema would allow an
attribute on more than one column; owners are single today, and a literal
on a shared attribute would be checked against each column.) Term descriptions are out of
scope: a Term spans many attributes and columns, so a literal it quotes
names no single column to probe. Display labels — attribute and Term
names — are not descriptions and are never checked.

A literal is explicit when a description single-quotes it. The extraction
is a heuristic with known limits: a SQL-escaped quote (``'O''Brien'``)
yields a false span (``O``), a non-ASCII letter before an apostrophe can
open a span the ASCII guard would have kept closed, double-quoted values
are missed, and a literal that names another column's value ("when DOCType
is 'COE', …") is probed against the column the description belongs to. A
false span costs a warning, never a failure.

Every literal is probed live where probing is possible, batched into one
parameterized membership query per physical column, so a value that occurs
only past the profiled row prefix is still found and a value only the
stored profile holds — stale, or written by a model import — reports not
observed. Stored profile evidence (``sample_values`` / ``distinct_values``)
settles a literal only where probing is impossible by a fixed limit: no
connector, a non-text column, a connector with no known parameter
placeholder, or a BigQuery wildcard table, whose probe would read only
its schema shard and could miss a literal another shard holds. Stored
values are compared exactly — a stored ``'COE  '`` does not settle the literal
``'COE'``, because on most warehouses the filter would not match it
either (on a variable-width column under a PAD SPACE collation, e.g.
MySQL's pre-8.0 defaults, a filter would match the padded value, so the
exact comparison can cost a spurious warning there) — except on dialects
whose fixed-width ``CHAR`` comparisons ignore trailing-space padding
(Postgres, and MySQL, which trims ``CHAR`` padding on retrieval), where a
stored ``'COE  '`` settles ``'COE'``. SQLite keeps its declared ``CHAR``
types yet compares them exactly, so there the padded value stays distinct.
Only text-typed columns are probed: on a timestamp, numeric or boolean
column the value a driver returns does not render the way the literal
reads (a timestamp gains a time part, a double reads ``1.0``, a boolean
reads ``True``), and a warehouse collation can match a case the returned
value then fails — so those literals are ``unchecked``, never falsely
``not observed``.

The probe is subject to the sampling circuit breaker, a per-run query
budget and a total time budget, and the pass stops probing when the
compilation is cancelled; anything it cannot run — no connector, an open
breaker, a connector whose parameter placeholder is not known, a failed or skipped
query, an exhausted budget, a stopped pass — is ``unchecked``, never
silently treated as absent.

The profile fields carry no provenance or age, which is why stored
evidence is the fallback rather than the settler: where a live probe can
run, it decides.
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from auto_ontology.connectors import get_connectors
from auto_ontology.connectors.base import (
    StatementCancelled,
    StatementTimeoutUnavailable,
)
from auto_ontology.dal.attributes import (
    fetch_column_identities,
    fetch_columns_for_literal_validation,
)
from auto_ontology.dal.rules import list_rules
from auto_ontology.dal.session import IN_QUERY_BATCH, store
from auto_ontology.dal.tags import TARGET_COLUMN, is_protected_tag
from auto_ontology.server.rules.service import replay_search
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.visit_enter import (
    _PROFILING_QUERY_TIMEOUT_SECONDS,
    _sampling_breaker,
    pii_column_names,
)
from auto_ontology.utils.column_types import is_string_type
from auto_ontology.utils.sample_values import parse_sample_values, render_sample_value
from auto_ontology.utils.sql_identifiers import quoted_identifier

if TYPE_CHECKING:  # pragma: no cover - typing only
    from auto_ontology.connectors.base import SQLDatabase

logger = logging.getLogger(__name__)

OBSERVED = "observed"
NOT_OBSERVED = "not observed in source"
UNCHECKED = "unchecked"

#: Membership probes per validation run. A probe is one batched query
#: against the warehouse, and a compilation can carry hundreds of described
#: columns; every probed column costs at least one probe, so the budget
#: bounds coverage as well as cost — past it the remaining literals are
#: reported unchecked rather than left unreported.
MAX_PROBE_QUERIES = 50
#: Literals per membership query; a column claiming more is probed in
#: chunks of this size, each chunk counting against the budget.
MAX_LITERALS_PER_PROBE = 100
#: Total wall-clock seconds for one validation pass. A single probe is
#: capped at the profiling timeout only on connectors that advertise a
#: statement timeout, so without a total cap an unresponsive warehouse
#: could stretch a pass to the query budget times that timeout. Past the
#: total budget the remaining literals are reported unchecked.
MAX_VALIDATION_SECONDS = 600.0
#: Columns named in a findings log line; the rest are counted.
_FINDINGS_LOG_LIMIT = 20

# Fallback placeholders for injected test doubles that predate the connector
# capability. Real connectors declare ``parameter_placeholder`` themselves:
# dialect alone does not prove bind style (ODBC reports the DBMS dialect,
# but pyodbc binds only ``?``), and an explicit ``None`` is never guessed.
_FALLBACK_PLACEHOLDERS = {
    "postgres": "%s",
    "mysql": "%s",
    "snowflake": "%s",
    "sqlite": "?",
    "duckdb": "?",
    "bigquery": "?",
}


def _parameter_placeholder(connector: "SQLDatabase | None") -> str | None:
    """The placeholder *connector* binds, or ``None`` when unknown."""
    if connector is None:
        return None
    if hasattr(connector, "parameter_placeholder"):
        placeholder = getattr(connector, "parameter_placeholder")
        return placeholder if isinstance(placeholder, str) and placeholder else None
    return _FALLBACK_PLACEHOLDERS.get(str(getattr(connector, "dialect", "") or ""))


# A single-quoted span is an explicit literal when the quotes do not hug a
# word character on the outside — that keeps a prose apostrophe ("the
# district's own") from opening or closing one.
_QUOTED_LITERAL = re.compile(r"(?<![A-Za-z0-9])'([^'\n]{1,200})'(?![A-Za-z0-9])")
# What one-argument SQL ``TRIM`` removes; a fixed-width CHAR column pads its
# values with it, and comparisons on such a column ignore the padding.
_PADDING = " "
_TYPE_TOKEN = re.compile(r"[a-z][a-z0-9_]*")


def _is_fixed_width_char(data_type: Any) -> bool:
    """Whether *data_type* is a fixed-width character type (``CHAR(n)``).

    Tokenized the way ``utils.column_types`` tokenizes, so ``CHARACTER
    VARYING`` and ``VARCHAR`` — variable-width, compared exactly — do not
    read as fixed.
    """
    if not data_type:
        return False
    base = str(data_type).strip().lower().partition("(")[0]
    tokens = set(_TYPE_TOKEN.findall(base))
    if tokens & {"varying", "varchar", "nvarchar", "varchar2", "nvarchar2"}:
        return False
    return bool(tokens & {"char", "character", "nchar"})


#: Dialects whose fixed-width ``CHAR`` comparisons ignore trailing-space
#: padding, so a stored ``'COE  '`` is the literal ``'COE'`` there:
#: Postgres pads ``char(n)`` on storage and compares it pad-insensitively,
#: and MySQL pads ``CHAR`` on storage and trims the padding on retrieval
#: unless ``PAD_CHAR_TO_FULL_LENGTH`` is set, so a returned ``CHAR`` value
#: reads unpadded. Every other known dialect compares ``CHAR`` values
#: exactly — SQLite keeps its declared ``CHAR(10)`` type yet stores
#: ``'COE  '`` unpadded and ``'COE  ' = 'COE'`` is false there — so on
#: those dialects the stored value is kept verbatim. An unknown dialect is
#: exact too: that can only cost a spurious warning, never a false
#: "observed". The set is keyed by dialect name, not engine: HeavyDB
#: reports ``"postgres"`` yet treats ``CHAR`` as ``TEXT``, so it would
#: take the padding rule if its catalog ever called a column ``char(n)``.
_CHAR_PADDING_DIALECTS = frozenset({"postgres", "mysql"})


def _pad_insensitive_char(data_type: Any, dialect: str | None) -> bool:
    """Whether *data_type* is a fixed-width CHAR on a padding-insensitive dialect."""
    return str(dialect or "").lower() in _CHAR_PADDING_DIALECTS and (
        _is_fixed_width_char(data_type)
    )


@dataclass
class LiteralFinding:
    """One explicit literal of one description, and what the check found.

    ``table_name`` / ``column_name`` name the physical column the literal
    was checked against; ``attribute_name`` is set when the description is
    a ColumnAttribute's rather than the column's own.
    """

    table_name: str
    column_name: str
    literal: str
    status: str
    attribute_name: str | None = None


@dataclass
class LiteralValidationReport:
    """Every finding of one validation run, in catalog order."""

    findings: list[LiteralFinding] = field(default_factory=list)
    #: Columns the pass never looked at because they are PII-tagged, or
    #: their table's PII tags could not be read. Counted so the summary
    #: does not present a partial pass as a complete one.
    skipped_columns: int = 0

    def count(self, status: str) -> int:
        return sum(1 for finding in self.findings if finding.status == status)


def extract_explicit_literals(description: str | None) -> list[str]:
    """The single-quoted spans of *description*, in order, de-duplicated.

    A span is kept verbatim: the spaces inside it are part of the claim,
    so ``' Active '`` is not ``'Active'`` — stripping it would report a
    value observed that no filter on the quoted text would match. A span
    of only spaces is ignored.
    """
    if not description:
        return []
    literals: list[str] = []
    seen: set[str] = set()
    for match in _QUOTED_LITERAL.finditer(description):
        literal = match.group(1)
        if literal.strip() and literal not in seen:
            seen.add(literal)
            literals.append(literal)
    return literals


def _profile_evidence(row: dict[str, Any], dialect: str | None = None) -> set[str]:
    """The column's stored profile values, rendered the way a literal reads.

    Compared exactly: a stored value padded with spaces is not the literal
    without them, because a filter on the literal would not match it
    either. The one exception is a fixed-width CHAR column on a dialect
    whose CHAR comparisons ignore the padding — there the trailing spaces
    are stripped.
    """
    padded = _pad_insensitive_char(row.get("data_type"), dialect)
    evidence: set[str] = set()
    for key in ("sample_values", "distinct_values"):
        for value in parse_sample_values(row.get(key)) or []:
            rendered = render_sample_value(value)
            evidence.add(rendered.rstrip(_PADDING) if padded else rendered)
    return evidence


def _execute_probe(
    connector: "SQLDatabase",
    sql: str,
    parameters: list[str],
    remaining_s: float,
    deadline: float,
) -> Any:
    """Run a membership probe, capped the way the profiling queries are.

    The cap is also bounded by the validation budget left, so one slow
    probe cannot stretch the pass past MAX_VALIDATION_SECONDS on a
    connector that advertises a statement timeout.
    """
    kwargs: dict[str, Any] = {}
    if getattr(connector, "supports_read_only", False) is True:
        # A probe can evaluate a view; read-only mode keeps a function it
        # calls from writing, which no parse-level check can see.
        kwargs["read_only"] = True
    if getattr(connector, "supports_statement_timeout", False) is True or (
        getattr(connector, "supports_required_timeout", False) is True
    ):
        kwargs["timeout_s"] = min(_PROFILING_QUERY_TIMEOUT_SECONDS, remaining_s)
    if getattr(connector, "supports_required_timeout", False) is True:
        # This connector's cap can be refused (Trino access control, a
        # MySQL server with no timeout variable) and its fallback is to
        # run uncapped. A probe must never be that statement: require
        # the cap, and let the refusal leave the literals unchecked.
        # Only connectors advertising the argument ever receive it.
        kwargs["require_timeout"] = True
    if getattr(connector, "supports_cancel_check", False) is True:
        # Setup inside execute() can take round trips (connect, session
        # settings); a stop or the deadline arriving there must still
        # keep the literals unsent. Only advertisers receive the check.
        kwargs["cancel_check"] = lambda: is_cancelled() or time.monotonic() >= deadline
    return connector.execute(sql, parameters, **kwargs)


def _probe_column(
    connector: "SQLDatabase",
    row: dict[str, Any],
    literals: list[str],
    deadline: float,
) -> set[str] | None:
    """The subset of *literals* the live column holds, or ``None`` on failure.

    One parameterized membership query for the whole batch: the values are
    bound, never interpolated, so a literal cannot change the statement.
    """
    dialect = getattr(connector, "dialect", None)
    placeholder = _parameter_placeholder(connector)
    if placeholder is None or time.monotonic() >= deadline:
        return None
    try:
        quoted = quoted_identifier(row["column_name"], dialect)
        # Qualifying can itself run connector work — a BigQuery wildcard
        # family refresh — so it sits inside the failure guard: a raise
        # leaves this probe unchecked instead of losing the whole report.
        qualified = connector.qualify(row.get("schema_name"), row["table_name"])
        # Qualification can run connector work, so the budget is measured
        # again here: a deadline spent qualifying does not buy a query,
        # and the statement timeout is what remains after it.
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            return None
        # A stop can also arrive during qualification; dispatching after
        # it would send the description literals and start a warehouse
        # job the operator asked not to run.
        if is_cancelled():
            return None
        if placeholder == "%s" and str(dialect or "").lower() in (
            "postgres",
            "snowflake",
        ):
            # psycopg and the Snowflake client %-format a bound statement,
            # so a literal "%" in an identifier must be doubled. MySQL
            # also binds %s but its driver does not collapse %%, and a
            # "?" placeholder (ODBC reporting either dialect) is not
            # %-formatted at all, so both stay untouched.
            quoted = quoted.replace("%", "%%")
            qualified = qualified.replace("%", "%%")
        placeholders = ", ".join([placeholder] * len(literals))
        # DISTINCT bounds the result to the matched spellings. On SQLite a
        # NOCASE column would merge two spellings into one returned row,
        # so the selected value deduplicates under BINARY there; under
        # another case-insensitive collation (MySQL's default) the merge
        # can still happen, and a literal whose exact spelling loses it
        # reports not observed — a warning, never a failure, accepted
        # until a dialect-specific spelling exists for that engine.
        selected = f"{quoted} COLLATE BINARY" if dialect == "sqlite" else quoted
        sql = (
            f"SELECT DISTINCT {selected} FROM {qualified} "
            f"WHERE {quoted} IN ({placeholders})"
        )
        df = _execute_probe(connector, sql, list(literals), remaining_s, deadline)
    except StatementCancelled:
        # A stop arrived during connector setup, before dispatch: the
        # literals were never sent. Not a failure, and the breaker —
        # which also guards profiling — must not record it.
        return None
    except StatementTimeoutUnavailable:
        # Not a probe failure and not the warehouse's fault: the cap
        # cannot be enforced, so no probe ran. It must not trip the
        # sampling breaker, which would also block profiling queries
        # that can still use the uncapped fallback.
        raise
    except Exception as exc:
        _sampling_breaker.record_failure(connector, exc)
        logger.warning(
            "Description-literal probe on %s.%s.%s failed (%s) — its "
            "literals are unchecked",
            row.get("schema_name"),
            row["table_name"],
            row["column_name"],
            type(exc).__name__,
        )
        return None
    _sampling_breaker.record_success(connector)
    if df is None or df.empty:
        return set()
    # The database matched these values against the bound literals; the
    # comparison here only guards against a collation that matched more
    # loosely (MySQL's case-insensitive default) than the literal reads.
    # Exact, except on a fixed-width CHAR column on a dialect whose CHAR
    # comparisons ignore the padding, whose returned values carry the
    # type's own padding.
    padded = _pad_insensitive_char(row.get("data_type"), dialect)
    found: set[str] = set()
    for value in df.iloc[:, 0]:
        rendered = render_sample_value(value)
        found.add(rendered.rstrip(_PADDING) if padded else rendered)
    return found


def _pii_rule_column_ids(column_ids: set[str]) -> set[str]:
    """Which of *column_ids* a standing PII tagging rule matches.

    Rules replay after compilation, so during compilation a newly ingested
    column a PII rule matches carries no tag yet — checking only written
    tags would probe it and send its description literals to the
    datasource before the rule lands. Evaluating the PII rules' saved
    searches read-only, the same search replay runs, closes that window;
    the match is filtered to this pass's columns in SQL, so a broad rule
    moves no other ids into Python. Raises when a rule cannot be
    evaluated; the caller then skips the pass rather than probing on a
    guess.
    """
    matched: set[str] = set()
    if not column_ids:
        return matched
    # Batched like the other catalog id filters: one IN over a whole
    # catalogue can exceed the driver's bind-parameter cap, and the
    # failure would skip the pass rather than probe on a guess.
    ordered = sorted(column_ids)
    batches = [
        ordered[offset : offset + IN_QUERY_BATCH]
        for offset in range(0, len(ordered), IN_QUERY_BATCH)
    ]
    for rule in list_rules():
        if not any(
            tag.get("name") is not None and is_protected_tag(tag)
            for tag in rule.get("tags") or []
        ):
            continue
        statement = replay_search(rule).get(TARGET_COLUMN)
        if statement is None:
            continue
        subquery = statement.subquery()
        for batch in batches:
            matched.update(
                str(row["id"])
                for row in store().query_read(
                    select(subquery.c.id).where(subquery.c.id.in_(batch))
                )
            )
    return matched


def _identity_fold(name: Any) -> str:
    """*name* folded the loosest way an engine might resolve it.

    Case and accents are dropped for every engine alike: treating two
    names as one can only skip a probe, which is the safe direction,
    while a per-engine folding table is one more place to be looser
    than the engine that actually resolves the name. SQLite folds
    ASCII case, MySQL folds column case, and accent-insensitive
    collations fold accents, so all three fold here.
    """
    decomposed = unicodedata.normalize("NFKD", str(name or "").strip())
    unaccented = "".join(
        char for char in decomposed if unicodedata.category(char) != "Mn"
    )
    return unaccented.casefold()


def _ambiguous_column_ids(
    rows: list[dict[str, Any]], identities: list[dict[str, Any]]
) -> set[str]:
    """Candidate column ids whose SQL name another catalog column shares.

    The PII checks read a catalog column id, but the probe executes a
    SQL name. An imported case or accent variant of a column, table or
    schema receives its own catalog id — the uniqueness constraints
    match names exactly — while the engine resolves both spellings to
    the one physical column, so the variant's own untagged id would
    admit a probe of a tagged column. Rather than bind the tag checks
    to every spelling an engine might resolve, a candidate with any
    other catalog column under the same folded identity is skipped
    whole. A sibling naming no schema counts too: qualifying resolves
    it in the default schema, which the candidate's schema may name.
    """
    by_relation: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for identity in identities:
        column_id = identity.get("column_id")
        if not column_id:
            continue
        key = (
            _identity_fold(identity.get("table_name")),
            _identity_fold(identity.get("column_name")),
        )
        by_relation.setdefault(key, []).append(
            (_identity_fold(identity.get("schema_name")), str(column_id))
        )
    ambiguous: set[str] = set()
    for row in rows:
        column_id = row.get("column_id")
        if not column_id:
            continue
        schema = _identity_fold(row.get("schema_name"))
        key = (
            _identity_fold(row.get("table_name")),
            _identity_fold(row.get("column_name")),
        )
        if any(
            other_id != str(column_id)
            and (not schema or not other_schema or other_schema == schema)
            for other_schema, other_id in by_relation.get(key, [])
        ):
            ambiguous.add(str(column_id))
    return ambiguous


def _relation_in_scope(connector: Any, row: dict[str, Any]) -> bool:
    """Whether *connector* would ingest *row*'s relation.

    Stored rows select probe targets, and an imported model can name
    relations outside the operator's schema selection or table filter.
    The connector's own scope predicate decides, with no I/O; a
    connector that cannot answer — no predicate, or it raises — fails
    closed, because a false negative only leaves literals unchecked
    while a false positive sends description text outside the selection.
    """
    predicate = getattr(connector, "relation_in_ingest_scope", None)
    if not callable(predicate):
        return False
    try:
        return bool(predicate(row.get("schema_name"), row["table_name"]))
    except Exception:
        logger.warning(
            "Description-literal check could not settle ingest scope for "
            "%s.%s — not probing it",
            row.get("schema_name"),
            row.get("table_name"),
            exc_info=True,
        )
        return False


def validate_description_literals(
    database_name: str,
    *,
    connector: "SQLDatabase | None" = None,
    columns: list[dict[str, Any]] | None = None,
) -> LiteralValidationReport:
    """Validate the explicit literals of every published description.

    Covers catalog column descriptions and ColumnAttribute descriptions,
    each attribute checked against the physical column that owns it.
    ``columns`` and ``connector`` are injectable for tests; by default the
    rows come from the catalog and the connector is the loaded one for
    *database_name*. PII-tagged columns are skipped whole — their values
    are never sampled, so they are not probed either — as are columns a
    standing PII tagging rule matches but has not tagged yet, since rules
    replay after compilation, and columns whose SQL name another catalog
    column shares under case or accent folding, whose tag decision is
    not the one the probe would read. When the PII tags cannot be read a
    table's columns are skipped rather than guessed at, and when the PII
    rules or the column identities cannot be read the whole pass is
    skipped; skipped columns are counted on the report either way.
    """
    rows = (
        fetch_columns_for_literal_validation(database_name)
        if columns is None
        else columns
    )
    if connector is None:
        # The shared resolver matches database names case-folded, so two
        # connectors whose names differ only by case can hand this pass
        # the wrong datasource. Description text is only ever sent to a
        # connector whose name matches the catalog exactly, so resolve
        # by exact name here; no exact match means no probing, and
        # stored evidence settles what it can.
        connector = next(
            (
                candidate
                for candidate in get_connectors()
                if getattr(candidate, "database_name", None) == database_name
            ),
            None,
        )
    else:
        # An injected connector is held to the same exact-name rule. A
        # connector with no database_name at all (a test double) passes
        # unchanged.
        connector_name = getattr(connector, "database_name", None)
        if connector_name is not None and connector_name != database_name:
            logger.warning(
                "Description-literal check for database %r was handed a "
                "connector for %r — not probing through a case-folded match",
                database_name,
                connector_name,
            )
            connector = None

    report = LiteralValidationReport()
    probes_left = MAX_PROBE_QUERIES
    timeout_unavailable = False
    out_of_scope_columns = 0
    started = time.monotonic()
    skipped_keys: set[Any] = set()

    def mark_skipped(indexed_rows: Any) -> None:
        """Count each skipped physical column once, however many
        description rows it arrived as. Rows without a column id keep
        their own identity, so injected rows never merge."""
        for index, row in indexed_rows:
            column_id = row.get("column_id")
            skipped_keys.add(
                ("column", str(column_id)) if column_id else ("row", index)
            )
        report.skipped_columns = len(skipped_keys)

    def stopped() -> bool:
        """Whether the pass should stop probing: cancelled, or out of time."""
        return is_cancelled() or (time.monotonic() - started) >= MAX_VALIDATION_SECONDS

    try:
        pii_rule_ids = _pii_rule_column_ids(
            {str(row["column_id"]) for row in rows if row.get("column_id")}
        )
    except Exception:
        logger.warning(
            "Description-literal check skipped for database %r — could not "
            "evaluate PII tagging rules",
            database_name,
            exc_info=True,
        )
        mark_skipped(enumerate(rows))
        _log_report(database_name, report)
        return report

    try:
        ambiguous_ids = _ambiguous_column_ids(
            rows, fetch_column_identities(database_name)
        )
    except Exception:
        # Without every column identity, a candidate whose SQL name a
        # tagged sibling shares cannot be ruled out, so the pass is
        # skipped rather than probing on a guess, as with the rules.
        logger.warning(
            "Description-literal check skipped for database %r — could not "
            "read column identities",
            database_name,
            exc_info=True,
        )
        mark_skipped(enumerate(rows))
        _log_report(database_name, report)
        return report

    rows_by_table: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, row in enumerate(rows):
        rows_by_table.setdefault(str(row.get("table_id") or ""), []).append(
            (index, row)
        )

    # The connector's dialect decides CHAR padding handling; it is fixed
    # for the run, and an unknown one compares values exactly.
    dialect = getattr(connector, "dialect", None)

    for table_rows in rows_by_table.values():
        try:
            pii_names = pii_column_names(
                [
                    {"id": row.get("column_id"), "name": row.get("column_name")}
                    for _, row in table_rows
                ]
            )
        except Exception:
            logger.warning(
                "Description-literal check skipped for table %s — could not "
                "read PII tags",
                table_rows[0][1].get("table_name"),
                exc_info=True,
            )
            mark_skipped(table_rows)
            continue
        # The DAL returns one row per description, so a column and its
        # attributes arrive as separate rows for the same column_id, all
        # carrying the same profile evidence and live values. Group them
        # and probe each physical column once, over the union of its
        # descriptions' literals, or a column with one owning attribute
        # costs two probes against the query budget and the second
        # description's findings can go unchecked. Rows without a
        # column_id are grouped alone, so an injected row never joins
        # another column's probe.
        grouped: dict[Any, list[tuple[int, dict[str, Any], list[str]]]] = {}
        for index, row in table_rows:
            if (
                row.get("column_name") in pii_names
                or str(row.get("column_id") or "") in pii_rule_ids
                or str(row.get("column_id") or "") in ambiguous_ids
            ):
                mark_skipped([(index, row)])
                continue
            literals = extract_explicit_literals(row.get("description"))
            if not literals:
                continue
            key = row.get("column_id")
            if key is None:
                key = ("_row", index)
            grouped.setdefault(key, []).append((index, row, literals))
        for group in grouped.values():
            # Every row in the group is the same physical column, so the
            # first row's evidence, type and table settle the probe.
            column_row = group[0][1]
            union: list[str] = []
            seen: set[str] = set()
            for _, _, group_literals in group:
                for literal in group_literals:
                    if literal not in seen:
                        seen.add(literal)
                        union.append(literal)
            evidence = _profile_evidence(column_row, dialect)
            # On a pad-insensitive CHAR column the stored and probed values
            # are stripped, so a literal carrying its own trailing spaces
            # ('COE ') is compared stripped too — the filter on it would
            # match the same rows as one on 'COE'. The finding still
            # reports the literal as written.
            padded = _pad_insensitive_char(column_row.get("data_type"), dialect)
            # Stored evidence carries no provenance or age, so it does not
            # settle a literal on its own when a live probe can run: every
            # literal is probed, and a value only the stored profile holds
            # reports not observed. Evidence settles a literal only where
            # probing is impossible by a fixed limit — no connector, a
            # non-text column (whose returned values do not render the way
            # the literal reads), a connector with no known parameter
            # placeholder, or a BigQuery wildcard table, which qualify
            # points at its schema shard alone, so a probe there could
            # report a literal another shard holds as not observed. A
            # probe skipped for budget, breaker, cancellation or
            # failure leaves the literal unchecked rather than trusting
            # the stored profile.
            in_scope = connector is not None and _relation_in_scope(
                connector, column_row
            )
            if connector is not None and not in_scope:
                out_of_scope_columns += 1
            fixed_limit = (
                connector is None
                or not in_scope
                or not is_string_type(column_row.get("data_type"))
                or _parameter_placeholder(connector) is None
                or (
                    str(dialect or "").lower() == "bigquery"
                    and "*" in str(column_row.get("table_name") or "")
                )
            )
            # Completed chunks keep their live results: a later chunk
            # skipped for budget, breaker or time, or one that fails,
            # leaves only its own literals unchecked.
            probed: set[str] = set()
            checked: set[str] = set()
            skip_group = False
            if (
                not fixed_limit
                and not timeout_unavailable
                and probes_left > 0
                and not _sampling_breaker.is_open(connector)
            ):
                for start in range(0, len(union), MAX_LITERALS_PER_PROBE):
                    if (
                        probes_left <= 0
                        or stopped()
                        or _sampling_breaker.is_open(connector)
                    ):
                        break
                    # Refresh the written-tag decision before each chunk:
                    # a PII tag applied directly while an earlier chunk
                    # or column was probing is not in the per-table
                    # snapshot, and no further literals of this column
                    # are sent once it lands. A failed refresh stops
                    # probing this column rather than trusting a stale
                    # decision; chunks already checked keep their
                    # results, and a column stopped before its first
                    # chunk is skipped whole.
                    if column_row.get("column_id"):
                        try:
                            now_pii = pii_column_names(
                                [
                                    {
                                        "id": column_row.get("column_id"),
                                        "name": column_row.get("column_name"),
                                    }
                                ]
                            )
                        except Exception:
                            logger.warning(
                                "Description-literal check stopped for "
                                "%s.%s — could not refresh PII tags "
                                "before probing",
                                column_row.get("table_name"),
                                column_row.get("column_name"),
                                exc_info=True,
                            )
                            skip_group = not checked
                            break
                        if column_row.get("column_name") in now_pii:
                            skip_group = not checked
                            break
                    if stopped():
                        break
                    chunk = union[start : start + MAX_LITERALS_PER_PROBE]
                    probes_left -= 1
                    try:
                        found = _probe_column(
                            connector,
                            column_row,
                            chunk,
                            started + MAX_VALIDATION_SECONDS,
                        )
                    except StatementTimeoutUnavailable:
                        # The connector cannot enforce the probe cap, so
                        # no probe runs uncapped and no later column is
                        # retried against it this pass. The literals stay
                        # unchecked; stored evidence does not settle them.
                        timeout_unavailable = True
                        logger.warning(
                            "Description-literal check for database %r "
                            "cannot enforce its probe timeout — literals "
                            "are unchecked",
                            database_name,
                        )
                        break
                    if found is None:
                        break
                    probed.update(found)
                    checked.update(chunk)
            if skip_group:
                mark_skipped((index, row) for index, row, _ in group)
                continue
            for _, row, literals in group:
                for literal in literals:
                    compared = literal.rstrip(_PADDING) if padded else literal
                    if literal in checked:
                        status = OBSERVED if compared in probed else NOT_OBSERVED
                    elif fixed_limit and compared in evidence:
                        status = OBSERVED
                    else:
                        status = UNCHECKED
                    report.findings.append(
                        LiteralFinding(
                            table_name=str(row.get("table_name") or ""),
                            column_name=str(row.get("column_name") or ""),
                            literal=literal,
                            status=status,
                            attribute_name=row.get("attribute_name"),
                        )
                    )

    if out_of_scope_columns:
        logger.info(
            "Description-literal check (database=%r): %d column(s) outside "
            "the operator's ingest selection were not probed",
            database_name,
            out_of_scope_columns,
        )
    _log_report(database_name, report)
    return report


def _log_report(database_name: str, report: LiteralValidationReport) -> None:
    if not report.findings and not report.skipped_columns:
        return
    logger.info(
        "Description-literal check (database=%r): %d observed, %d not "
        "observed, %d unchecked, %d skipped (PII)",
        database_name,
        report.count(OBSERVED),
        report.count(NOT_OBSERVED),
        report.count(UNCHECKED),
        report.skipped_columns,
    )
    # Not-observed is actionable, so it warns; unchecked is mostly a fixed
    # limit of the dialect or column type, so it is named at info level
    # rather than warning on every run of an unsupported warehouse.
    for status, wording, level in (
        (NOT_OBSERVED, "not observed in the source", logging.WARNING),
        (UNCHECKED, "could not be checked against the source", logging.INFO),
    ):
        named = [finding for finding in report.findings if finding.status == status]
        if not named:
            continue
        # Columns are named, literal values are not: the log is a
        # diagnostic route, and description text does not belong in it.
        identities = list(
            dict.fromkeys(
                f"{finding.table_name}.{finding.column_name}"
                + (
                    f" (attribute {finding.attribute_name!r})"
                    if finding.attribute_name
                    else ""
                )
                for finding in named
            )
        )
        displayed = identities[:_FINDINGS_LOG_LIMIT]
        remaining = len(identities) - len(displayed)
        logger.log(
            level,
            "%d description literal(s) %s: %s%s",
            len(named),
            wording,
            ", ".join(displayed),
            f" and {remaining} more column(s)" if remaining else "",
        )
