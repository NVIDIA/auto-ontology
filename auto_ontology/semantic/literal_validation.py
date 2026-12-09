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

Stored profile evidence (``sample_values`` / ``distinct_values``) settles a
literal first; what it does not hold is probed live, batched into one
parameterized membership query per physical column, so a value that occurs
only past the profiled row prefix is still found. Stored values are
compared exactly — a stored ``'COE  '`` does not settle the literal
``'COE'``, because on most warehouses the filter would not match it
either (MySQL's PAD SPACE collations are the exception: there a filter
would match the padded value, so the exact comparison can cost a
spurious warning) — except on
fixed-width ``CHAR`` columns, whose values are space-padded and whose
comparisons ignore the padding. Only text-typed columns are probed: on a
timestamp, numeric or boolean column the value a driver returns does not
render the way the literal reads (a timestamp gains a time part, a double
reads ``1.0``, a boolean reads ``True``), and a warehouse collation can
match a case the returned value then fails — so those literals are
``unchecked``, never falsely ``not observed``.

The probe is subject to the sampling circuit breaker, a per-run query
budget and a total time budget, and the pass stops probing when the
compilation is cancelled; anything it cannot run — no connector, an open
breaker, a dialect whose parameter style is not known, a failed or skipped
query, an exhausted budget, a stopped pass — is ``unchecked``, never
silently treated as absent.

Stored profile evidence is taken at face value: the profile fields carry no
provenance, so values a model import wrote there settle a literal the same
way profiled ones do.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from auto_ontology.dal.attributes import fetch_columns_for_literal_validation
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.visit_enter import (
    _PROFILING_QUERY_TIMEOUT_SECONDS,
    _resolve_connector,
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
#: columns; past the budget the remaining literals are reported unchecked
#: rather than left unreported.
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
#: Not-observed literals named in the warning log; the rest are counted.
_NOT_OBSERVED_LOG_LIMIT = 20

# Parameter placeholder per connector dialect, for the drivers whose style
# is known. A dialect missing here is not guessed at: its literals are
# reported unchecked.
_PARAMETER_STYLES = {
    "postgres": "%s",
    "mysql": "%s",
    "snowflake": "%s",
    "sqlite": "?",
    "duckdb": "?",
    "bigquery": "?",
}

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
    """The single-quoted spans of *description*, in order, de-duplicated."""
    if not description:
        return []
    literals: list[str] = []
    seen: set[str] = set()
    for match in _QUOTED_LITERAL.finditer(description):
        literal = match.group(1).strip()
        if literal and literal not in seen:
            seen.add(literal)
            literals.append(literal)
    return literals


def _profile_evidence(row: dict[str, Any]) -> set[str]:
    """The column's stored profile values, rendered the way a literal reads.

    Compared exactly: a stored value padded with spaces is not the literal
    without them, because a filter on the literal would not match it
    either. The one exception is a fixed-width CHAR column, whose values
    are padded by the type itself and whose comparisons ignore the
    padding — there the trailing spaces are stripped.
    """
    padded = _is_fixed_width_char(row.get("data_type"))
    evidence: set[str] = set()
    for key in ("sample_values", "distinct_values"):
        for value in parse_sample_values(row.get(key)) or []:
            rendered = render_sample_value(value)
            evidence.add(rendered.rstrip(_PADDING) if padded else rendered)
    return evidence


def _execute_probe(connector: "SQLDatabase", sql: str, parameters: list[str]) -> Any:
    """Run a membership probe, capped the way the profiling queries are."""
    if getattr(connector, "supports_statement_timeout", False) is True:
        return connector.execute(
            sql, parameters, timeout_s=_PROFILING_QUERY_TIMEOUT_SECONDS
        )
    return connector.execute(sql, parameters)


def _probe_column(
    connector: "SQLDatabase",
    row: dict[str, Any],
    literals: list[str],
) -> set[str] | None:
    """The subset of *literals* the live column holds, or ``None`` on failure.

    One parameterized membership query for the whole batch: the values are
    bound, never interpolated, so a literal cannot change the statement.
    """
    dialect = getattr(connector, "dialect", None)
    placeholder = _PARAMETER_STYLES.get(str(dialect or ""))
    if placeholder is None:
        return None
    quoted = quoted_identifier(row["column_name"], dialect)
    qualified = connector.qualify(row.get("schema_name"), row["table_name"])
    placeholders = ", ".join([placeholder] * len(literals))
    sql = (
        f"SELECT DISTINCT {quoted} FROM {qualified} WHERE {quoted} IN ({placeholders})"
    )
    try:
        df = _execute_probe(connector, sql, list(literals))
    except Exception as exc:
        _sampling_breaker.record_failure(connector, exc)
        logger.warning(
            "Description-literal probe on %s.%s failed (%s) — its literals "
            "are unchecked",
            qualified,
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
    # Exact, except on a fixed-width CHAR column, whose returned values
    # carry the type's own padding.
    padded = _is_fixed_width_char(row.get("data_type"))
    found: set[str] = set()
    for value in df.iloc[:, 0]:
        rendered = render_sample_value(value)
        found.add(rendered.rstrip(_PADDING) if padded else rendered)
    return found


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
    are never sampled, so they are not probed either — and when the PII
    tags cannot be read a table's columns are skipped rather than guessed
    at; skipped columns are counted on the report either way.
    """
    rows = (
        fetch_columns_for_literal_validation(database_name)
        if columns is None
        else columns
    )
    if connector is None:
        connector = _resolve_connector(database_name)

    report = LiteralValidationReport()
    probes_left = MAX_PROBE_QUERIES
    started = time.monotonic()

    def stopped() -> bool:
        """Whether the pass should stop probing: cancelled, or out of time."""
        return is_cancelled() or (time.monotonic() - started) >= MAX_VALIDATION_SECONDS

    rows_by_table: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_table.setdefault(str(row.get("table_id") or ""), []).append(row)

    for table_rows in rows_by_table.values():
        try:
            pii_names = pii_column_names(
                [
                    {"id": row.get("column_id"), "name": row.get("column_name")}
                    for row in table_rows
                ]
            )
        except Exception:
            logger.warning(
                "Description-literal check skipped for table %s — could not "
                "read PII tags",
                table_rows[0].get("table_name"),
                exc_info=True,
            )
            report.skipped_columns += len(table_rows)
            continue
        for row in table_rows:
            if row.get("column_name") in pii_names:
                report.skipped_columns += 1
                continue
            literals = extract_explicit_literals(row.get("description"))
            if not literals:
                continue
            evidence = _profile_evidence(row)
            unresolved = [literal for literal in literals if literal not in evidence]
            probed: set[str] | None = set()
            if unresolved:
                if (
                    connector is None
                    or probes_left <= 0
                    # Only text columns are probed: on any other type the
                    # value the driver returns does not render the way the
                    # literal reads, so a probe could only manufacture a
                    # false "not observed".
                    or not is_string_type(row.get("data_type"))
                    or _sampling_breaker.is_open(connector)
                ):
                    probed = None
                else:
                    probed = set()
                    for start in range(0, len(unresolved), MAX_LITERALS_PER_PROBE):
                        if (
                            probes_left <= 0
                            or stopped()
                            or _sampling_breaker.is_open(connector)
                        ):
                            probed = None
                            break
                        chunk = unresolved[start : start + MAX_LITERALS_PER_PROBE]
                        probes_left -= 1
                        found = _probe_column(connector, row, chunk)
                        if found is None:
                            probed = None
                            break
                        probed.update(found)
            for literal in literals:
                if literal in evidence or (probed is not None and literal in probed):
                    status = OBSERVED
                elif probed is None:
                    status = UNCHECKED
                else:
                    status = NOT_OBSERVED
                report.findings.append(
                    LiteralFinding(
                        table_name=str(row.get("table_name") or ""),
                        column_name=str(row.get("column_name") or ""),
                        literal=literal,
                        status=status,
                        attribute_name=row.get("attribute_name"),
                    )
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
    missing = [finding for finding in report.findings if finding.status == NOT_OBSERVED]
    if missing:
        displayed = [
            f"{finding.table_name}.{finding.column_name}"
            + (
                f" (attribute {finding.attribute_name!r})"
                if finding.attribute_name
                else ""
            )
            + f" {finding.literal!r}"
            for finding in missing[:_NOT_OBSERVED_LOG_LIMIT]
        ]
        remaining = len(missing) - len(displayed)
        logger.warning(
            "%d description literal(s) not observed in the source: %s%s",
            len(missing),
            ", ".join(displayed),
            f" and {remaining} more" if remaining else "",
        )
