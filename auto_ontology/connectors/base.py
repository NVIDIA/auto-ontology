# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Abstract base class for SQL database connectors.

Every connector used by ingestion or the text-to-SQL agent implements this
interface; the concrete ones live alongside this module in
:mod:`auto_ontology.connectors` and are discovered through
:func:`auto_ontology.connectors.registry.get_connectors`.

The contract is expressed entirely in terms of DataFrames with named
columns rather than typed row objects, because the ingestion pipeline feeds
them straight into pandas. Each method's docstring lists the columns the
caller relies on — a connector that omits a required column fails at
ingestion time, not at import, so keep the shapes exact.

Example
-------
::

    from auto_ontology.connectors.base import SQLDatabase

    class MyConnector(SQLDatabase):
        def __init__(self, connection_string: str) -> None:
            ...

        def execute(self, sql, parameters=None):
            ...

        # implement remaining abstract methods ...
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

import pandas as pd

from auto_ontology.utils.sql_identifiers import qualified_name

if TYPE_CHECKING:  # pragma: no cover - typing only
    from auto_ontology.catalog.table_filter import TableFilter


# A cancellation this far short of the caller's cap was not the caller's cap:
# the engine has a lower limit of its own (a warehouse- or account-level
# statement timeout). Generous, because connect time is inside the measurement.
_OWN_CAP_FRACTION = 0.9


class StatementTimeout(TimeoutError):
    """A statement outlived a time limit and was stopped.

    Every connector raises this when the cap passed as ``execute(...,
    timeout_s=...)`` fires, whether the engine or the client enforces it, so
    callers can recognise a timeout by type alone.
    """

    def __init__(
        self,
        timeout_s: float,
        message: str | None = None,
        *,
        elapsed_s: float | None = None,
    ) -> None:
        if message is None:
            message = _timeout_message(timeout_s, elapsed_s)
        super().__init__(message)
        self.timeout_s = timeout_s
        self.elapsed_s = elapsed_s

    @classmethod
    def since(cls, timeout_s: float, started: float) -> "StatementTimeout":
        """Build the error for a statement started at ``time.monotonic()`` *started*.

        For server-reported cancellations, where the engine may have stopped
        the statement at a lower limit of its own rather than at *timeout_s*.
        """
        return cls(timeout_s, elapsed_s=time.monotonic() - started)


class StatementTimeoutUnavailable(RuntimeError):
    """A required statement timeout cannot be enforced on this connector.

    Raised before the statement runs, by a connector that advertises
    ``supports_required_timeout`` when the engine refuses the cap (Trino
    access control denying ``query_max_run_time``, a MySQL server with no
    timeout variable). Deliberately not a :class:`StatementTimeout`: the
    statement was not slow, it never ran, and telling the user to raise a
    limit would be wrong. Callers that asked for the cap because running
    uncapped is not acceptable skip the work; callers that did not ask
    keep the best-effort fallback.
    """


class StatementCancelled(RuntimeError):
    """A caller's cancel check fired before the statement was sent.

    Raised by a connector that advertises ``supports_cancel_check`` when
    the check it was handed returns true on entry or after session setup,
    immediately before dispatch. The statement never ran and its
    parameters were never sent, so this is neither a failure nor a
    timeout: callers stop the pass and leave the work unchecked.
    Deliberately not a :class:`StatementTimeout`.
    """


def raise_if_cancelled(cancel_check: "Callable[[], bool] | None") -> None:
    """Raise :class:`StatementCancelled` when *cancel_check* says stop."""
    if cancel_check is not None and cancel_check():
        raise StatementCancelled(
            "statement not sent: the caller's cancel check fired during setup"
        )


def _timeout_message(timeout_s: float, elapsed_s: float | None) -> str:
    if elapsed_s is not None and elapsed_s < timeout_s * _OWN_CAP_FRACTION:
        return (
            f"Query cancelled by the database's own statement timeout after "
            f"{elapsed_s:.0f}s, before the {timeout_s:g}s limit in Settings > "
            "Management. Simplify the query, or raise the limit configured on the "
            "database or warehouse; raising it in Settings > Management will not help."
        )
    return (
        f"Query cancelled: it ran longer than the {timeout_s:g}s statement "
        "timeout. Simplify the query or raise the timeout in Settings > Management."
    )


class SQLDatabase(ABC):
    """Abstract SQL database connector.

    Subclasses must implement all abstract methods. The context-manager
    protocol (``__enter__`` / ``__exit__``) is provided by this base class
    and delegates to :meth:`close`.

    Parameters
    ----------
    connection_string:
        A driver-specific connection string or database path.
    dialect:
        SQL dialect used by this connector (e.g. ``"duckdb"``, ``"snowflake"``).
        Used by the text-to-SQL agent to emit dialect-appropriate SQL.
    """

    #: Whether :meth:`execute` takes a ``timeout_s`` cap that is free to apply.
    #: Callers running a query that should be cheap — profiling samples — pass
    #: a cap when this is set, so an engine that has stopped answering costs
    #: seconds instead of the driver's own timeout (900s on Kyuubi).
    #:
    #: Having a ``timeout_s`` parameter is not enough to set this. Databricks
    #: has one, but honouring it there means opening a fresh session per
    #: statement, which during ingestion costs far more than the cap saves.
    supports_statement_timeout: bool = False

    #: Whether :meth:`execute` takes ``require_timeout=True`` alongside
    #: ``timeout_s`` and then either enforces the cap or raises
    #: :class:`StatementTimeoutUnavailable` before the statement runs.
    #: Only a connector whose cap can be refused needs this: where the
    #: cap always applies, ``supports_statement_timeout`` alone is the
    #: guarantee. A connector that can silently drop the cap must either
    #: implement this or not advertise a timeout at all — guardrail
    #: capabilities are promises, not hints, and a caller that needs the
    #: guardrail must never get a statement run without it.
    supports_required_timeout: bool = False

    #: The most rows :meth:`execute` returns, when the connector cuts a result
    #: short without raising; ``None`` when it returns every row. A reader that
    #: judges "fewer rows than I asked for" to mean "that is all of them" has to
    #: check this first.
    result_row_cap: int | None = None

    #: Whether :meth:`execute` takes ``read_only=True`` and has the engine
    #: refuse writes for that statement. Agent-issued SQL passes it when this is
    #: set; a parse-level check alone cannot see what a called function does.
    supports_read_only: bool = False

    #: Whether :meth:`execute` takes ``cancel_check`` — a zero-argument
    #: callable returning true when the caller wants the statement not
    #: sent — and calls it before opening a session and again after all
    #: session setup, immediately before sending the caller's statement,
    #: raising :class:`StatementCancelled` instead of dispatching. Setup
    #: statements that carry no caller parameters and read no data are
    #: not dispatch. Like the timeout flags this is a promise, not a
    #: hint: do not advertise it unless both checkpoints exist, because a
    #: caller that needs the stop honoured cannot see inside ``execute``.
    #: In-process connectors (SQLite, DuckDB) leave it unset: their
    #: setup is not a network round trip a stop can arrive during.
    supports_cancel_check: bool = False

    #: The positional placeholder :meth:`execute` binds, when known. This is
    #: a driver property, not a dialect property: ODBC reports the DBMS
    #: dialect but pyodbc binds only ``?``, while another connector can
    #: report a neighbouring dialect whose placeholder its driver rejects.
    #: ``None`` means unknown, so callers must not guess a probe statement.
    parameter_placeholder: str | None = None

    #: The type the semantic FK join check casts both columns to when their
    #: own types will not compare. It goes to sqlglot, which spells it for
    #: :attr:`dialect`, so ``TEXT`` is right wherever that spelling can be
    #: compared with ``=``. Override it where it cannot: Oracle's spelling is
    #: ``CLOB``, which ``=`` rejects.
    text_cast_type: str = "TEXT"

    #: Declared column types (upper case, without a length) that profiling
    #: leaves out of its row sample. The sample is up to 1,000 rows, and a
    #: driver that reads a large-object column in full would hold every value
    #: in memory. Empty by default, so existing connectors sample as before.
    unsampled_column_types: frozenset[str] = frozenset()

    #: Optional regex allow/deny filter over relation names, set from the
    #: connection by :func:`auto_ontology.connectors.registry.create_connector`.
    #: Connectors do not read it themselves — it is enforced centrally in
    #: :func:`auto_ontology.catalog.extract.create_dataframe`, so every
    #: connector honours it without implementing anything.
    table_filter: "TableFilter | None" = None

    @abstractmethod
    def __init__(self, connection_string: str) -> None: ...

    @classmethod
    def ingest_scope_terms(
        cls, connection: Mapping[str, Any], schemas: list[str]
    ) -> list[str]:
        """Connection inputs beyond the allowlist that decide what is ingested.

        The schema allowlist and the table filter are compared for every
        connector when a connection is edited; a change to either re-ingests.
        A connector whose scope also depends on another field returns that
        field here as ``key=value`` terms, and a change to them re-ingests too.

        Args:
            connection: The stored connection, as the API saves it.
            schemas: The cleaned allowlist, empty when there is none.

        Returns:
            Extra scope terms; none by default.
        """
        return []

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    @abstractmethod
    def execute(self, sql: str, parameters: Optional[list] = None) -> pd.DataFrame:
        """Execute a SQL statement and return the result as a DataFrame.

        Parameters
        ----------
        sql:
            SQL query to execute.
        parameters:
            Optional positional parameters for parameterised queries.
        """

    # ------------------------------------------------------------------
    # Schema introspection
    # ------------------------------------------------------------------

    @abstractmethod
    def get_tables(self) -> pd.DataFrame:
        """Return all tables.

        Required columns: ``table_schema``, ``table_name``.

        Optional column: ``table_type`` — stored on the catalog table.
        Canonical values are defined in
        :class:`auto_ontology.catalog.constants.TableTypes` (``view``,
        ``materialized view``, ``base table``). Connectors that do not
        provide it default to ``base table`` during ingestion.
        """

    @abstractmethod
    def get_columns(self) -> pd.DataFrame:
        """Return all columns.

        Expected columns: ``table_schema``, ``table_name``,
        ``column_name``, ``data_type``, ``is_nullable``.

        ``is_nullable`` must be a **boolean**, not the ``'YES'``/``'NO'``
        text that ``information_schema`` reports — convert at the query
        (``is_nullable = 'YES'``) or in the driver loop. Both strings are
        truthy, so a connector that leaks them makes every column read as
        nullable. A missing or null value means "could not determine", which
        the catalog stores as NULL and callers treat as nullable.
        """

    @abstractmethod
    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """Return recent / historical queries if the backend supports it.

        Expected columns: ``end_time``, ``query_text``.
        Connectors without query history should return an empty DataFrame
        with those two columns.

        Parameters
        ----------
        hours:
            Only return queries whose ``end_time`` falls within the last
            ``hours`` hours. Defaults to 24.
        """

    @abstractmethod
    def get_views(self) -> pd.DataFrame:
        """Return all views.

        Expected columns: ``table_schema``, ``table_name``,
        ``view_definition``.
        """

    @abstractmethod
    def get_pks(self) -> pd.DataFrame:
        """Return primary key columns.

        Expected columns: ``table_schema``, ``table_name``,
        ``column_name``, ``ordinal_position``.
        """

    @abstractmethod
    def get_fks(self) -> pd.DataFrame:
        """Return foreign key columns.

        Expected columns: ``table_schema``, ``table_name``,
        ``column_name``, ``referenced_schema``, ``referenced_table``,
        ``referenced_column``. Optionally ``constraint_name``, unique per
        table: the rows of one composite key share it, which is how they are
        later joined together rather than one column at a time.
        """

    def get_partition_columns(self) -> pd.DataFrame | None:
        """Return the partition columns of the tables the extraction read.

        Concrete, like :meth:`qualify`, so that a connector with nothing to
        say needs no code: ``None`` reports nothing, and the catalog then
        records nothing. Called by catalog extraction after the other
        ``get_*`` methods, so an override may answer from what they read.

        Expected columns: ``table_schema``, ``table_name`` and
        ``partition_columns``, a list of column names in partition order, empty
        for a table that is not partitioned. A table the connector cannot
        settle has no row, and the catalog keeps what an earlier ingest
        stored for it. A frame with no rows settles no table, so every stored
        table list stays; only the lists of views are cleared.
        """
        return None

    @property
    @abstractmethod
    def dialect(self) -> str:
        """Return the dialect of the database.

        Returns:
            A sqlglot-compatible dialect name for this engine
            (e.g. ``"duckdb"``, ``"snowflake"``).
        """

    @property
    @abstractmethod
    def database_name(self) -> str:
        """Return the name of the connected database.

        Returns:
            The database name as reported by the backend (e.g. ``"mydb"``).
        """

    def qualify(self, schema: Optional[str], table: str) -> str:
        """Return a quoted, fully-qualified reference to *table*.

        Deliberately concrete rather than abstract: the two-level
        ``schema.table`` default is right for every engine whose connection
        binds a database, so connectors only override when it is not.

        Engines with a three-level namespace (``catalog.schema.table`` --
        Kyuubi, Trino, Databricks) MUST override this to prepend the bound
        catalog. Without it a bare ``schema.table`` resolves against the
        session's default catalog, where the tables do not exist, and every
        profiling probe fails with TABLE_OR_VIEW_NOT_FOUND -- silently, since
        the caller treats a failed probe as "no profile available".

        Do not reach for :attr:`database_name` to build this at the call site:
        it means the catalog on those three connectors but the database on the
        rest, where ``mydb.public.orders`` is invalid. Qualification is the
        connector's rule, not the caller's.

        Args:
            schema: Owning schema, or ``None`` for an unqualified table.
            table: Table name.

        Returns:
            A reference safe to interpolate into SQL for this dialect.
        """
        return qualified_name(schema, table, dialect=self.dialect)

    def relation_in_ingest_scope(self, schema: Optional[str], table: str) -> bool:
        """Whether ingestion would read ``schema.table`` on this connector.

        Guardrails a caller relies on are enforced at dispatch or
        declared, never assumed. A statement built from stored catalog
        rows — an imported model can name relations the operator never
        selected — must read nothing ingestion would not, so the caller
        asks here before qualifying or probing. The method does no I/O
        and must not be looser than ingest; when it cannot decide it
        returns ``False``.

        It covers the operator's selection and system schemas, not
        per-object type exclusions ingestion also applies (partition
        children, extension-owned views): those need I/O to see, and a
        stored row naming one reads only what the account grant allows,
        as profiling does.

        This base implementation applies ``table_filter`` only, with the
        same unqualified-name, case-sensitive matching extract uses.
        That is the whole scope only for connectors that ignore the
        schema allowlist. A connector that narrows what ingestion reads
        — a schema allowlist, a URL-pinned schema, a resolved schema
        set — MUST override this with the same normalisation its ingest
        path applies, calling ``super()`` for the table filter.
        """
        table_filter = getattr(self, "table_filter", None)
        return table_filter is None or table_filter.keep(table)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @abstractmethod
    def close(self) -> None:
        """Release any resources held by this connector."""

    def __enter__(self) -> "SQLDatabase":
        return self

    def __exit__(self, *args) -> None:
        self.close()
