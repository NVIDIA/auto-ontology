# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pull schema entities out of a SQLDatabase connector.

``extract_tabular_db_data`` takes a **connector** directly: it reads nothing
else, and taking a wrapper object would leave a library dependency in code that
is otherwise storage- and library-agnostic.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from auto_ontology.catalog import table_filter
from auto_ontology.catalog.normalize import normalize_columns, normalize_tables

if TYPE_CHECKING:  # pragma: no cover - typing only
    from auto_ontology.connectors.base import SQLDatabase

logger = logging.getLogger(__name__)


class IncompleteCatalogExtractionError(RuntimeError):
    """Raised when listed relations do not have a complete column inventory."""


def _relation_keys(frame: "pd.DataFrame | None") -> set[tuple[str, str]]:
    if frame is None or frame.empty:
        return set()
    keys: set[tuple[str, str]] = set()
    for _, row in frame.iterrows():
        raw_schema = row.get("table_schema")
        raw_table = row.get("table_name")
        schema = "" if pd.isna(raw_schema) else str(raw_schema)
        table = "" if pd.isna(raw_table) else str(raw_table)
        if table:
            keys.add((schema, table))
    return keys


def _validate_relation_column_coverage(
    tables: "pd.DataFrame | None", columns: "pd.DataFrame | None"
) -> None:
    """Fail closed when a connector lists relations it could not describe.

    The contract every connector owes this function: **never report a relation
    in ``get_tables()``/``get_views()`` that ``get_columns()`` has no rows for.**
    A table map with zero columns is what a partial extraction looks like from
    here, and it is indistinguishable from a complete one — the catalog lands,
    retrieval offers the table, and every generated query against it fails.

    Meeting the contract is the connector's job, not this function's, because
    only the connector knows whether one relation failed or the whole scope did.
    :meth:`auto_ontology.connectors.kyuubi.KyuubiDatabase._introspect` and
    :meth:`auto_ontology.connectors.databricks.DatabricksDatabase._describe_pass` both drop
    a relation they cannot describe from *both* frames, and both raise when the
    failure is scope-wide rather than per-relation. This is the backstop for a
    connector that gets that wrong: it turns a silently incomplete catalog into
    a loud failure before anything is written.
    """
    listed = _relation_keys(tables)
    if not listed:
        return
    described = _relation_keys(columns)
    missing = sorted(listed - described)
    if not missing:
        return
    preview = ", ".join(
        f"{schema + '.' if schema else ''}{table}" for schema, table in missing[:10]
    )
    suffix = "" if len(missing) <= 10 else f" (+{len(missing) - 10} more)"
    raise IncompleteCatalogExtractionError(
        f"Catalog extraction listed {len(listed)} relation(s), but "
        f"{len(missing)} had no described columns: {preview}{suffix}"
    )


def create_dataframe(connector: "SQLDatabase"):
    """Extract raw schema DataFrames from any SQLDatabase connector.

    The connector's optional ``table_filter`` (set from the connection's
    allow/deny regexes, see :mod:`auto_ontology.catalog.table_filter`) is applied
    here, before column-coverage validation — this is the single point every
    connector's relations pass through, so the filter behaves identically for
    all of them.
    """
    tables = connector.get_tables()
    columns = connector.get_columns()
    views = connector.get_views()
    queries = connector.get_queries()
    pks = connector.get_pks()
    fks = connector.get_fks()
    tables, columns, views = table_filter.apply(
        tables,
        columns,
        views,
        getattr(connector, "table_filter", None) or table_filter.TableFilter(),
    )
    _validate_relation_column_coverage(tables, columns)
    return tables, columns, views, queries, pks, fks


def data_for_populate_tabular(connector: "SQLDatabase") -> dict[str, Any]:
    """Build the ``data`` dict ``populate_tabular_data()`` expects."""
    tables, columns, views, queries, pks, fks = create_dataframe(connector)
    filtered = getattr(connector, "authoritative_empty_scope", False) is True
    if filtered and (
        not connector.database_name
        or tables is None
        or columns is None
        or (
            tables.empty
            and (not columns.empty or (views is not None and not views.empty))
        )
    ):
        raise IncompleteCatalogExtractionError("Incomplete filtered catalog extraction")
    tables = normalize_tables(tables)
    columns = normalize_columns(columns)
    data = {
        "database_name": connector.database_name,
        "tables": tables,
        "columns": columns,
        "views": views,
        "pks": pks,
        "fks": fks,
        "queries": queries,
    }
    authorized_scope_token = getattr(connector, "authorized_scope_token", None)
    if authorized_scope_token is not None:
        data["authorized_scope_token"] = authorized_scope_token
    if filtered and tables.empty:
        # A complete, explicitly filtered extraction can remove the last schema,
        # fenced at write time to the saved connection scope that authorized it.
        data["replace_empty"] = True
        data["authorized_scope_token"] = authorized_scope_token
    # After the other reads, which a connector may answer it from. A connector
    # that reports nothing (None) or fails to, or settles no table (a frame
    # with no rows), leaves the stored table lists as they are: they are a
    # hint, and must not stop the ingest. A table with no row keeps its stored
    # list too. This is
    # accepted knowingly: a list stored by an earlier ingest stays when the
    # source stops reporting it, for example a warehouse that no longer has
    # partition_index, or a database moved to a connector that reports none,
    # until a later read settles that table again.
    try:
        partitions = connector.get_partition_columns()
    except Exception:  # noqa: BLE001 - a hint must not fail the ingest
        logger.warning(
            "Partition columns not read for %s — keeping what is stored",
            connector.database_name,
            exc_info=True,
        )
        partitions = None
    if partitions is not None:
        try:
            data["partitions"] = _of_listed_relations(partitions, tables)
        except Exception:  # noqa: BLE001 - a hint must not fail the ingest
            logger.warning(
                "Partition columns of %s malformed — keeping what is stored",
                connector.database_name,
                exc_info=True,
            )
    return data


def _of_listed_relations(
    partitions: pd.DataFrame, tables: pd.DataFrame
) -> pd.DataFrame:
    """The rows of *partitions* for relations in the (filtered) *tables*.

    A connector may report a table that the table filter then left out of the
    inventory; its row must not reach the store. A row with an empty list, a
    listed table that is not partitioned, is kept.
    """
    expected = {"table_schema", "table_name", "partition_columns"}
    if not isinstance(partitions, pd.DataFrame) or not expected <= set(
        partitions.columns
    ):
        raise ValueError("partition frame lacks " + ", ".join(sorted(expected)))
    if partitions.empty:
        return partitions
    listed = _relation_keys(tables)
    keep = [
        (str(schema), str(table)) in listed
        for schema, table in zip(partitions["table_schema"], partitions["table_name"])
    ]
    return partitions.loc[keep].reset_index(drop=True)


def extract_tabular_db_data(connector: "SQLDatabase | None" = None) -> dict[str, Any]:
    """Step 1 — pull schema entities from the relational DB into a data dict.

    Returns a data dict with keys ``database_name``, ``tables``, ``columns``,
    ``views``, ``pks``, ``fks``, ``queries`` and, when the connector reports
    them, ``partitions``, or ``{}`` when *connector* is ``None``.
    """
    if connector is None:
        return {}
    return data_for_populate_tabular(connector)
