# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a catalog refresh changed, from snapshots taken before and after it.

Pure: takes two :func:`auto_ontology.dal.catalog_refreshes.catalog_snapshot`
results and returns the JSON the refresh is reported with. Objects are matched
by name, as the write path matches them, so a rename reads as one column
removed and another added; ``id_kept`` on a changed column tells an in-place
retype (same catalog id) from a drop and re-add under the same name.
"""

from collections import defaultdict
from hashlib import sha256
from json import dumps
from typing import Any

type _ForeignKey = tuple[tuple[str, str, str], tuple[str, str, str]]

#: The table facts a refresh owns and reports when they change.
_TABLE_FACTS = ("table_type", "pk")
#: Likewise for columns.
_COLUMN_FACTS = ("data_type", "is_nullable")


def _table_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["schema"], row["table"]


def _column_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return row["schema"], row["table"], row["column"]


def _fk_key(row: dict[str, Any]) -> _ForeignKey:
    return (
        (row["source_schema"], row["source_table"], row["source_column"]),
        (row["target_schema"], row["target_table"], row["target_column"]),
    )


def _format_endpoint(parts: tuple[str, str, str]) -> str:
    def quote(part: str) -> str:
        return (
            '"' + part.replace('"', '""') + '"' if "." in part or '"' in part else part
        )

    return ".".join(quote(part) for part in parts)


def same_catalog_snapshot(
    before: dict[str, list[dict[str, Any]]],
    after: dict[str, list[dict[str, Any]]],
) -> bool:
    """Compare persisted catalog facts, independent of SQL result row order."""
    for kind in ("tables", "columns", "foreign_keys"):
        old, new = before.get(kind), after[kind]
        if old == new:
            continue
        if old is None or len(old) != len(new):
            return False
        if kind == "foreign_keys":
            if {(r["source_column_id"], r["target_column_id"]): r for r in old} != {
                (r["source_column_id"], r["target_column_id"]): r for r in new
            }:
                return False
        elif {r["id"]: r for r in old} != {r["id"]: r for r in new}:
            return False
    return True


def _changes(
    before: dict[str, Any], after: dict[str, Any], facts: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    return {
        fact: {"before": before.get(fact), "after": after.get(fact)}
        for fact in facts
        if before.get(fact) != after.get(fact)
    }


def _table_ref(key: tuple[str, str]) -> dict[str, str]:
    return {"schema": key[0], "table": key[1]}


def _column_ref(key: tuple[str, str, str]) -> dict[str, str]:
    return {"schema": key[0], "table": key[1], "column": key[2]}


def diff_snapshots(
    before: dict[str, list[dict[str, Any]]],
    after: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """The catalog part of a refresh report.

    Columns are reported added or removed only within tables present on both
    sides; a table added or removed is reported as such, not column by column.
    Lists are sorted, so equal refreshes give equal reports.
    """
    tables_before = {_table_key(row): row for row in before["tables"]}
    tables_after = {_table_key(row): row for row in after["tables"]}
    kept_tables = tables_before.keys() & tables_after.keys()

    changed_tables = []
    for key in sorted(kept_tables):
        changes = _changes(tables_before[key], tables_after[key], _TABLE_FACTS)
        if changes:
            changed_tables.append({**_table_ref(key), "changes": changes})

    columns_before = {_column_key(row): row for row in before["columns"]}
    columns_after = {_column_key(row): row for row in after["columns"]}

    def in_kept_table(key: tuple[str, str, str]) -> bool:
        return key[:2] in kept_tables

    changed_columns = []
    for key in sorted(columns_before.keys() & columns_after.keys()):
        old, new = columns_before[key], columns_after[key]
        changes = _changes(old, new, _COLUMN_FACTS)
        if changes:
            changed_columns.append(
                {
                    **_column_ref(key),
                    "id_kept": old["id"] == new["id"],
                    "changes": changes,
                }
            )
    added_columns = [
        {**_column_ref(key), "data_type": columns_after[key].get("data_type")}
        for key in sorted(columns_after.keys() - columns_before.keys())
        if in_kept_table(key)
    ]
    removed_columns = [
        {**_column_ref(key), "data_type": columns_before[key].get("data_type")}
        for key in sorted(columns_before.keys() - columns_after.keys())
        if in_kept_table(key)
    ]

    fks_before = {_fk_key(row) for row in before["foreign_keys"]}
    fks_after = {_fk_key(row) for row in after["foreign_keys"]}

    def fk_refs(keys: set[_ForeignKey]) -> list[dict[str, str]]:
        return [
            {"source": _format_endpoint(src), "target": _format_endpoint(dst)}
            for src, dst in sorted(keys)
        ]

    report = {
        "tables": {
            "added": [_table_ref(k) for k in sorted(tables_after.keys() - kept_tables)],
            "removed": [
                _table_ref(k) for k in sorted(tables_before.keys() - kept_tables)
            ],
            "changed": changed_tables,
        },
        "columns": {
            "added": added_columns,
            "removed": removed_columns,
            "changed": changed_columns,
        },
        "foreign_keys": {
            "added": fk_refs(fks_after - fks_before),
            "removed": fk_refs(fks_before - fks_after),
        },
    }
    report["summary"] = {
        kind: {outcome: len(items) for outcome, items in outcomes.items()}
        for kind, outcomes in report.items()
    }
    report["summary"]["tables"]["unchanged"] = len(kept_tables) - len(changed_tables)
    return report


def key_dependencies(
    before: dict[str, list[dict[str, Any]]],
    after: dict[str, list[dict[str, Any]]],
) -> tuple[list[str], list[str]]:
    """Catalog ids a reviewed definition depends on through a changed key.

    The tables whose primary key changed, and the columns at either end of a
    foreign key added or removed: a definition reading them may count a
    different grain or join differently, even though nothing it names moved.
    """
    tables_before = {_table_key(row): row for row in before["tables"]}
    table_ids = sorted(
        row["id"]
        for row in after["tables"]
        if (old := tables_before.get(_table_key(row))) is not None
        and old.get("pk") != row.get("pk")
    )
    fks_before = {_fk_key(row): row for row in before["foreign_keys"]}
    fks_after = {_fk_key(row): row for row in after["foreign_keys"]}
    changed = [fks_before[k] for k in fks_before.keys() - fks_after.keys()] + [
        fks_after[k] for k in fks_after.keys() - fks_before.keys()
    ]
    column_ids = sorted(
        {
            column_id
            for row in changed
            for column_id in (row["source_column_id"], row["target_column_id"])
        }
    )
    return table_ids, column_ids


def changed_semantic_tables(
    before: dict[str, list[dict[str, Any]]],
    after: dict[str, list[dict[str, Any]]],
    *,
    regenerate: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Identify added, changed and dropped tables for durable compilation.

    The no-Term work list alone cannot retry an interrupted first compile
    after its Term was committed. FK facts enter the fingerprints of both
    endpoints. Neither data samples nor compiler-owned links enter a fingerprint.
    """

    def inputs(
        snapshot: dict[str, list[dict[str, Any]]],
    ) -> dict[str, tuple[Any, ...]]:
        columns = defaultdict(list)
        for row in snapshot["columns"]:
            columns[_table_key(row)].append(
                (
                    row["column"],
                    row["id"],
                    row.get("data_type"),
                    row.get("is_nullable"),
                    row.get("ordinal_position"),
                    row.get("description"),
                )
            )
        edges = defaultdict(list)
        for row in snapshot["foreign_keys"]:
            src, dst = _fk_key(row)
            edge = (src, dst, row["source_column_id"], row["target_column_id"])
            edges[src[:2]].append(edge)
            if src[:2] != dst[:2]:
                edges[dst[:2]].append(edge)
        return {
            row["id"]: (
                _table_key(row),
                row.get("table_type"),
                row.get("pk"),
                row.get("description"),
                sorted(columns[_table_key(row)]),
                sorted(edges[_table_key(row)]),
            )
            for row in snapshot["tables"]
        }

    # A checkpoint written by the previous version has only key facts. It
    # still detects key drift, but cannot infer a previous column inventory.
    current = inputs(after)
    previous = inputs({"columns": after["columns"], **before})
    previous_rows = {row["id"]: row for row in before["tables"]}
    regenerate = regenerate or set()
    jobs = []
    for table_id in sorted(previous.keys() | current.keys()):
        facts = current.get(table_id)
        if previous.get(table_id) == facts and table_id not in regenerate:
            continue
        jobs.append(
            {
                "table_id": table_id,
                "fingerprint": (
                    sha256(dumps(facts).encode()).hexdigest()
                    if facts is not None
                    else None
                ),
                "previous_term_ids": previous_rows.get(table_id, {}).get("term_ids")
                or [],
            }
        )
    return jobs


def drifted_bindings(
    before: dict[str, list[dict[str, Any]]],
    after: dict[str, list[dict[str, Any]]],
) -> tuple[set[str], set[str]]:
    """Old bindings whose physical contract or generation context changed."""
    keys, fk_columns = key_dependencies(before, after)
    table_facts = ("schema", "table", "table_type", "description")
    column_facts = ("schema", "table", "column", *_COLUMN_FACTS, "description")

    def changed(kind: str, facts: tuple[str, ...]) -> set[str]:
        live = {row["id"]: row for row in after[kind]}
        return {
            row["id"]
            for row in before.get(kind, ())
            if row["id"] not in live or _changes(row, live[row["id"]], facts)
        }

    return (
        changed("tables", table_facts) | set(keys),
        changed("columns", column_facts) | set(fk_columns),
    )


def _norm(text: Any) -> str | None:
    """A description as compared: blank and missing are the same."""
    if text is None or (isinstance(text, float) and text != text):
        return None
    text = str(text).strip()
    return text or None


def reconcile_descriptions(
    stored: list[dict[str, Any]], source: dict[tuple[str, ...], Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Follow the source's descriptions without overwriting anyone's edit.

    *stored* rows carry ``key`` (the casefolded names *source* is keyed by),
    ``name`` (the names to report), ``id``, ``description``,
    ``description_certified`` and ``source_description``. A description moves
    with the source only while it is uncertified and still what the source last
    said, or empty. Otherwise it is kept, and the change is reported as not
    applied -- as is a description the source dropped, which a refresh never
    clears.

    Returns the row updates to write and the changes to report. Rows whose
    source description is unchanged are left alone, and one that already reads
    what the source now says only records it as the baseline. A description
    present before source descriptions were tracked has no baseline to match,
    so it is kept and the source's text reported, once.
    """
    updates: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    for row in stored:
        if row["key"] not in source:
            continue
        new = _norm(source[row["key"]])
        old = _norm(row["source_description"])
        if new == old:
            continue
        current = _norm(row["description"])
        update: dict[str, Any] = {
            "id": row["id"],
            "source_description": new,
            "previous_source_description": row["source_description"],
        }
        updates.append(update)
        if current == new:
            continue
        untouched = (
            new is not None
            and not row["description_certified"]
            and (current is None or current == old)
        )
        if untouched:
            update["description"] = new
            update["previous_description"] = row["description"]
        changes.append(
            {
                **row["name"],
                "id": row["id"],
                "before": old,
                "after": new,
                "applied": untouched,
            }
        )
    return updates, changes
