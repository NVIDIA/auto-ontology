# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Readback of a source's compiled graph relative to its pre-refresh inventory."""

from typing import Any

_KINDS = ("terms", "column_attributes", "sql_attributes", "relationships")
_OUTCOMES = ("created", "updated", "retained", "removed")


def _ref(kind: str, row: dict[str, Any]) -> dict[str, str]:
    if kind == "relationships":
        return {
            "column_id": row["column_id"],
            "attribute_id": row["column_attribute_id"],
        }
    return {"id": row["id"]}


def build_semantic_report(
    baseline: dict[str, Any], live: dict[str, Any]
) -> dict[str, Any]:
    """Compare the active, source-scoped graph after a complete compiler pass."""
    before = baseline["inventory"]
    table_ids = set(baseline["table_ids"])
    objects: dict[str, dict[str, list]] = {}
    for kind in _KINDS:
        old, new = before.get(kind, {}), live.get(kind, {})
        results: dict[str, list] = {outcome: [] for outcome in _OUTCOMES}
        for key in sorted(old.keys() | new.keys()):
            if key not in old:
                results["created"].append(_ref(kind, new[key]))
            elif key not in new:
                results["removed"].append(_ref(kind, old[key]))
            elif old[key] != new[key]:
                results["updated"].append(_ref(kind, new[key]))
            elif table_ids.intersection(new[key]["table_ids"]):
                results["retained"].append(_ref(kind, new[key]))
        objects[kind] = results

    unresolved = [
        {"kind": kind, "id": object_id, "reason": "incompatible_review"}
        for kind, ids in sorted(baseline["incompatible"].items())
        for object_id in sorted(set(ids))
    ]
    terms = live.get("terms", {})
    covered = {
        table_id
        for term in terms.values()
        if term["generation_status"] != "fallback"
        for table_id in term["table_ids"]
    }
    for table_id in sorted(set(baseline["live_table_ids"]) - covered):
        unresolved.append(
            {"kind": "tables", "id": table_id, "reason": "no_resolved_term"}
        )

    published_sql = {
        (row["term_id"], row["name"]) for row in live.get("sql_attributes", {}).values()
    }
    for attr_id in sorted(set(baseline["retired_sql"])):
        row = before.get("sql_attributes", {}).get(attr_id)
        if (
            row
            and row["term_id"] in terms
            and (row["term_id"], row["name"]) not in published_sql
        ):
            unresolved.append(
                {"kind": "sql_attributes", "id": attr_id, "reason": "no_replacement"}
            )

    linked = {row["column_id"] for row in live.get("relationships", {}).values()}
    for column_id in sorted(set(baseline["retired_edge_columns"])):
        if column_id in live.get("columns", {}) and column_id not in linked:
            unresolved.append(
                {
                    "kind": "relationships",
                    "column_id": column_id,
                    "reason": "no_replacement",
                }
            )

    return {
        "status": "completed",
        "table_ids": sorted(table_ids),
        "objects": objects,
        "unresolved": unresolved,
        "summary": {
            **{
                kind: {outcome: len(refs) for outcome, refs in results.items()}
                for kind, results in objects.items()
            },
            "unresolved": len(unresolved),
        },
    }
