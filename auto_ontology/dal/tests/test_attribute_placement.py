# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Guard: readers scope ColumnAttributes by effective placement.

The stored anchor is a merge-key component and can be stale during a
blocked handoff. Only the schema, the placement helper itself and the
import writers may read ``column_attribute.c.table_id`` directly; every
other reader goes through ``attribute_placement`` so a new reader cannot
quietly reintroduce the retired-table classification.
"""

from __future__ import annotations

from pathlib import Path

ALLOWED = {
    "auto_ontology/dal/schema.py",
    "auto_ontology/dal/attribute_placement.py",
    "auto_ontology/dal/model_interchange.py",
}


def test_no_reader_scopes_by_the_stored_anchor() -> None:
    root = Path(__file__).resolve().parents[3]
    offenders = []
    for path in sorted((root / "auto_ontology").rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if "/tests/" in relative or relative in ALLOWED:
            continue
        if "column_attribute.c.table_id" in path.read_text():
            offenders.append(relative)
    assert offenders == []
