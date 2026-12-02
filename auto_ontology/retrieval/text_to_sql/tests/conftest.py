# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from auto_ontology.retrieval.text_to_sql import value_index


@pytest.fixture(autouse=True)
def stored_values(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
    """Stand in for the stored-value search, which reads the database.

    Candidate preparation runs the search on every question, so every test
    that prepares candidates would otherwise open a connection. Empty by
    default; a test that wants matches fills ``exact``, ``similar`` or
    ``words`` with the rows that search would return.
    """
    rows: dict[str, list[dict[str, Any]]] = {"exact": [], "similar": [], "words": []}
    monkeypatch.setattr(
        value_index, "find_column_values_in_text", lambda *_: rows["exact"]
    )
    monkeypatch.setattr(
        value_index, "find_column_values_resembling_text", lambda *_: rows["similar"]
    )
    monkeypatch.setattr(
        value_index, "find_column_values_with_words", lambda *_: rows["words"]
    )
    return rows
