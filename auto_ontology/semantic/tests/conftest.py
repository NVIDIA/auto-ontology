# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def stored_lookup_values() -> Iterator[MagicMock]:
    """Keep profiling's lookup-value write out of the database.

    Profiling writes them on every run, so every test that profiles a table
    would otherwise open a connection. Tests that care what was written take
    the mock by name.
    """
    with patch("auto_ontology.semantic.visit_enter.store_column_values") as stored:
        yield stored
