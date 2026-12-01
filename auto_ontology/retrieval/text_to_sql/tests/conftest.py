# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _skills_off(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Tests that pin the offered tools and the system prompt see no skills."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_SKILLS", "")
    yield
