# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.retrieval.conversation import inventory


def test_every_subject_is_listed_when_they_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        inventory, "conversation_inventory", lambda *_, **__: ("Redis", "Argon2")
    )

    text = inventory.inventory_listing("db", 10_000, owner="u1")

    assert text.endswith("Redis, Argon2") and "incomplete" not in text


def test_a_long_list_is_cut_and_says_it_is_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = tuple(f"Subject number {i}" for i in range(2_000))
    monkeypatch.setattr(inventory, "conversation_inventory", lambda *_, **__: names)

    text = inventory.inventory_listing("db", 2_000, owner="u1")

    assert len(text) <= 2_000
    assert "Subject number 0" in text and "Subject number 1999" not in text
    assert "The list is incomplete:" in text and "of 2000 subjects fit" in text
