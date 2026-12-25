# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from auto_ontology.documents import limits
from auto_ontology.documents.model import FileType, Locator
from auto_ontology.documents.parsers.registry import _PARSERS


def test_a_locator_survives_storage() -> None:
    locator = Locator(slide=2, section_path=("Plan", "Budget"), json_path="$.a")
    assert Locator.from_json(locator.to_json()) == locator


def test_an_unset_field_is_not_stored() -> None:
    assert Locator(page=3).to_json() == {"page": 3}


def test_every_file_type_has_a_parser() -> None:
    assert set(_PARSERS) == set(FileType)


def test_a_limit_is_read_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("DOCUMENTS_MAX_CHUNKS", "7")
    assert limits.max_chunks() == 7
