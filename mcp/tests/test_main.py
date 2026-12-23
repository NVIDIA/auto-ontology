# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The entrypoint turns a configuration error into a message and exit code 2."""

from __future__ import annotations

from pathlib import Path

import pytest
from pytest import MonkeyPatch

from auto_ontology_mcp import __main__ as entrypoint


def test_a_spec_that_is_not_json_exits_with_the_config_error(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    bad = tmp_path / "spec.json"
    bad.write_text("not json", encoding="utf-8")
    monkeypatch.setenv("AUTO_ONTOLOGY_OPENAPI_SPEC", str(bad))

    assert entrypoint.main() == 2
    assert "is not valid JSON" in caplog.text


def test_a_spec_missing_a_curated_route_exits_with_the_config_error(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    trimmed = tmp_path / "spec.json"
    trimmed.write_text('{"openapi": "3.1.0", "paths": {"/x": {}}}', encoding="utf-8")
    monkeypatch.setenv("AUTO_ONTOLOGY_OPENAPI_SPEC", str(trimmed))

    assert entrypoint.main() == 2
    assert "no longer publishes these curated operations" in caplog.text
