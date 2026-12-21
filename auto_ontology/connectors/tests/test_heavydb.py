# SPDX-FileCopyrightText: Copyright (c) 2026 Sai Harsha Vinay Kudikala
# SPDX-License-Identifier: Apache-2.0

"""HeavyDB connection-string parsing."""

from __future__ import annotations

import pytest

from auto_ontology.connectors.heavydb import _parse_connection_string

_BASE = "heavydb://admin:pw@h.example.com:6274/heavyai"


# "+On+" decodes to " On " in the query string, pinning strip/case handling.
@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", "+On+"])
def test_bin_cert_validate_true_values(value: str) -> None:
    kwargs = _parse_connection_string(f"{_BASE}?bin_cert_validate={value}")
    assert kwargs["bin_cert_validate"] is True


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "off"])
def test_bin_cert_validate_false_values(value: str) -> None:
    kwargs = _parse_connection_string(f"{_BASE}?bin_cert_validate={value}")
    assert kwargs["bin_cert_validate"] is False


@pytest.mark.parametrize("value", ["ture", "enabled", "required", "2"])
def test_bin_cert_validate_unrecognised_value_raises(value: str) -> None:
    # An unrecognised value must not silently disable certificate validation.
    with pytest.raises(ValueError, match="bin_cert_validate must be a boolean"):
        _parse_connection_string(f"{_BASE}?bin_cert_validate={value}")


def test_bin_cert_validate_absent_is_not_passed() -> None:
    assert "bin_cert_validate" not in _parse_connection_string(_BASE)


def test_bin_cert_validate_empty_is_treated_as_absent() -> None:
    # parse_qs drops blank values, matching the previous behaviour.
    kwargs = _parse_connection_string(f"{_BASE}?bin_cert_validate=")
    assert "bin_cert_validate" not in kwargs
