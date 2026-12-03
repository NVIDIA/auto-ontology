# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The committed frontend flag registry must match the Python source of truth."""

from __future__ import annotations

from dev_tools import generate_frontend_feature_flags as gen


def test_generated_typescript_registry_is_up_to_date() -> None:
    assert gen.OUTPUT_PATH.read_text() == gen.render(), (
        "frontend/lib/featureFlags.generated.ts is stale; run "
        "`uv run python -m dev_tools.generate_frontend_feature_flags`"
    )
