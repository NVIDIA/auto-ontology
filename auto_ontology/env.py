# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Environment bootstrap shared by all Auto Ontology process entrypoints."""

from __future__ import annotations

import os
from pathlib import Path
import re

from dotenv import load_dotenv

_repo_root = Path(__file__).resolve().parent.parent


def load_env() -> None:
    """Load the repo-root ``.env`` file into the process environment."""
    load_dotenv(_repo_root / ".env")


def parse_connection_strings(raw: str) -> list[str]:
    """Return connection URLs separated by commas, newlines, or both."""
    return [
        connection_string.strip()
        for connection_string in re.split(r"[,\r\n]+", raw)
        if connection_string.strip()
    ]


def configured_connection_strings() -> list[str]:
    """Read the operator-configured connection URLs in declaration order."""
    return parse_connection_strings(os.environ.get("CONNECTION_STRINGS", ""))
