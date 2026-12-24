# SPDX-FileCopyrightText: Copyright (c) 2026, xiaochen.zhou
# SPDX-License-Identifier: Apache-2.0

"""Opt-in credentials for live connector tests."""

from dataclasses import dataclass, field
import os


@dataclass(frozen=True)
class LiveConnectorSettings:
    """Read credentials at test time and keep them out of the settings repr."""

    starrocks_uri: str | None = field(
        default_factory=lambda: os.getenv("AUTO_ONTOLOGY_LIVE_STARROCKS_URI"),
        repr=False,
    )
