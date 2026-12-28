# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge the document tables and Slack connector heads

Revision ID: c4b81d9e6f27
Revises: 06a7c84396d4, e2a9c4f7b318
Create Date: 2026-12-28 15:00:00.000000

"""

revision: str = "c4b81d9e6f27"
down_revision: tuple[str, str] = ("06a7c84396d4", "e2a9c4f7b318")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
