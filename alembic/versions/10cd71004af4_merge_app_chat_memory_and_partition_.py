# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge app chat memory and partition columns

Revision ID: 10cd71004af4
Revises: 41aa0422bf32, 16e650fb237e
Create Date: 2026-12-16 15:10:58.314056

"""

revision: str = "10cd71004af4"
down_revision: tuple[str, str] = ("41aa0422bf32", "16e650fb237e")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
