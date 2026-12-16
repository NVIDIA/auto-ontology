# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge conversation upload origin and digest

Revision ID: 41aa0422bf32
Revises: 562c6f1781fa, b3d1e5f7a902
Create Date: 2026-12-16 14:16:58.624453

"""

revision: str = "41aa0422bf32"
down_revision: tuple[str, str] = ("562c6f1781fa", "b3d1e5f7a902")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
