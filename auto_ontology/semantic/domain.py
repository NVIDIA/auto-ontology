# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Domain summary and system prompt loading for seed selection."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

_SUMMARY_DIR = Path(".semantic_summaries")
_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class BusinessRule(BaseModel):
    """One business rule, compiled into a Term of its own.

    ``tables`` are ``table`` or ``schema.table``; ``columns`` are
    ``table.column`` or ``schema.table.column``. When both are empty the
    compile asks the model which tables and columns the rule is about.
    """

    id: str | None = None
    name: str | None = None
    rule: str
    tables: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)

    @property
    def rule_id(self) -> str:
        """The stated id, else one derived from the rule text."""
        if self.id and self.id.strip():
            return self.id.strip()
        return hashlib.sha256(self.rule.strip().encode()).hexdigest()[:12]


class DomainSummary(BaseModel):
    """Compact domain context for seed and Term extraction."""

    domains: list[str] = Field(default_factory=list)
    core_entities: list[str] = Field(default_factory=list)
    business_rules: list[BusinessRule] = Field(default_factory=list)

    @field_validator("business_rules", mode="before")
    @classmethod
    def _rule_from_text(cls, value: object) -> object:
        """Accept a bare string for a rule, as summaries before rule Terms wrote."""
        if isinstance(value, list):
            return [{"rule": v} if isinstance(v, str) else v for v in value]
        return value


def load_domain_summary(database_name: str) -> DomainSummary | None:
    path = _SUMMARY_DIR / f"{database_name}.json"
    if not path.exists():
        return None
    try:
        return DomainSummary.model_validate_json(path.read_text())
    except Exception:
        logger.warning("Failed to load domain summary from %s", path)
        return None


def save_business_rules(database_name: str, rules: list[BusinessRule]) -> Path:
    """Replace the business rules of *database_name*'s summary with *rules*.

    The summary's other keys are kept as stored; a database with no summary
    gets one holding only the rules. Each rule is written with its ``id``, so
    a later edit of its wording updates the same Term instead of replacing it.
    """
    path = _SUMMARY_DIR / f"{database_name}.json"
    stored = json.loads(path.read_text()) if path.exists() else {}
    stored["business_rules"] = [
        {"id": rule.rule_id, **rule.model_dump(exclude_defaults=True, exclude={"id"})}
        for rule in rules
    ]
    DomainSummary.model_validate(stored)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stored, indent=2, ensure_ascii=False) + "\n")
    return path


def load_system_prompt() -> str:
    path = _PROMPTS_DIR / "system_prompt.txt"
    if path.exists():
        return path.read_text().strip()
    return (
        "You are compiling a business semantic layer over a relational database. "
        "Use clear, human-readable Term names with spaces between words and precise "
        "business language."
    )
