# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Split a free-text description of business rules into one rule per entry.

People write their rules as paragraphs, while the domain summary holds them as
a list, one rule per Term. This module bridges the two in two steps, so the
list can be read before anything is compiled -- a bad split becomes a wrong
Term:

    python -m auto_ontology.semantic.rule_split split --text-file rules.md > rules.json
    # read rules.json; edit, merge or delete entries
    python -m auto_ontology.semantic.rule_split apply \\
        --database-name <database_name> --rules-file rules.json

``apply`` replaces the summary's ``business_rules``; the next semantic
compilation links each rule to its tables and columns.

The compilation can also take the text itself and split it unreviewed:

    python -m auto_ontology.semantic --database-name <database_name> \\
        --rules-text-file rules.md

Each rule is saved with its id, so a later rewording keeps the rule's Term. A
split of the same text could word a rule differently and replace its Term,
with any certified edit on it, so the text's hash is saved with the rules and
an unchanged text is not split again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from auto_ontology.semantic.domain import (
    BusinessRule,
    business_rules_source,
    save_business_rules,
)

logger = logging.getLogger(__name__)

# Below this share of a rule's words found in the source text, the model
# reworded the rule rather than cutting it out, and a reader should check it.
_MIN_SOURCE_WORD_SHARE = 0.8
_WORD_RE = re.compile(r"\w+")

_SYSTEM = (
    "You split a text written by a person about their data into business "
    "rules. A business rule is a statement about how to read, compute, filter "
    "or interpret the data: a definition, a formula, a condition, an exception, "
    "a caveat. Return each rule as one self-contained entry that is "
    "understandable without the others. Keep the author's wording: copy the "
    "sentences that state the rule, and change words only where needed to make "
    "the entry stand alone (for example, replace 'it' with what it refers to). "
    "Keep table and column names exactly as written. Keep an exception or "
    "condition in the same entry as the rule it qualifies. Do not add facts "
    "that are not in the text, and leave out text that states no rule."
)


class _Rules(BaseModel):
    rules: list[str] = Field(
        default_factory=list,
        description="The business rules, one self-contained rule per entry",
    )


def split_rules(text: str) -> list[BusinessRule]:
    """The business rules stated in *text*, in order, one per entry.

    Raises ``RuntimeError`` when the model gives no answer, so that a failed
    split is never mistaken for a text with no rules.
    """
    # Imported here: it reads its API key on import, which the CLI must
    # precede with load_env().
    from auto_ontology.utils.llm_invoke import (
        get_llm_client,
        invoke_with_structured_output,
    )

    if not text.strip():
        return []
    answer = invoke_with_structured_output(
        get_llm_client(temperature=0.0),
        [SystemMessage(content=_SYSTEM), HumanMessage(content=text.strip())],
        _Rules,
    )
    if answer is None:
        raise RuntimeError("the model did not split the text into rules")
    source_words = {w.lower() for w in _WORD_RE.findall(text)}
    rules: list[BusinessRule] = []
    seen: set[str] = set()
    for entry in answer.rules:
        rule_text = " ".join(entry.split())
        if not rule_text or rule_text.lower() in seen:
            continue
        seen.add(rule_text.lower())
        words = [w.lower() for w in _WORD_RE.findall(rule_text)]
        share = sum(w in source_words for w in words) / len(words) if words else 1
        if share < _MIN_SOURCE_WORD_SHARE:
            logger.warning(
                "rule %d is reworded (%.0f%% of its words are in the text); "
                "check it: %s",
                len(rules) + 1,
                share * 100,
                rule_text,
            )
        rules.append(BusinessRule(rule=rule_text))
    return rules


def save_rules_from_text(database_name: str, text: str) -> list[BusinessRule] | None:
    """Split *text* and save its rules as *database_name*'s business rules.

    Returns ``None``, asking no model and keeping the stored rules, when they
    were split from this same text.
    """
    source = hashlib.sha256(text.strip().encode()).hexdigest()
    if business_rules_source(database_name) == source:
        logger.info("Business rules text unchanged; keeping the stored rules")
        return None
    rules = split_rules(text)
    path = save_business_rules(database_name, rules, source_sha256=source)
    logger.info("%d rule(s) split from the text and saved to %s", len(rules), path)
    return rules


def rules_to_json(rules: list[BusinessRule]) -> str:
    """*rules* as the JSON list ``apply`` reads, each with its id."""
    return json.dumps(
        [
            {"id": r.rule_id, **r.model_dump(exclude_defaults=True, exclude={"id"})}
            for r in rules
        ],
        indent=2,
        ensure_ascii=False,
    )


def rules_from_json(text: str) -> list[BusinessRule]:
    """The rules of a JSON list of rule objects or bare rule strings."""
    entries = json.loads(text)
    if not isinstance(entries, list):
        raise ValueError("expected a JSON list of rules")
    return [
        BusinessRule(rule=e) if isinstance(e, str) else BusinessRule.model_validate(e)
        for e in entries
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Split free text into business rules, then save them"
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser(
        "split", help="Print the rules found in a text, as JSON, for review"
    )
    split.add_argument("--text-file", type=Path, required=True)
    apply = commands.add_parser(
        "apply", help="Replace a database's business rules with a reviewed list"
    )
    apply.add_argument(
        "--database-name",
        required=True,
        help="Database name — must match the SQL connector and tabular ingest.",
    )
    apply.add_argument("--rules-file", type=Path, required=True)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )

    if args.command == "split":
        rules = split_rules(args.text_file.read_text())
        print(rules_to_json(rules))
        logger.info("%d rule(s) found; review them, then run apply", len(rules))
        return
    rules = rules_from_json(args.rules_file.read_text())
    path = save_business_rules(args.database_name, rules)
    logger.info(
        "%d rule(s) saved to %s; the next semantic compilation links them",
        len(rules),
        path,
    )


if __name__ == "__main__":
    from auto_ontology.env import load_env

    load_env()
    main()
