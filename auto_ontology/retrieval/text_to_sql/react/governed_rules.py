# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The governed rules of a question's documentation, repeated where the model looks.

Evidence can be a whole documentation bundle: a long data dictionary followed by
the business rules, metric definitions and question terminology that decide the
answer. This module repeats those three sections verbatim in the system prompt
and names the rules whose words best match the question.

It reads the question and the evidence sent with it, nothing else, so the model
is told nothing the caller did not supply. Evidence without the section markers
yields no block. Used only under :func:`config.tiger_mode_enabled`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

#: Longest block added to the prompt. Past it the sections are left out, never
#: cut: half a rule reads as a whole one. They are still in the evidence.
MAX_BLOCK_CHARS = 24_000
_MAX_RANKED = 8

_SECTIONS = (
    ("business_rules", "BUSINESS RULES"),
    ("metrics", "METRICS"),
    ("question_terminology", "QUESTION TERMINOLOGY"),
)
_MARKER = re.compile(r"<!--\s*([a-z_]+)\.(?:md|ya?ml)\b[^>]*-->", re.I)
_RULE = re.compile(
    r"^##\s+([A-Z]+-\d+)\b[ \t:.-]*([^\n]*)\n(.*?)(?=^##\s|\Z)", re.M | re.S
)
_ITEM = re.compile(r"^([ \t]*)- (?:id|anchor|name):[ \t]*[\"']?([\w.-]+)", re.M)
_LABEL = re.compile(r"^\s*(?:- )?label:[ \t]*[\"']?([^\n\"']+)", re.M)
_QUOTED_TERMS = re.compile(r'^((?:"[^"]+"(?:\s*(?:,|/|or|and)\s*)?)+)(.*)$', re.S)

_STOP = frozenset(
    """a an the of and or to in on for by with from at as is are be was were it
    its this that each every per one row rows show give list how many much what
    which who when where all any no not only same both into over than then them
    they their there these those do does did have has had we our you your me my
    us please need want would like can could include including included days day
    whose while also""".split()
)

_INTRO = (
    "GOVERNED RULES\n"
    "The business rules, metric definitions and question terminology below are "
    "repeated from the evidence given with this question. They are authoritative. "
    "Before you submit, decide which rules and metrics the question triggers, "
    "through a metric name, a defined term or a phrase a rule describes, and "
    "make sure the SQL applies every one of them: its exclusions, its dates, its "
    "version of a record, its formula and its precision."
)


@dataclass(frozen=True)
class Rule:
    """One business rule or metric: its id, its heading and its text as written."""

    id: str
    title: str
    text: str


def split_sections(evidence: str) -> dict[str, str]:
    """The governed sections of *evidence*, keyed by their file name's stem."""
    parts = _MARKER.split(evidence or "")
    wanted = {key for key, _ in _SECTIONS}
    return {
        name.lower(): text.strip()
        for name, text in zip(parts[1::2], parts[2::2])
        if name.lower() in wanted and text.strip()
    }


def parse_rules(sections: dict[str, str]) -> list[Rule]:
    """Every rule, then every metric, in the order the documentation has them."""
    rules = [
        Rule(m[1], m[2].strip(), m[3])
        for m in _RULE.finditer(sections.get("business_rules", ""))
    ]
    metrics = sections.get("metrics", "")
    items = list(_ITEM.finditer(metrics))
    # Deeper items are a metric's own lists, not metrics.
    top = min((len(m[1]) for m in items), default=0)
    items = [m for m in items if len(m[1]) == top]
    ends = [m.start() for m in items[1:]] + [len(metrics)]
    for item, end in zip(items, ends):
        text = metrics[item.start() : end]
        label = _LABEL.search(text)
        rules.append(Rule(item[2], label[1].strip() if label else item[2], text))
    return rules


def _terms(section: str) -> list[tuple[list[str], str]]:
    """Each terminology entry as the phrases it defines and what they mean.

    An entry is a table row whose first cell lists the phrases, or a bullet that
    opens with them, quoted or followed by a colon.
    """
    entries: list[tuple[list[str], str]] = []
    for line in section.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) > 1 and not set(cells[0]) <= set(":- "):
                entries.append((cells[0].split(","), " ".join(cells[1:])))
    for bullet in re.findall(r"^- (.*?)(?=^- |^#|^\s*$|\Z)", section, re.M | re.S):
        if quoted := _QUOTED_TERMS.match(bullet):
            entries.append((re.findall(r'"([^"]+)"', quoted[1]), quoted[2]))
        elif ":" in bullet:
            phrases, meaning = bullet.split(":", 1)
            entries.append((phrases.split(","), meaning))
    return [
        ([p.strip(" `\"'") for p in phrases if p.strip(" `\"'")], meaning)
        for phrases, meaning in entries
    ]


def _words(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z][a-z0-9_]+", text.lower())
        if len(word) > 2 and word not in _STOP
    }


def _mentions(text: str, phrase: str) -> bool:
    return bool(re.search(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", text, re.I))


def rank_rules(
    question: str, sections: dict[str, str], limit: int = _MAX_RANKED
) -> list[Rule]:
    """The *limit* rules that best match *question*, best first.

    A rule named by a term the question uses outranks one that only shares
    words with it. Equal scores keep the documentation's order.
    """
    rules = parse_rules(sections)
    asked = _words(question)
    expanded = set(asked)
    named: set[str] = set()
    for phrases, meaning in _terms(sections.get("question_terminology", "")):
        if any(_mentions(question, phrase) for phrase in phrases):
            expanded |= _words(meaning)
            named |= {rule.id for rule in rules if _mentions(meaning, rule.id)}
    scored = [
        (
            len(expanded & _words(f"{rule.title} {rule.text}"))
            + 3 * len(asked & _words(rule.title))
            + (10 if rule.id in named else 0),
            rule,
        )
        for rule in rules
    ]
    # Sorting is stable, so ties stay in documentation order.
    scored.sort(key=lambda pair: -pair[0])
    return [rule for score, rule in scored[:limit] if score > 0]


def governed_rules_section(question: str, evidence: str | None) -> str:
    """The prompt block for *question*; "" when *evidence* has no governed sections."""
    sections = split_sections(evidence or "")
    if not sections:
        return ""
    parts = [_INTRO]
    ranked = rank_rules(question, sections)
    if ranked:
        parts.append(
            "Likely applicable to this question (check these first, but do not stop "
            "at them):\n" + "\n".join(f"- {rule.id}: {rule.title}" for rule in ranked)
        )
    block = "\n\n".join(
        parts
        + [f"{title}\n{sections[key]}" for key, title in _SECTIONS if key in sections]
    )
    if len(block) <= MAX_BLOCK_CHARS:
        return block
    logger.warning(
        "Governed rules block of %d characters is over the limit; left out", len(block)
    )
    return ""
