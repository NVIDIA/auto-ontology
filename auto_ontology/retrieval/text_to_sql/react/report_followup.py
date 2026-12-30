# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Continue a known two-measure report without giving a row count to the amount.

Rebuild the additive plan from the current catalog and compare it to the
completed turn. Never run stored SQL. A request for detail rows is not a regroup.
"""

from __future__ import annotations

import hashlib
import re

from auto_ontology.retrieval.text_to_sql.react.preserved_sum import (
    count_extension,
    previous_sum,
)

_W = r"[A-Za-z][A-Za-z0-9_-]*"
_REGROUP = re.compile(
    r"\s*(?:(?:now|please)\s+)?(?:re)?group\s+"
    r"(?:the\s+same\s+(?:two\s+)?|these\s+(?:two\s+)?|those\s+(?:two\s+)?)measures\s+by\s+"
    rf"(?:the\s+)?(?P<role>{_W}(?:\s+{_W}){{0,3}}?)(?:\s+instead)?\s*[.!]?\s*"
    rf"(?:return\s+(?:the\s+)?(?P<group_output>{_W}(?:\s+{_W}){{0,3}}),\s*(?P<sum_output>{_W}(?:\s+{_W}){{0,3}}),?"
    rf"\s+and\s+(?P<count_output>{_W}(?:\s+{_W}){{0,3}})\s*[.!]?)?\s*",
    re.I,
)
_CONTRAST = re.compile(
    r"\b(?:not|unless|except|excluding|unlike|instead|rather|either|or|and|versus|sometimes|fallback|if|when)\b",
    re.I,
)


_MODIFIER = re.compile(
    r"\b(?:only|except|excluding|including|after|before|since|without|where|having|with|for|per|limit|top|first|last|not|rather|instead)\b",
    re.I,
)


def _regroup(question: str) -> re.Match[str] | None:
    m = _REGROUP.fullmatch(question)
    if not m or any(_MODIFIER.search(x) for x in m.groups() if x):
        return None
    return m


def _signature(sql: str) -> str:
    return hashlib.sha256(sql.strip().removesuffix(";").strip().encode()).hexdigest()


def historical_binding(
    question: str, history: list[dict], database: str | None, dialect: str | None
) -> dict[str, str] | None:
    if direct := previous_sum(question, history, database, dialect):
        return direct
    regroup = _regroup(question)
    if not regroup or not database or len(history) < 2:
        return None
    last = history[-1]
    sql = last.get("sql_code") or ""
    if last.get("target_db") != database or not 0 < len(sql) < 6000:
        return None
    binding = previous_sum(last.get("question") or "", history[:-1], database, dialect)
    if not binding:
        return None
    return {
        **binding,
        "report_signature": _signature(sql),
        **{k: (v or "").casefold() for k, v in regroup.groupdict().items()},
    }


def _words(*text: str) -> set[str]:
    return {
        w.removesuffix("s") for t in text for w in re.findall("[a-z0-9]+", t.casefold())
    }


def _group_column(request: str, cols: list[dict]) -> dict | None:
    def tokens(s: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", s.casefold())

    role = tokens(request)
    if not role:
        return None
    visible = [c for c in cols if not c.get("is_not_useful")]
    exact = [c for c in visible if c["name"].casefold() == request]
    if len(exact) == 1:
        return exact[0]

    def identifies(col: dict) -> bool:
        description = col.get("own_description") or ""
        if _CONTRAST.search(description):
            return False
        if tokens(col["name"]) in (role, [*role, "id"], [*role, "key"]):
            return True
        # Match a label or a description *of* the grouping entity, not a
        # count, timestamp or other field that merely mentions that entity.
        label = tokens(description)
        if label[:1] in (["the"], ["a"], ["an"]):
            label = label[1:]
        if label in (role, [*role, "id"], [*role, "key"]):
            return True
        if len(role) < 2 or label[:1] != role[-1:] or len(label) < 2:
            return False
        modifier = role[:-1]
        qualifier = label[1:]
        if not qualifier[0].endswith("ing"):
            return False
        return qualifier[1:] == modifier or (
            qualifier[: len(modifier)] == modifier
            and qualifier[len(modifier) : len(modifier) + 1]
            in ([], ["the"], ["a"], ["an"])
        )

    matches = [col for col in visible if identifies(col)]
    return matches[0] if len(matches) == 1 else None


def continue_report(
    b: dict[str, str], parent: dict, child: dict, edges: list[dict], dialect: str
) -> tuple[str | None, str | None]:
    """Return SQL built from the current catalog or a question about an ambiguous role."""
    original = count_extension(b, parent, child, edges, dialect)
    if not b.get("report_signature"):
        return original, None
    if not original or _signature(original) != b["report_signature"]:
        return None, None
    group = _group_column(b["role"], parent["columns"])
    if not group or group["name"].casefold() in {
        b["measure"].casefold(),
        b["sum_alias"].casefold(),
    }:
        return (
            None,
            f"I can keep the total and count, but I can't identify one grouping column for {b['role']} on {parent['name']}. Which column should I use?",
        )
    # An optional restatement must preserve all three outputs. A new measure,
    # different field list, ranking or filter belongs to ordinary chat.
    if b.get("group_output") and not (
        _words(b["group_output"]) <= _words(b["role"], group["name"], "id key")
        and _words(b["sum_output"])
        <= _words(parent["name"], b["measure"], b["sum_alias"], "total sum")
        and bool(_words(b["count_output"]) & {"count", "number"})
        and _words(b["count_output"])
        <= _words(child["name"], b["detail_phrase"], "count number")
    ):
        return None, None
    new = {
        **b,
        "group": group["name"],
        "group_alias": group["name"],
        "label": "",
        "grain": "",
    }
    return count_extension(new, parent, child, edges, dialect), None
