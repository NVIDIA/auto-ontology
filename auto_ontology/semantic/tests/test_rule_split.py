# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from auto_ontology.semantic import domain
from auto_ontology.semantic import rule_split as rs
from auto_ontology.semantic.domain import BusinessRule, load_domain_summary
from auto_ontology.utils import llm_invoke

TEXT = (
    "Paid users wait in the paid queue. A paid queue in a zone means paid seats "
    "desired went up while hosts stayed flat, not that the zone ran out of "
    "capacity. Free users are served after paid ones."
)


def _llm(monkeypatch: pytest.MonkeyPatch, answer: object) -> MagicMock:
    mock = MagicMock(return_value=answer)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_: object())
    monkeypatch.setattr(llm_invoke, "invoke_with_structured_output", mock)
    return mock


@pytest.fixture
def summaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(domain, "_SUMMARY_DIR", tmp_path)
    return tmp_path


def test_the_text_is_split_into_rules_in_order_with_stable_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _llm(
        monkeypatch,
        rs._Rules(
            rules=[
                "A paid queue in a zone means paid seats desired went up while "
                "hosts stayed flat,\n not that the zone ran out of capacity.",
                "",
                "Free users are served after paid ones.",
                "free users are served after paid ones.",
            ]
        ),
    )

    rules = rs.split_rules(TEXT)

    assert llm.call_args.args[1][1].content == TEXT
    assert [r.rule for r in rules] == [
        "A paid queue in a zone means paid seats desired went up while hosts "
        "stayed flat, not that the zone ran out of capacity.",
        "Free users are served after paid ones.",
    ]
    assert [r.rule_id for r in rules] == [
        BusinessRule(rule=r.rule).rule_id for r in rules
    ]


def test_an_empty_text_asks_no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _llm(monkeypatch, None)

    assert rs.split_rules("  \n") == []
    llm.assert_not_called()


def test_a_failed_split_is_an_error_not_an_empty_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _llm(monkeypatch, None)

    with pytest.raises(RuntimeError):
        rs.split_rules(TEXT)


def test_a_reworded_rule_is_flagged_for_review(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _llm(
        monkeypatch,
        rs._Rules(rules=["Premium subscribers get priority over complimentary ones."]),
    )

    with caplog.at_level(logging.WARNING, logger=rs.__name__):
        rules = rs.split_rules(TEXT)

    assert len(rules) == 1
    assert "rule 1 is reworded" in caplog.text


def test_saving_rules_keeps_the_rest_of_the_summary(summaries: Path) -> None:
    (summaries / "db.json").write_text(
        json.dumps({"domains": ["gaming"], "business_rules": ["old rule"]})
    )

    rs.save_business_rules(
        "db", [BusinessRule(rule="New rule."), BusinessRule(id="r2", rule="Other.")]
    )

    stored = json.loads((summaries / "db.json").read_text())
    assert stored["domains"] == ["gaming"]
    assert stored["business_rules"] == [
        {"id": BusinessRule(rule="New rule.").rule_id, "rule": "New rule."},
        {"id": "r2", "rule": "Other."},
    ]
    summary = load_domain_summary("db")
    assert summary is not None
    assert [r.rule for r in summary.business_rules] == ["New rule.", "Other."]


def test_saving_rules_creates_a_missing_summary(summaries: Path) -> None:
    rs.save_business_rules("new", [BusinessRule(rule="x")])

    summary = load_domain_summary("new")
    assert summary is not None and summary.business_rules[0].rule == "x"


def test_a_text_is_split_into_the_summary_once(
    monkeypatch: pytest.MonkeyPatch, summaries: Path
) -> None:
    llm = _llm(monkeypatch, rs._Rules(rules=["Free users are served after paid ones."]))

    saved = rs.save_rules_from_text("db", TEXT)
    again = rs.save_rules_from_text("db", TEXT + "\n")

    assert saved is not None and [r.rule for r in saved] == [
        "Free users are served after paid ones."
    ]
    assert again is None
    assert llm.call_count == 1
    summary = load_domain_summary("db")
    assert summary is not None
    assert [r.rule for r in summary.business_rules] == [
        "Free users are served after paid ones."
    ]


def test_a_changed_text_or_a_reviewed_list_resplits(
    monkeypatch: pytest.MonkeyPatch, summaries: Path
) -> None:
    llm = _llm(monkeypatch, rs._Rules(rules=["Free users are served after paid ones."]))

    rs.save_rules_from_text("db", TEXT)
    rs.save_rules_from_text("db", TEXT + " Paid users go first.")
    rs.save_business_rules("db", [BusinessRule(rule="Reviewed.")])
    rs.save_rules_from_text("db", TEXT)

    assert llm.call_count == 3


def test_compile_splits_the_rules_text_before_compiling(
    monkeypatch: pytest.MonkeyPatch, summaries: Path, tmp_path: Path
) -> None:
    from auto_ontology.semantic import __main__ as cli
    from auto_ontology.semantic import compile as semantic_compile
    from auto_ontology.vdb import postgres

    _llm(monkeypatch, rs._Rules(rules=["Free users are served after paid ones."]))
    compiled: list[list[str]] = []
    monkeypatch.setattr(
        semantic_compile,
        "run_semantic_compilation",
        lambda db: compiled.append(
            [r.rule for r in load_domain_summary(db).business_rules]  # type: ignore[union-attr]
        ),
    )
    monkeypatch.setattr(postgres, "dispose_engine", lambda: None)
    text_file = tmp_path / "rules.md"
    text_file.write_text(TEXT)

    cli.main(["--database-name", "db", "--rules-text-file", str(text_file)])

    assert compiled == [["Free users are served after paid ones."]]


def test_a_reviewed_list_reads_back_objects_and_bare_strings() -> None:
    rules = [BusinessRule(rule="A."), BusinessRule(id="b", rule="B.", tables=["t"])]

    entries = json.loads(rs.rules_to_json(rules))
    entries.append("C.")
    read = rs.rules_from_json(json.dumps(entries))

    assert [(r.rule_id, r.rule, r.tables) for r in read] == [
        (rules[0].rule_id, "A.", []),
        ("b", "B.", ["t"]),
        (BusinessRule(rule="C.").rule_id, "C.", []),
    ]
    with pytest.raises(ValueError):
        rs.rules_from_json('{"rule": "x"}')


def test_split_prints_for_review_and_apply_saves(
    monkeypatch: pytest.MonkeyPatch,
    summaries: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _llm(monkeypatch, rs._Rules(rules=["Free users are served after paid ones."]))
    text_file = tmp_path / "rules.md"
    text_file.write_text(TEXT)

    rs.main(["split", "--text-file", str(text_file)])

    printed = capsys.readouterr().out
    assert load_domain_summary("db") is None
    rules_file = tmp_path / "rules.json"
    rules_file.write_text(printed)

    rs.main(["apply", "--database-name", "db", "--rules-file", str(rules_file)])

    summary = load_domain_summary("db")
    assert summary is not None
    assert [r.rule for r in summary.business_rules] == [
        "Free users are served after paid ones."
    ]
