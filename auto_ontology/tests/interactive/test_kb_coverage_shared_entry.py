# SPDX-FileCopyrightText: Copyright (c) 2026, dante01yoon.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.retrieval.interactive import kb_coverage

_ENTRY = "Content Volume Level Classification"
_FORMATTED_KB = (
    f"- {_ENTRY}\n"
    "  Definition: More than 500 is High, 200 to 500 is Medium, otherwise Low."
)
_TERMS = ["size categories", "size cutoffs"]


@pytest.mark.parametrize("order", [_TERMS, _TERMS[::-1]], ids=["forward", "reversed"])
def test_terms_sharing_one_kb_entry_are_all_covered(
    monkeypatch: pytest.MonkeyPatch, order: list[str]
) -> None:
    response = "\n".join(f"{term}: YES ;; {_ENTRY}" for term in order)
    monkeypatch.setattr(kb_coverage, "safe_invoke_text_nr", lambda _prompt: response)

    covered, text, origins = kb_coverage._filter_covered_by_external_knowledge(
        _TERMS, _FORMATTED_KB
    )

    assert covered == set(_TERMS)
    assert text.count(_ENTRY) == 1
    assert set(origins[_ENTRY.lower()]) == set(_TERMS)


def test_term_matching_an_already_injected_child_entry_is_covered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = "Content Volume Level Classification"
    child = "High Volume Show"
    child_text = f"- {child}\n  Definition: A show classified as High."
    formatted_kb = (
        f"- {parent}\n"
        "  Definition: More than 500 is High, 200 to 500 is Medium, otherwise Low.\n"
        f"{child_text}"
    )
    response = f"size categories: YES ;; {parent}\nbig shows: YES ;; {child}"
    monkeypatch.setattr(kb_coverage, "safe_invoke_text_nr", lambda _prompt: response)

    covered, text, _origins = kb_coverage._filter_covered_by_external_knowledge(
        ["size categories", "big shows"],
        formatted_kb,
        children_map={parent: [child_text]},
    )

    assert covered == {"size categories", "big shows"}
    assert text.count(child) == 1
