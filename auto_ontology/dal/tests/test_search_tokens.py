# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python tests for synonym tokenization and matching.

These tests do not require a database — they exercise the tokenizer and the
Python-side whole-word matcher directly, which is where non-ASCII scripts were
silently dropped before the fix.
"""

from __future__ import annotations

import pytest

pytest.importorskip("sqlalchemy")

from auto_ontology.dal import search  # noqa: E402


# --------------------------------------------------------------------------
# synonym_word_tokens
# --------------------------------------------------------------------------


class TestSynonymWordTokens:
    """Tokens must survive for every script, not just ASCII."""

    def test_ascii_still_works(self) -> None:
        assert search.synonym_word_tokens("business unit") == ["business", "unit"]

    def test_cjk_produces_tokens(self) -> None:
        # CJK characters are word characters — they must not vanish.
        tokens = search.synonym_word_tokens("\u90e8\u95e8")  # 部门 (department)
        assert tokens == ["\u90e8\u95e8"]

    def test_cjk_multiple_words(self) -> None:
        # Space-separated CJK words produce multiple tokens.
        tokens = search.synonym_word_tokens(
            "\u6536\u5165 \u90e8\u95e8"  # 收入 部门 (revenue department)
        )
        assert tokens == ["\u6536\u5165", "\u90e8\u95e8"]

    def test_accented_latin_preserved(self) -> None:
        # é, ü, ñ are word characters, not token boundaries.
        tokens = search.synonym_word_tokens("café")
        assert tokens == ["caf\u00e9"]

    def test_accented_latin_multiple(self) -> None:
        tokens = search.synonym_word_tokens("café résumé")
        assert tokens == ["caf\u00e9", "r\u00e9sum\u00e9"]

    def test_mixed_ascii_and_cjk(self) -> None:
        tokens = search.synonym_word_tokens("revenue \u90e8\u95e8")
        assert tokens == ["revenue", "\u90e8\u95e8"]

    def test_cyrillic_preserved(self) -> None:
        tokens = search.synonym_word_tokens("\u0434\u043e\u0445\u043e\u0434")  # доход
        assert tokens == ["\u0434\u043e\u0445\u043e\u0434"]

    def test_underscore_is_a_separator(self) -> None:
        # Underscore is not a word character for synonym matching.
        assert search.synonym_word_tokens("business_unit") == ["business", "unit"]

    def test_empty_query(self) -> None:
        assert search.synonym_word_tokens("") == []

    def test_only_punctuation(self) -> None:
        assert search.synonym_word_tokens("!!! ???") == []


# --------------------------------------------------------------------------
# synonym_matches_tokens
# --------------------------------------------------------------------------


class TestSynonymMatchesTokens:
    """The Python twin of the Postgres regex must agree on word boundaries."""

    def test_ascii_whole_word(self) -> None:
        assert search.synonym_matches_tokens("Business Unit", ["business"]) is True

    def test_ascii_substring_no_match(self) -> None:
        assert search.synonym_matches_tokens("Business Unit", ["uni"]) is False

    def test_cjk_whole_word(self) -> None:
        # CJK characters are word characters, so a space-delimited CJK
        # token matches as a whole word.
        synonym = chr(0x6536) + chr(0x5165) + chr(32) + chr(0x90E8) + chr(0x95E8)
        token = chr(0x90E8) + chr(0x95E8)
        assert search.synonym_matches_tokens(synonym, [token]) is True

    def test_cjk_substring_no_match(self) -> None:
        # 部 is part of 部门, not a whole word.
        synonym = "\u90e8\u95e8"  # 部门
        assert search.synonym_matches_tokens(synonym, ["\u90e8"]) is False

    def test_accented_latin_whole_word(self) -> None:
        assert search.synonym_matches_tokens("café bar", ["caf\u00e9"]) is True

    def test_accented_latin_not_split_by_accent(self) -> None:
        # cafébar is one word — café must NOT match inside it.
        assert search.synonym_matches_tokens("caf\u00e9bar", ["caf\u00e9"]) is False

    def test_mixed_script_whole_word(self) -> None:
        synonym = "revenue \u90e8\u95e8"  # revenue 部门
        assert search.synonym_matches_tokens(synonym, ["revenue"]) is True
        assert search.synonym_matches_tokens(synonym, ["\u90e8\u95e8"]) is True

    def test_all_tokens_must_match(self) -> None:
        synonym = "Business Unit"
        assert search.synonym_matches_tokens(synonym, ["business", "unit"]) is True
        assert search.synonym_matches_tokens(synonym, ["business", "nonesuch"]) is False

    def test_empty_tokens(self) -> None:
        assert search.synonym_matches_tokens("anything", []) is False
