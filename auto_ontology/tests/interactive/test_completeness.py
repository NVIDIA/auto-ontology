# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression fixtures for issue #983: a formula gap is resolved only by
explicit confirmation of the calculation itself or a binding to an
authoritative definition — not by confirmed operands, units, example values,
or a phrase like "use the standard".

The stub LLM below returns the COMPLETE verdict the issue's replays produced
(2/2 trials), so these tests pin the deterministic guard and the prompt's
resolution standard, not a live model's behaviour.
"""

import time
from typing import Any
from unittest.mock import MagicMock, patch

from auto_ontology.retrieval.interactive.completeness import (
    _COMPLETENESS_PROMPT,
    _COMPLETENESS_PROMPT_KB_ONLY,
    _without_delegated_candidates,
    detect_incomplete_formulas,
    find_delegated_drops,
)
from auto_ontology.retrieval.interactive.coordinator import (
    _format_unresolved_formula_gaps,
    _run_sql_generation,
    apply_user_answer,
)
from auto_ontology.retrieval.interactive.state import InteractiveSessionState


def _llm_returning(response: str) -> MagicMock:
    llm = MagicMock()
    llm.invoke.return_value.content = response
    return llm


_FORMULA_GAP = (
    "solar panel output formula",
    "exact calculation unspecified; user referred to an unnamed standard",
)

_WORKING_QUESTION = "Calculate the solar panel output using the standard formula."


def _detect(
    last_a: str,
    kb: str = "",
    prior: list[tuple[str, str]] | None = None,
    response: str = "COMPLETE",
    last_q: str = "What formula should be used to calculate solar panel output?",
) -> list[tuple[str, str]]:
    return detect_incomplete_formulas(
        _WORKING_QUESTION,
        {"q": last_q, "a": last_a},
        kb,
        list(prior if prior is not None else [_FORMULA_GAP]),
        _llm_returning(response),
    )


_CAPACITY_FACTOR_GAP = ("capacity factor", "exact calculation unspecified")

# An authoritative definition of capacity factor — note it shares no
# significant word with the solar-panel gap's term.
_CAPACITY_FACTOR_KB = (
    "Capacity factor is defined as the actual energy produced divided by "
    "the maximum possible energy over the same period."
)

# The same definition as a formatted KB entry: heading on one line, the
# Definition: line on the next.
_CAPACITY_FACTOR_KB_ENTRY = (
    "- Capacity Factor\n  Definition: actual energy produced / maximum possible energy"
)


# ── Incomplete stays incomplete ─────────────────────────────────────────────


def test_inputs_units_and_unnamed_standard_do_not_resolve_formula_gap() -> None:
    """The solar-panel replay: watts confirmed, 'use the standard' — the
    completeness step said COMPLETE in 2/2 trials and SQL invented a rule."""
    gaps = _detect("Both power inputs are in watts. Use the standard.")
    assert gaps == [_FORMULA_GAP]


def test_declined_operating_period_does_not_resolve_formula_gap() -> None:
    """The user declined to confirm an operating period; no conventional
    constant (8,760 hours) may be treated as confirmed in its place."""
    gaps = _detect("I would rather not confirm an operating period.")
    assert gaps == [_FORMULA_GAP]


def test_refusal_mentioning_a_number_does_not_resolve_formula_gap() -> None:
    """A refusal that names the constant is still a refusal — a bare digit
    in the answer must not count as confirmation of that constant."""
    gaps = _detect("No, I won't confirm 8,760 hours.")
    assert gaps == [_FORMULA_GAP]


def test_dash_used_as_punctuation_is_not_formula_evidence() -> None:
    """A dash between prose words is punctuation, not subtraction."""
    gaps = _detect("Both inputs are in watts - use the standard.")
    assert gaps == [_FORMULA_GAP]


def test_refusal_with_arithmetic_does_not_resolve_formula_gap() -> None:
    """The refusal states the arithmetic it refuses to confirm — an
    operator inside a refusal is not evidence of a calculation."""
    gaps = _detect("No, I won't confirm 24 × 365 hours.")
    assert gaps == [_FORMULA_GAP]


def test_unsure_answer_naming_an_operation_does_not_resolve_formula_gap() -> None:
    """Naming an operation while declining to choose it ("not sure whether
    to divide") states no confirmed calculation."""
    gaps = _detect("I'm not sure whether to divide by the period — use the standard.")
    assert gaps == [_FORMULA_GAP]


def test_cannot_state_the_ratio_does_not_resolve_formula_gap() -> None:
    gaps = _detect("I can't tell you the ratio of those.")
    assert gaps == [_FORMULA_GAP]


def test_affirmative_with_a_refusal_does_not_accept_proposed_formula() -> None:
    """The question proposed a formula and the answer opens with "OK" but
    declines to confirm the period — the declined-operating-period replay:
    nothing was accepted."""
    gaps = _detect(
        "OK, but I'd rather not confirm the period.",
        last_q="Is output = capacity × hours? What operating period should be used?",
    )
    assert gaps == [_FORMULA_GAP]


def test_proposal_for_another_gap_does_not_resolve_this_one() -> None:
    """A "yes" accepts the proposal that was actually made — the
    capacity-factor proposal says nothing about the solar-panel gap."""
    gaps = _detect(
        "Yes, that's right.",
        last_q="Should capacity factor = actual energy / maximum possible energy?",
    )
    assert gaps == [_FORMULA_GAP]


def test_date_range_answer_is_not_formula_evidence() -> None:
    """Dates are operands at best; the slashes in them are not division."""
    gaps = _detect("Data covers 1/1/2023 to 12/31/2023. Use the standard.")
    assert gaps == [_FORMULA_GAP]


def test_around_the_clock_answer_is_not_formula_evidence() -> None:
    """Around-the-clock shorthand (24/7) is a fraction of convenience, not
    a division the user stated as the formula."""
    gaps = _detect("The plant runs 24/7. Use the standard.")
    assert gaps == [_FORMULA_GAP]


def test_year_range_answer_is_not_formula_evidence() -> None:
    """A year range is not a subtraction, and "is 2023" confirms no
    constant."""
    gaps = _detect("Period is 2023 - 2024. Use the standard.")
    assert gaps == [_FORMULA_GAP]


def test_quarter_range_answer_is_not_formula_evidence() -> None:
    gaps = _detect("Report Q1 - Q4. Use the standard.")
    assert gaps == [_FORMULA_GAP]


def test_operand_mentions_are_not_constant_evidence() -> None:
    """Copula and label contexts mention operands or data — they do not
    confirm a constant for the formula."""
    for answer in (
        "It is 2023 data, use the standard.",
        "Count a total of 3 panels.",
        "The data is 15-minute intervals.",
    ):
        assert _detect(answer) == [_FORMULA_GAP]


def test_hedged_constant_does_not_resolve_formula_gap() -> None:
    """A value the user floats while unsure is not a confirmation."""
    gaps = _detect("Maybe 8760 hours, I'm unsure.")
    assert gaps == [_FORMULA_GAP]


def test_negated_delegation_does_not_drop_gap() -> None:
    """A negated delegation ("it's not up to you") delegates nothing."""
    gaps = _detect("It's not up to you — I'll decide the method myself.")
    assert gaps == [_FORMULA_GAP]


def test_hedged_or_deferred_delegation_does_not_drop_gap() -> None:
    """A hedged or deferred delegation settles nothing: "Maybe it's up to
    you; let me check." is not a delegation, and neither is a plain
    deferral after "You decide"."""
    for answer in (
        "Maybe it's up to you; let me check.",
        "You decide, let me check first.",
        "Up to you, I guess.",
    ):
        assert _detect(answer) == [_FORMULA_GAP]


def test_delegation_about_output_columns_does_not_drop_formula_gap() -> None:
    """One shared generic word ("output") does not tie a delegation to the
    formula gap."""
    gaps = _detect(
        "Up to you.",
        last_q="Which output columns should be shown?",
    )
    assert gaps == [_FORMULA_GAP]


def test_one_gaps_formula_does_not_carry_another_gap() -> None:
    """Two gaps drop in one turn; the answer states the solar-panel
    calculation only, so the capacity-factor gap — never mentioned in the
    exchange — is restored."""
    gaps = _detect(
        "Solar panel output = area × irradiance × efficiency.",
        prior=[_FORMULA_GAP, _CAPACITY_FACTOR_GAP],
    )
    assert gaps == [_CAPACITY_FACTOR_GAP]


def test_renamed_gap_is_an_update_not_a_drop() -> None:
    """The verdict renamed the gap; the new wording survives and the old
    term is not restored alongside it as a second gap."""
    gaps = _detect(
        "Both power inputs are in watts.",
        response=("INCOMPLETE: solar output calculation | operation still unspecified"),
    )
    assert gaps == [("solar output calculation", "operation still unspecified")]


def test_partial_drop_without_evidence_restores_the_dropped_gap() -> None:
    other = ("capacity factor", "aggregation level unspecified")
    gaps = _detect(
        "Both power inputs are in watts.",
        prior=[_FORMULA_GAP, other],
        response="INCOMPLETE: capacity factor | aggregation level unspecified",
    )
    assert gaps == [_FORMULA_GAP, other]


def test_wouldnt_refusal_does_not_resolve_formula_gap() -> None:
    """An ordinary contraction is still a negation: "wouldn't" must void
    the constant the answer names, like "won't" does."""
    gaps = _detect("I wouldn't use 8,760 hours.")
    assert gaps == [_FORMULA_GAP]


def test_isnt_refusal_of_arithmetic_does_not_resolve_formula_gap() -> None:
    gaps = _detect("That isn't 24 × 365.")
    assert gaps == [_FORMULA_GAP]


def test_didnt_say_divide_does_not_resolve_formula_gap() -> None:
    gaps = _detect("I didn't say divide.")
    assert gaps == [_FORMULA_GAP]


def test_isnt_up_to_you_is_not_a_delegation() -> None:
    gaps = _detect("It isn't up to you.")
    assert gaps == [_FORMULA_GAP]


def test_curly_apostrophe_refusal_does_not_resolve_formula_gap() -> None:
    """Phone and rich-text input produce the curly apostrophe in "won’t" —
    the reported refusal exactly as typed."""
    gaps = _detect("I won’t confirm 8,760 hours.")
    assert gaps == [_FORMULA_GAP]


def test_surviving_gap_cannot_stand_in_for_a_renamed_drop() -> None:
    """Two prior gaps share domain words; the verdict keeps only the
    efficiency gap. The output-formula gap must not be treated as
    "updated" by a survivor that is the other gap under its own name —
    its drop is unchecked and it is restored."""
    efficiency = ("solar panel efficiency", "efficiency rule unspecified")
    gaps = _detect(
        "Both power inputs are in watts.",
        prior=[_FORMULA_GAP, efficiency],
        response="INCOMPLETE: solar panel efficiency | efficiency rule unspecified",
    )
    assert gaps == [_FORMULA_GAP, efficiency]


def test_use_with_a_year_is_not_constant_evidence() -> None:
    """A 4-digit year after "use" describes the data, not a confirmed
    constant for the formula."""
    gaps = _detect("Use 2023 data with the standard formula.")
    assert gaps == [_FORMULA_GAP]


def test_data_describing_numbers_are_not_constant_evidence() -> None:
    """Counts of years of data or of units describe the operands/data —
    they confirm no constant."""
    for answer in (
        "We have 2 years of data, use the standard.",
        "The plant has 200 units.",
    ):
        assert _detect(answer) == [_FORMULA_GAP]


def test_hedged_operation_does_not_resolve_formula_gap() -> None:
    """A hedged operation word states no chosen calculation — the hedge
    gate applies to the formula path just as it does to constants."""
    for answer in (
        "I'm unsure whether to divide by the period.",
        "Perhaps multiply by hours?",
    ):
        assert _detect(answer) == [_FORMULA_GAP]


def test_single_drop_with_another_gap_open_needs_its_own_evidence() -> None:
    """Two gaps are open; the answer states the capacity factor's formula
    and the verdict wrongly drops only the solar gap. The term tie keys
    off how many gaps were open, not how many dropped, so the solar gap —
    never mentioned in the exchange — is restored."""
    gaps = _detect(
        "Capacity factor = actual energy produced / maximum possible energy.",
        prior=[_FORMULA_GAP, _CAPACITY_FACTOR_GAP],
        response="INCOMPLETE: capacity factor | aggregation level unspecified",
        last_q="How is the capacity factor calculated?",
    )
    assert gaps == [
        _FORMULA_GAP,
        ("capacity factor", "aggregation level unspecified"),
    ]


def test_single_gap_constant_for_another_question_does_not_resolve_gap() -> None:
    """With one gap left, evidence still has to be about that gap: an
    answer of "Use 3 columns." to an output-column question confirms a
    constant for something else, not the solar-panel formula."""
    gaps = _detect(
        "Use 3 columns.",
        last_q="Which output columns should be shown?",
    )
    assert gaps == [_FORMULA_GAP]


def test_targeted_constant_answer_resolves_the_gap_missing_that_part() -> None:
    """The clarification asked only about the part the formula is
    missing — annual operating hours — and the answer supplies it. The
    exchange never names the parent gap's term, but the constant is the
    missing part of that gap, so the COMPLETE verdict stands."""
    gap = ("solar panel output formula", "annual operating hours unspecified")
    gaps = _detect(
        "Use 8,760 hours.",
        prior=[gap],
        last_q="How many hours per year should we use?",
    )
    assert gaps == []


def test_constant_for_another_part_does_not_resolve_the_gap() -> None:
    """The same gap (missing its annual operating hours) is not resolved
    by a constant answering an unrelated output-column question: the
    exchange addresses neither the gap's term nor its missing part."""
    gap = ("solar panel output formula", "annual operating hours unspecified")
    gaps = _detect(
        "Use 3 columns.",
        prior=[gap],
        last_q="Which output columns should be shown?",
    )
    assert gaps == [gap]


def test_missing_part_generic_words_do_not_associate_an_unrelated_answer() -> None:
    """A missing description phrased with question words ("which named
    standard defines it" — the wording the completeness prompt itself
    suggests) or with one of the gap's own term words must not tie an
    unrelated constant answer to the gap through that generic word."""
    for missing, last_q, answer in (
        (
            "which named standard defines it",
            "Which output columns should be shown?",
            "Use 3 columns.",
        ),
        (
            "how output is normalised",
            "Which output columns should be shown?",
            "Use 3 columns.",
        ),
        (
            "which constant to use",
            "How many decimal places should we show?",
            "Use 2 decimal places.",
        ),
        (
            "whether losses are included",
            "Which output columns are shown?",
            "Use 3 columns.",
        ),
        (
            "which constant to use for each panel",
            "How many decimal places for each value?",
            "Use 2 decimal places.",
        ),
        (
            "how output is calculated",
            "How is the capacity factor calculated?",
            "Use 2 decimal places.",
        ),
        (
            "whether losses are included",
            "Which columns should be included?",
            "Use 3 columns.",
        ),
        (
            "which efficiency factor is required",
            "Which columns are required?",
            "Use 3 columns.",
        ),
        (
            "which conversion factor they would apply",
            "Would they want 2 decimals?",
            "Use 2 decimal places.",
        ),
    ):
        gap = ("solar panel output formula", missing)
        gaps = _detect(answer, prior=[gap], last_q=last_q)
        assert gaps == [gap], missing


def test_targeted_constant_does_not_resolve_a_sibling_gap_missing_hours() -> None:
    """Two gaps are both missing an hours-like part. The exchange settles
    "hours" for both descriptions equally and names neither gap's
    distinctive part ("annual" / "period"), so it is ambiguous: neither
    drop stands."""
    hours_gap = ("solar panel output formula", "annual operating hours unspecified")
    period_gap = ("capacity factor", "operating period hours unspecified")
    gaps = _detect(
        "Use 8,760 hours.",
        prior=[hours_gap, period_gap],
        last_q="How many hours per year should we use?",
    )
    assert gaps == [hours_gap, period_gap]


def test_retained_sibling_gap_keeps_ambiguous_missing_part_open() -> None:
    """The same ambiguity, but the verdict drops only the annual-hours
    gap and keeps the operating-period gap. The retained gap still
    shares the "hours" word, so the answer does not distinguish the
    two gaps and the annual-hours drop must not stand either."""
    hours_gap = ("solar panel output formula", "annual operating hours unspecified")
    period_gap = ("capacity factor", "operating period hours unspecified")
    gaps = _detect(
        "Use 8,760 hours.",
        prior=[hours_gap, period_gap],
        response="INCOMPLETE: capacity factor | operating period hours unspecified",
        last_q="How many hours per year should we use?",
    )
    assert gaps == [hours_gap, period_gap]


def test_distinctive_missing_part_resolves_despite_retained_sibling() -> None:
    """The question names the annual-hours gap's distinctive word
    ("annual"), so the exchange does distinguish the two gaps even
    though the operating-period gap is retained: the annual-hours drop
    stands and only the period gap stays open."""
    hours_gap = ("solar panel output formula", "annual operating hours unspecified")
    period_gap = ("capacity factor", "operating period hours unspecified")
    gaps = _detect(
        "Use 8,760 hours.",
        prior=[hours_gap, period_gap],
        response="INCOMPLETE: capacity factor | operating period hours unspecified",
        last_q="How many annual operating hours should we use?",
    )
    assert gaps == [period_gap]


def test_divided_into_intervals_is_not_formula_evidence() -> None:
    """Data binned into intervals is a data description, not a division
    the user stated as the calculation."""
    gaps = _detect("The data is divided into 15-minute intervals.")
    assert gaps == [_FORMULA_GAP]


def test_defined_as_without_operands_is_not_formula_evidence() -> None:
    """A circular "defined as" that names no operand-bearing continuation
    (by/times/plus, an operator) states no calculation."""
    gaps = _detect("Output is defined as the output of the inverter.")
    assert gaps == [_FORMULA_GAP]


def test_delegation_does_not_cover_a_generic_only_term() -> None:
    """A term with no significant words ("total rate") fails closed like
    every other path — a delegation about something else covers nothing."""
    gaps = _detect(
        "You decide the sort order.",
        prior=[("total rate", "exact calculation unspecified")],
        last_q="How should the results be sorted?",
    )
    assert gaps == [("total rate", "exact calculation unspecified")]


def test_deferral_after_ok_does_not_accept_proposed_formula() -> None:
    """A leading "OK" followed by a deferral accepts nothing yet."""
    gaps = _detect(
        "OK, let me check and get back to you.",
        last_q="Should solar panel output = area × irradiance × efficiency?",
    )
    assert gaps == [_FORMULA_GAP]


def test_new_gap_is_added_while_unevidenced_drop_is_restored() -> None:
    gaps = _detect(
        "Both power inputs are in watts.",
        response="INCOMPLETE: efficiency derating | derating rule unspecified",
    )
    assert gaps == [
        _FORMULA_GAP,
        ("efficiency derating", "derating rule unspecified"),
    ]


def test_updated_gap_keeps_its_new_wording() -> None:
    """A gap whose term survives was narrowed, not dropped — no restore, no
    duplicate."""
    gaps = _detect(
        "Both power inputs are in watts.",
        response=(
            "INCOMPLETE: solar panel output formula | "
            "operation still unspecified; only the operating period is missing"
        ),
    )
    assert gaps == [
        (
            "solar panel output formula",
            "operation still unspecified; only the operating period is missing",
        )
    ]


def test_hedged_acceptance_does_not_accept_proposed_formula() -> None:
    """A hedged affirmative ("Yeah, maybe.", "OK, perhaps") accepts
    nothing — the hedge gate applies to the accepted-proposal path just
    as it does to the formula and constant paths."""
    for answer in ("Yeah, maybe.", "OK, perhaps"):
        gaps = _detect(
            answer,
            last_q="Should solar panel output = area × irradiance × efficiency?",
        )
        assert gaps == [_FORMULA_GAP]


def test_retained_unit_data_descriptions_are_not_constant_evidence() -> None:
    """A retained unit word (days/hours/weeks) followed by "of data /
    readings / history / records" still describes the data on hand —
    "90 days of data" confirms no constant, exactly like the year and
    unit-count cases."""
    for answer in (
        "We have 90 days of data, use the standard.",
        "We have 24 hours of readings, use the standard.",
        "We have 2 weeks of history, use the standard.",
        "We have 90 days of records, use the standard.",
    ):
        assert _detect(answer) == [_FORMULA_GAP]


def test_use_with_days_of_data_is_not_constant_evidence() -> None:
    """The data-description fence applies to the "use N" alternative too:
    "Use 90 days of data" describes the data on hand, it confirms no
    constant for the formula. A decimal or grouped number must not slip
    past the fence by backtracking to a prefix ("Use 1.5 years of data",
    "Use 2,000 hours of readings")."""
    for answer in (
        "Use 90 days of data. Use the standard.",
        "Use 24 hours of readings. Use the standard.",
        "Use 2 years of data. Use the standard.",
        "Use 1.5 years of data. Use the standard.",
        "Use 2,000 hours of readings. Use the standard.",
        "Use 90.5 days of data. Use the standard.",
    ):
        assert _detect(answer) == [_FORMULA_GAP]


def test_rejected_constant_does_not_resolve_formula_gap() -> None:
    """A value the user rejects is not confirmed, whichever word the
    rejection uses — "wrong", "incorrect", "nope", "nah", "avoid" and
    "instead of" void numeric evidence like any other negation."""
    for answer in (
        "8,760 hours is wrong.",
        "Incorrect – 8760 hours.",
        "Nope, 8,760 hours.",
        "Nah, 8,760 hours.",
        "Avoid 8,760 hours.",
        "Use the metered hours instead of 8,760 hours.",
    ):
        assert _detect(answer) == [_FORMULA_GAP]


def test_rejected_formula_does_not_resolve_formula_gap() -> None:
    """The rejection words gate the formula path too: a calculation the
    user calls wrong states no confirmed calculation."""
    gaps = _detect("The ratio of output to capacity is wrong.")
    assert gaps == [_FORMULA_GAP]


def test_hedged_constant_wording_does_not_resolve_formula_gap() -> None:
    """More hedge wordings float a value without settling it:
    "probably", "I think", "I guess" and "might"."""
    for answer in (
        "Probably 8,760 hours.",
        "I think 8,760 hours.",
        "I guess 8,760 hours.",
        "Might be 8,760 hours.",
    ):
        assert _detect(answer) == [_FORMULA_GAP]


def test_hedged_formula_wording_does_not_resolve_formula_gap() -> None:
    """The added hedge words gate the formula path too."""
    gaps = _detect("Probably divide by the period.")
    assert gaps == [_FORMULA_GAP]


def test_question_answer_does_not_confirm_constant() -> None:
    """An answer that is itself a question ("Use 8,760 hours?") settles
    nothing — the trailing "?" is a hedge on the constant path."""
    gaps = _detect("Use 8,760 hours?")
    assert gaps == [_FORMULA_GAP]


def test_calculation_question_does_not_resolve_formula_gap() -> None:
    """A question about a candidate calculation asks, it does not confirm
    it — the gap stays until the calculation is separately confirmed,
    even when the question is followed by something that is not an
    answer ("Let me check.", "I'll ask finance.")."""
    for answer in (
        "Should we divide solar panel output by capacity?",
        "Should we divide solar panel output by capacity? Let me check.",
        "Should we divide solar panel output by capacity? I'll ask finance.",
    ):
        assert _detect(answer) == [_FORMULA_GAP]


def test_doubt_phrased_as_a_question_does_not_confirm() -> None:
    """Doubt phrased as a question is still doubt: a value stated and
    then questioned ("Use 8,760 hours. Is that right?") confirms nothing,
    and neither does a calculation followed by "Or should we not?". The
    negation/hedge gates run on the whole answer, and evidence is looked
    for only after the last question mark."""
    for answer in (
        "Use 8,760 hours. Is that right?",
        "Use 8,760 hours. Or is that wrong?",
        "Divide output by capacity. Or should we not?",
        "Divide output by capacity. Maybe? Let me check.",
    ):
        assert _detect(answer) == [_FORMULA_GAP], answer


def test_question_then_separate_confirmation_resolves_gap() -> None:
    """The same question followed by its own answer states the calculation
    in a separate, non-interrogative sentence — that confirms it."""
    gaps = _detect(
        "Should we divide solar panel output by capacity? "
        "Yes, divide output by capacity."
    )
    assert gaps == []


# ── Complete is complete ────────────────────────────────────────────────────


def test_explicit_formula_in_answer_resolves_gap() -> None:
    gaps = _detect("Solar panel output = area \u00d7 irradiance \u00d7 efficiency.")
    assert gaps == []


def test_natural_language_operation_in_answer_resolves_gap() -> None:
    gaps = _detect(
        "Divide the actual energy produced by the nameplate capacity "
        "multiplied by the hours in the period."
    )
    assert gaps == []


def test_explicit_constant_confirmation_resolves_gap() -> None:
    """The user supplying the constant is confirmation — unlike the agent
    assuming 8,760 on its own."""
    gaps = _detect("Use 8,760 hours for the year.")
    assert gaps == []


def test_unit_of_operation_still_confirms_constant() -> None:
    """The data-description fence is narrow: "of operation" is not in
    it, so an operating-period confirmation still resolves the gap."""
    gaps = _detect("Use 24 hours of operation.")
    assert gaps == []


def test_word_minus_number_still_resolves_gap() -> None:
    """Genuine subtraction survives the tightened dash patterns."""
    gaps = _detect("The derating is capacity - 5.")
    assert gaps == []


def test_number_minus_number_still_resolves_gap() -> None:
    gaps = _detect("The adjustment is 10 - 15.")
    assert gaps == []


def test_authoritative_kb_definition_resolves_gap() -> None:
    """The KB definition names the gap's own term and states its
    calculation — that binding resolves the gap."""
    gaps = _detect(
        "Yes, use that definition.",
        kb=_CAPACITY_FACTOR_KB,
        prior=[_CAPACITY_FACTOR_GAP],
    )
    assert gaps == []


def test_multiline_kb_entry_definition_resolves_gap() -> None:
    """A formatted KB entry keeps its heading and its Definition: line
    together, so the entry names the gap's term and states its calculation
    in one check — while an entry for another term still resolves nothing
    for the solar-panel gap."""
    gaps = _detect(
        "Yes, use that definition.",
        kb=_CAPACITY_FACTOR_KB_ENTRY,
        prior=[_CAPACITY_FACTOR_GAP],
    )
    assert gaps == []
    gaps = _detect("Yes, use that definition.", kb=_CAPACITY_FACTOR_KB_ENTRY)
    assert gaps == [_FORMULA_GAP]


def test_unrelated_kb_formula_does_not_resolve_gap() -> None:
    """The grounded KB covers the whole question and never changes between
    turns; a formula for a different term in it must not resolve this gap."""
    gaps = _detect("Yes, use that definition.", kb=_CAPACITY_FACTOR_KB)
    assert gaps == [_FORMULA_GAP]


def test_kb_evidence_for_one_gap_does_not_carry_to_another() -> None:
    """Per-gap evidence: the KB resolves the capacity-factor gap it defines
    and leaves the solar-panel gap, which it never mentions, unresolved."""
    gaps = _detect(
        "Yes, use that definition.",
        kb=_CAPACITY_FACTOR_KB,
        prior=[_CAPACITY_FACTOR_GAP, _FORMULA_GAP],
    )
    assert gaps == [_FORMULA_GAP]


def test_affirmative_answer_accepts_proposed_formula() -> None:
    """The clarify step proposed a concrete formula verbatim and the user
    accepted it — the gap resolves instead of being asked about again."""
    gaps = _detect(
        "Yes, that's right.",
        last_q="Should solar panel output = area × irradiance × efficiency?",
    )
    assert gaps == []


def test_delegated_choice_drops_gap_without_confirming_it() -> None:
    """An explicitly delegated choice is closed as delegated, not re-asked —
    and is distinct from 'use the standard', which delegates nothing."""
    gaps = _detect("You decide which method to use — your call.")
    assert gaps == []


def test_delegation_about_another_topic_does_not_drop_gap() -> None:
    """Delegating the sort order delegates nothing about the formula."""
    gaps = _detect(
        "You decide the sort order.",
        last_q="How should the results be sorted?",
    )
    assert gaps == [_FORMULA_GAP]


def test_delegation_drops_only_the_gap_it_covers() -> None:
    """The exchange was about the formula, so the formula gap is delegated;
    the untouched capacity-factor gap stays open."""
    gaps = _detect(
        "You decide — your call.",
        prior=[_FORMULA_GAP, _CAPACITY_FACTOR_GAP],
    )
    assert gaps == [_CAPACITY_FACTOR_GAP]


def test_delegation_for_one_formula_does_not_delegate_a_sibling() -> None:
    """Two gaps share domain words ("solar panel ..."). The exchange
    delegates the output formula, which it names in full; the efficiency
    gap shares two of its three term words with the exchange but is
    never named, so the delegation must not close it too."""
    efficiency = ("solar panel efficiency", "efficiency rule unspecified")
    turn = {
        "q": "What formula should be used to calculate solar panel output?",
        "a": "You decide — your call.",
    }
    gaps = _detect(
        turn["a"],
        prior=[_FORMULA_GAP, efficiency],
        last_q=turn["q"],
    )
    assert gaps == [efficiency]
    delegated = find_delegated_drops([], [_FORMULA_GAP, efficiency], turn)
    assert delegated == [_FORMULA_GAP]


def test_delegated_candidate_is_recorded_as_delegated_not_confirmed() -> None:
    """ "You decide whether output should be area × efficiency" hands the
    candidate over — the arithmetic inside the delegation is not a
    confirmation, so the gap is recorded as delegated, not dropped as
    confirmed. A decimal inside the candidate ("0.95") must not cut the
    fence short at its point: the clause still ends at its full stop."""
    for answer in (
        "You decide whether solar panel output should be "
        "area \u00d7 irradiance \u00d7 efficiency.",
        "You decide whether to multiply by 0.95.",
        "You decide whether output should be area \u00d7 0.95 \u00d7 irradiance.",
    ):
        delegated = find_delegated_drops(
            [],
            [_FORMULA_GAP],
            {
                "q": "What formula should be used to calculate solar panel output?",
                "a": answer,
            },
        )
        assert delegated == [_FORMULA_GAP], answer


def test_independently_confirmed_part_is_not_delegated() -> None:
    """A delegated constant beside an asserted calculation does not turn
    the gap into a delegation: the asserted part confirms it. The
    delegation comes first here, so a fence that ran past the end of its
    sentence would eat the asserted part and wrongly delegate the gap."""
    delegated = find_delegated_drops(
        [],
        [_FORMULA_GAP],
        {
            "q": "What formula should be used to calculate solar panel output?",
            "a": "You decide whether to use 8,760 hours. Divide output by capacity.",
        },
    )
    assert delegated == []


def test_delegated_candidate_fence_is_fast_on_marker_only_answer() -> None:
    """An answer of nothing but delegation markers has no sentence
    punctuation and no "whether"/"if", so nothing is fenced — but the
    scan must stay linear instead of rescanning the remainder from
    every marker."""
    answer = "You decide " * 4000
    start = time.perf_counter()
    assert _without_delegated_candidates(answer) == answer
    assert time.perf_counter() - start < 2.0


# ── Turn-0 KB scan is not gated by the guard ────────────────────────────────


def test_turn0_kb_scan_still_reports_and_clears_gaps() -> None:
    llm = _llm_returning("INCOMPLETE: derating | rule unspecified")
    gaps = detect_incomplete_formulas(_WORKING_QUESTION, None, "", [], llm)
    assert gaps == [("derating", "rule unspecified")]

    gaps = detect_incomplete_formulas(
        _WORKING_QUESTION, None, "", [], _llm_returning("COMPLETE")
    )
    assert gaps == []


# ── Prompt wording pin: the resolution standard ─────────────────────────────
# Wording pin only — the behavioural pins are the guard tests above.


def test_prompts_wording_pin_resolution_standard() -> None:
    assert "use the standard" in _COMPLETENESS_PROMPT
    assert "does NOT resolve a formula gap" in _COMPLETENESS_PROMPT
    # The prompts use a neutral placeholder, not the literal conventional
    # constant they warn against assuming.
    assert "8,760" not in _COMPLETENESS_PROMPT
    assert "unnamed" in _COMPLETENESS_PROMPT_KB_ONLY


# ── SQL generation sees unresolved gaps ─────────────────────────────────────


def _make_session(**kwargs: Any) -> InteractiveSessionState:
    defaults = dict(
        session_id="s1",
        task_id="t1",
        db_name="alien",
        db_schema="TABLE aliens ...",
        external_kb="[]",
        original_question="test question",
        working_question="test question",
    )
    defaults.update(kwargs)
    return InteractiveSessionState(**defaults)


def test_format_unresolved_formula_gaps_empty_without_gaps() -> None:
    assert _format_unresolved_formula_gaps(_make_session()) == ""


def test_format_unresolved_formula_gaps_names_terms_and_bans_assumed_constants() -> (
    None
):
    sess = _make_session()
    sess.incomplete_formula_terms = [
        ("operating period", "hours per year not confirmed")
    ]
    note = _format_unresolved_formula_gaps(sess)
    assert "operating period" in note
    assert "NOT confirmed" in note
    # Neutral placeholder, not the literal constant being warned against.
    assert "usual hours in a year" in note
    assert "8,760" not in note


# ── Delegated gaps are recorded, and SQL generation hears about them ────────


def test_delegated_gap_is_recorded_on_the_session() -> None:
    """A gap the user delegated leaves the open list but stays on the
    session as delegated — closed, not confirmed."""
    sess = _make_session()
    sess._pending_question = "What formula should be used for solar panel output?"
    sess.incomplete_formula_terms = [_FORMULA_GAP]

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator.merge_clarification",
            return_value="merged question",
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator."
            "detect_incomplete_formulas",
            return_value=[],
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_llm",
            return_value=MagicMock(),
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_fast_llm",
            return_value=MagicMock(),
        ),
    ):
        apply_user_answer(sess, "You decide — your call.")

    assert sess.incomplete_formula_terms == []
    assert sess.delegated_formula_terms == [_FORMULA_GAP]


def test_renamed_reopened_gap_leaves_the_delegated_record() -> None:
    """A gap delegated under its old name is open again under the renamed
    term the completeness step gave it — it must leave the delegated
    record, or SQL generation would treat an open gap as settled by
    delegation."""
    renamed = ("solar output calculation", "operation still unspecified")
    sess = _make_session()
    sess._pending_question = "What formula should be used for solar panel output?"
    sess.incomplete_formula_terms = [renamed]
    sess.delegated_formula_terms = [_FORMULA_GAP]

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator.merge_clarification",
            return_value="merged question",
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator."
            "detect_incomplete_formulas",
            return_value=[renamed],
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_llm",
            return_value=MagicMock(),
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_fast_llm",
            return_value=MagicMock(),
        ),
    ):
        apply_user_answer(sess, "Both inputs are in watts.")

    assert sess.incomplete_formula_terms == [renamed]
    assert sess.delegated_formula_terms == []


def test_delegated_gap_survives_distinct_gap_sharing_domain_words() -> None:
    """The user delegates the output formula while the efficiency gap stays
    open under its exact prior name. Reconciliation identifies only the
    output formula as delegated — the still-open efficiency gap shares
    domain words with it but is a distinct prior gap, so the delegated
    record survives."""
    efficiency = ("solar panel efficiency", "efficiency rule unspecified")
    sess = _make_session()
    sess._pending_question = "What formula should be used for solar panel output?"
    sess.incomplete_formula_terms = [_FORMULA_GAP, efficiency]
    sess.delegated_formula_terms = []

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator.merge_clarification",
            return_value="merged question",
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator."
            "detect_incomplete_formulas",
            return_value=[efficiency],
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_llm",
            return_value=MagicMock(),
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_fast_llm",
            return_value=MagicMock(),
        ),
    ):
        apply_user_answer(sess, "You decide \u2014 your call.")

    assert sess.incomplete_formula_terms == [efficiency]
    assert sess.delegated_formula_terms == [_FORMULA_GAP]


def test_format_unresolved_formula_gaps_lists_delegated_separately() -> None:
    sess = _make_session()
    sess.delegated_formula_terms = [
        ("operating period", "hours per year left to the agent")
    ]
    note = _format_unresolved_formula_gaps(sess)
    assert "## Delegated Formula Gaps" in note
    assert "delegated by the user, NOT confirmed" in note
    assert "operating period" in note
    assert "## Unresolved Formula Gaps" not in note


def test_sql_generation_evidence_carries_delegated_gaps() -> None:
    sess = _make_session(
        data_retriever=MagicMock(),
        semantic_retriever=MagicMock(),
        connectors=[],
    )
    sess._grounded_knowledge_for = sess.working_question
    sess.delegated_formula_terms = [
        ("operating period", "hours per year left to the agent")
    ]

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator.generate_evidence",
            return_value="generated evidence",
        ),
        patch(
            "auto_ontology.retrieval.text_to_sql.main.get_agent_response_with_state",
            return_value={"sql_code": "SELECT 1"},
        ) as mock_generate,
    ):
        sql = _run_sql_generation(sess)

    assert sql == "SELECT 1"
    evidence = mock_generate.call_args.args[0]["evidence"]
    assert "## Delegated Formula Gaps" in evidence
    assert "hours per year left to the agent" in evidence


def test_stuck_answer_leaves_gaps_untouched() -> None:
    """A stuck answer ("I can't answer that") skips the merge/completeness
    step entirely, so open gaps survive exactly as they were."""
    sess = _make_session()
    sess._pending_question = "What formula should be used?"
    sess.incomplete_formula_terms = [_FORMULA_GAP]

    apply_user_answer(sess, "I can't answer that.")

    assert sess.incomplete_formula_terms == [_FORMULA_GAP]
    assert sess.delegated_formula_terms == []
    assert sess.clarify_history == [
        {"q": "What formula should be used?", "a": "I can't answer that."}
    ]


def test_sql_generation_evidence_carries_unresolved_gaps() -> None:
    sess = _make_session(
        data_retriever=MagicMock(),
        semantic_retriever=MagicMock(),
        connectors=[],
    )
    sess._grounded_knowledge_for = sess.working_question
    sess.incomplete_formula_terms = [
        ("operating period", "hours per year not confirmed")
    ]

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator.generate_evidence",
            return_value="generated evidence",
        ),
        patch(
            "auto_ontology.retrieval.text_to_sql.main.get_agent_response_with_state",
            return_value={"sql_code": "SELECT 1"},
        ) as mock_generate,
    ):
        sql = _run_sql_generation(sess)

    assert sql == "SELECT 1"
    evidence = mock_generate.call_args.args[0]["evidence"]
    assert "## Unresolved Formula Gaps" in evidence
    assert "hours per year not confirmed" in evidence
    assert "generated evidence" in evidence
