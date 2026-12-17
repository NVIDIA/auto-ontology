# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import re

from auto_ontology.utils.llm_invoke import safe_invoke_text

logger = logging.getLogger(__name__)

_COMPLETENESS_PROMPT = """\
You are managing a list of formulas and conditions that are still incompletely specified \
for SQL generation purposes.

Working question (for context on what SQL operations are needed):
{working_question}

Previously flagged gaps (may be empty):
{prior_gaps}

User's answer to the last clarification question:
Q: {last_q}
A: {last_a}

Relevant external knowledge (may contain partial or ambiguous definitions):
{relevant_knowledge}

Your task — produce a FRESH updated list:
1. DROP any prior gap that is now fully resolved (exact operators and constants given for every part of it, all column names considered resolved). \
   A formula gap counts as resolved ONLY when:
   - the user's answer states the calculation itself — the exact operation, operators and constants — or explicitly accepts a concrete formula that was proposed to them verbatim, or
   - the relevant knowledge binds the term to an authoritative definition that itself states the exact calculation.
   Confirming the operands, their units, or example values does NOT resolve a formula gap, and neither does a phrase like \
   "use the standard" / "the usual formula": the standard is not named and its rule is not stated, so KEEP the gap and narrow \
   its description to the part that is still missing (the operation, a constant, or which named standard defines it).
   If the user declines to confirm, or cannot confirm, part of a formula (e.g. an operating period), the gap STAYS: never treat a \
   conventional constant (e.g. the usual number of hours in a year) as confirmed in its place.
   If the user explicitly delegates the choice to you ("you decide", "up to you", "your call"), the gap is delegated rather than \
   confirmed: DROP it, and do not treat the delegated choice as a confirmed rule elsewhere.
2. UPDATE a prior gap if the user's answer, relevant knowledge, or the working question provides \
    information which requires a change in the gap's description (e.g, narrowing the gap in light \
    of additional information).
2. KEEP any prior gap that the answer did not fully resolve and does not require an update.
4. ADD any new gap introduced by the answer or the external knowledge that would \
   prevent writing correct SQL — for example:
   - A formula whose exact operators, constants, or column combinations are still unknown
   - A threshold or classification condition expressed vaguely or in natural language \
     with no mapping to a specific column value
   - A KB condition or user answer using hedged language (e.g. "typically", "often",\
    "approximately", "things like") or referencing an undefined sub-condition
   - A composite formula whose aggregation semantics are unspecified — i.e. the formula \
     combines multiple columns non-linearly and it is unclear at which level it should \
     be evaluated before grouping
   - A natural language formula description that does not map to a unique equation — \
     e.g. "adjusted by X", "modified with Y", "compensated for Z" where different \
     placements of the adjustment (inside a fraction vs. outside, numerator vs. denominator) \
     produce different values; include the user's exact phrase in the description

Keep every surviving prior gap's term wording EXACTLY as given — only its description may change. \
Renaming a term makes it look like a different gap.
 
Do NOT flag:
- Business context or motivation that does not affect SQL structure
- Terms fully defined by an explicit formula in the answer or KB — an explicit formula states the calculation itself; \
  confirmed operands, units, example values, or a reference to an unnamed standard ("use the standard") are not a formula
- Minor stylistic ambiguities a SQL generator can resolve on its own (e.g. sign \
  handling, boundary operators)
- The kind of item the question is about when the external knowledge gives it no \
  rule: the items that have the values the question uses are those items

Output one line per remaining gap, ordered from most to least critical for SQL correctness, \
by considering the working question (e.g. a missing core formula blocks SQL entirely; a missing \
secondary threshold is lower priority):
  INCOMPLETE: <term> | <what is still missing>

If no gaps remain, output:
  COMPLETE"""

_COMPLETENESS_PROMPT_KB_ONLY = """\
You are scanning for formulas or conditions that are missing or ambiguously defined \
and would prevent writing correct SQL.

Working question (for context on what SQL operations are needed):
{working_question}

Relevant external knowledge:
{relevant_knowledge}

Identify gaps in either of the following categories:
1. Terms in the external knowledge that are ambiguously defined:
   - Expressed with hedged language ("typically", "often", "approximately", "things like")
   - Reference sub-conditions not mapped to specific column values
   - Use natural language that does not map to a unique equation
2. Terms the working question asks to CALCULATE using a specific formula, where no \
   formula exists in the external knowledge — flag only if a SQL generator \
   would have to invent the computation. Standard aggregations (SUM, AVG, COUNT) do NOT count.

A gap is only significant if it would prevent writing correct SQL.

A term the question or knowledge refers to only as "the standard", "the usual", or a similar unnamed \
rule — with no named source and no exact calculation stated anywhere — IS a gap: the calculation is \
unspecified even when its operands and units are known.

Do NOT flag:
- Terms fully defined with exact operators and all relevant column names — including a term bound to \
  an authoritative definition in the knowledge that itself states the exact calculation.
- Business context that does not affect SQL structure
- Minor ambiguities a SQL generator can resolve on its own
- The kind of item the question is about when the external knowledge gives it no \
  rule: the items that have the values the question uses are those items

Output one line per gap found, ordered from most to least critical:
  INCOMPLETE: <term> | <what is still missing>

If everything is clearly defined for SQL generation, output:
  COMPLETE"""


# ── Resolution evidence ─────────────────────────────────────────────────────
# A formula gap may only be dropped when the calculation itself was confirmed
# or authoritatively defined. The completeness LLM has repeatedly returned
# COMPLETE for answers that merely confirm operands/units or refer to an
# unnamed standard ("use the standard"), so each drop is gated on deterministic
# evidence instead of trusting the verdict alone. Evidence is evaluated per
# dropped gap: the knowledge-base text counts only when the part stating a
# calculation also mentions the gap's term (the grounded KB covers the whole
# question and never changes between turns, so an unrelated formula in it must
# not resolve anything), and a delegation counts only for the gap the
# delegated exchange was about. Every answer-derived path — a stated
# calculation, an affirmed constant, an accepted proposal, a delegation —
# fails closed on negation: a refusal that happens to contain an operator, a
# number or an "up to you" confirms and delegates nothing.

# Strong evidence: the text states a calculation — an equation, an arithmetic
# operator applied to operands, or an operation described in words. Operators
# are kept tight so prose punctuation, dates and ranges do not slip through:
# a dash counts only next to a number or word operand ("capacity - 5",
# "10 - 15", not "in watts - use the standard"), and not when either side is
# a 4-digit year, so "2023 - 2024" and "Q1 - Q4" stay ranges, not arithmetic;
# "/" counts only with surrounding spaces ("energy / capacity",
# "actual / maximum") or spaced after a digit, never unspaced, so dates
# ("1/1/2023") and fractions of convenience ("24/7") do not count; and "="
# only as a spaced equation (not inside a URL or a key=value token). Two
# word forms are fenced off for the same reason: "divided into" describes
# data being binned, not a division, and "defined as" counts only with an
# operand-bearing continuation (by/times/plus) — a circular "defined as the
# output of the inverter" states no calculation.
_STRONG_FORMULA_EVIDENCE = re.compile(
    r"\s=\s"
    r"|\d\s*[+*×÷]\s*[\w(]"
    r"|\d\s+/\s+[\w(]"
    r"|(?<![\d.])\d{1,3}(?:[.,]\d+)?(?:\s+-\s*|\s*-\s+)(?!\d{4}\b)[\d(]"
    r"|[a-zA-Z_)]\s+-\s*(?!\d{4}\b)\d"
    r"|[a-zA-Z_)]\s*-\s+(?!\d{4}\b)\d"
    r"|[\w)]\s*[+*×÷]\s*[\w(]"
    r"|\w\s+/\s+\w"
    r"|\b(?:multiply|multiplied|subtract|subtracted)\b"
    r"|\bdivide(?:d)?\b(?!\s+into\b)"
    r"|\b(?:sum|average|ratio|product)\s+of\b"
    r"|\bdefined\s+as\b[^.]*\b(?:by|times|plus)\b",
    re.IGNORECASE,
)

# A numeric constant counts as confirmed only in an affirming context — the
# user supplying the value ("use N", "N hours", "= N", "the cutoff is > 3").
# A bare digit is not evidence: it appears in refusals, years and prose
# alike, and neither are loose copula or label contexts ("it is 2023 data",
# "a total of 3 panels", "data is 15-minute intervals", "period: 2024") —
# those mention operands or data, they do not confirm a constant. Numbers
# that describe the data are excluded the same way: a 4-digit year after
# "use" ("use 2023 data") is a data selection, and years/months/units after
# a number ("2 years of data", "200 units") are operand descriptions, so
# they are absent from the unit words below (hours/days/weeks stay: "8,760
# hours" is how an operating period is actually confirmed) — but even a
# retained unit word describes the data on hand when it is followed by
# "of data / readings / history / records" ("90 days of data", "24 hours
# of readings"), so that phrase is fenced off by a lookahead — on the unit
# alternative AND on the "use N" alternative ("Use 90 days of data" is a
# data description, not a confirmed constant). The "use N" fence also covers
# months and years ("Use 2 years of data"): the unit alternative never
# matched those, so without the fence "use N" would let them through. The
# (?![\d,.]*\d) after the number matters: without it the match backtracks
# to a prefix ("Use 1." of "Use 1.5 years of data", "Use 2," of "Use 2,000
# hours of readings") and slips past the lookahead. A refusal
# that mentions the number ("No, I won't confirm N hours") is the reported
# failure in numeric form, so any negation — or a hedge ("maybe", "not
# sure") — in the answer voids numeric evidence altogether (see
# _answer_constant_evidence).
_AFFIRMED_CONSTANT = re.compile(
    r"\buse\s+(?:the\s+)?(?!\d{4}\b)[\d][\d,.]*(?![\d,.]*\d)"
    r"(?!\s+(?:days?|hours?|hrs?|weeks?|months?|years?)\s+of\s+(?:data|readings|history|records)\b)"
    r"|=\s*[\d][\d,.]*"
    r"|\b[\d][\d,.]*\s*(?:hours?|hrs?|days?|weeks?)\b"
    r"(?!\s+of\s+(?:data|readings|history|records)\b)"
    r"|\b[\d][\d,.]*\s*(?:percent|%)"
    r"|[<>]=?\s*[\d][\d,.]*"
    r"|^\W*[\d][\d,.]*\W*$",
    re.IGNORECASE,
)

# Any "n't" contraction is a negation, not just the common few: "wouldn't",
# "isn't" and "didn't" void evidence exactly like "won't" does. The
# apostrophe may be straight or curly (’) — phone and rich-text input
# produce the curly form. An apostrophe is required for arbitrary stems so
# plain words ending in -nt ("want", "went", "sent") never match; the
# apostrophe-less spellings ("cant", "wont", "didnt") are covered for known
# contraction stems only. An outright rejection of a stated value or
# calculation voids evidence the same way: "8,760 hours is wrong",
# "Incorrect – 8760 hours", "Nope, 8,760 hours" and "use the metered
# hours instead of 8,760 hours" reject the number they name, so wrong /
# incorrect / nope / nah / avoid / instead of are negation too.
_NEGATION = re.compile(
    r"\b(?:not|no|never)\b"
    r"|\b\w+n['’]t\b"
    r"|\b(?:ca|wo|do|did|does|is|are|was|were|would|could|should|has|have|had|must)n['’]?t\b"
    r"|\bcannot\b"
    r"|\brather\s+not\b"
    r"|\bdeclin\w*\b"
    r"|\brefus\w*\b"
    r"|\bwrong\b"
    r"|\bincorrect\b"
    r"|\bnope\b"
    r"|\bnah\b"
    r"|\bavoid\w*\b"
    r"|\binstead\s+of\b",
    re.IGNORECASE,
)

# A hedge is not a confirmation either: "maybe 8760, I'm unsure" floats a
# value without settling it. Hedges block the constant path alongside
# negation (see _answer_constant_evidence). The first-person hedges
# ("probably", "I think", "I guess", "might") float a value the same
# way — "Probably 8,760 hours" settles nothing.
_HEDGE = re.compile(
    r"\bmaybe\b"
    r"|\bperhaps\b"
    r"|\bunsure\b"
    r"|\bnot\s+(?:sure|certain)\b"
    r"|\bprobably\b"
    r"|\bi\s+think\b"
    r"|\bi\s+guess\b"
    r"|\bmight\b",
    re.IGNORECASE,
)

# An affirmative reply to the question just asked ("Yes, that's right") —
# combined with a concrete formula proposed in that question, it is the
# acceptance the completeness prompt describes.
_AFFIRMATIVE = re.compile(
    r"^\W*(?:yes|yeah|yep|correct|right|exactly|agreed|ok(?:ay)?|sounds\s+good)\b"
    r"|^\W*that['’]?s\s+(?:right|correct|it)\b",
    re.IGNORECASE,
)

# A deferral is not an acceptance: a leading "OK" followed by "let me
# check and get back to you" settles nothing yet, so it blocks the
# accepted-proposal path in _accepted_proposal_evidence.
_DEFERRAL = re.compile(
    r"\blet\s+me\s+check\b"
    r"|\bget\s+back\s+to\s+you\b"
    r"|\bi['’]?ll\s+check\b"
    r"|\bneed\s+to\s+check\b",
    re.IGNORECASE,
)

# The delegation markers, shared by _DELEGATION and the delegated-
# candidate fence in _without_delegated_candidates, so they cannot
# drift apart.
_DELEGATION_MARKERS = (
    r"you\s+(?:decide|choose|pick|select)"
    r"|up\s+to\s+you"
    r"|your\s+(?:call|choice|judgment|judgement|discretion)"
    r"|i\s+leave\s+(?:it|that|this)\s+to\s+you"
    r"|whatever\s+you\s+(?:think|prefer|recommend)"
)

# An explicit delegation ("you decide") closes a gap as delegated, not
# confirmed — distinct from "use the standard", which names no decision-maker
# and no rule and is deliberately absent here.
_DELEGATION = re.compile(
    rf"\b(?:{_DELEGATION_MARKERS})\b",
    re.IGNORECASE,
)

# A candidate inside a delegation ("You decide whether output should be
# area × irradiance × efficiency") is a proposal the user handed over, not
# a calculation they asserted — its arithmetic must not count as
# confirmation, or the gap vanishes from both the open and the delegated
# lists. Only the delegated clause is fenced off (up to the end of its
# sentence): an independently confirmed part of the same answer ("... Use
# 8,760 hours.") still counts. The clause is recognised by "whether"/"if"
# after a delegation marker; a bare delegation with no candidate ("You
# decide: area × efficiency.") states the formula outright and is left
# alone. A candidate written in reverse order ("Whether output should be
# area × efficiency is up to you.") has no marker before "whether" and is
# not fenced — known limitation.
_WHETHER_OR_IF = re.compile(r"\b(?:whether|if)\b", re.IGNORECASE)


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) spans of *text*'s sentences, end past the final
    punctuation. A '.' followed by a digit is a decimal point, not a
    sentence end — so a decimal inside a delegated candidate ("0.95")
    does not cut its sentence short.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for i, ch in enumerate(text):
        if ch in ".!?" and not (
            ch == "." and i + 1 < len(text) and text[i + 1].isdigit()
        ):
            spans.append((start, i + 1))
            start = i + 1
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _without_delegated_candidates(answer: str) -> str:
    """The answer with any delegated-candidate clause removed.

    Only the clause the user handed over is removed; the rest of the
    answer keeps its evidence value (see the fence note above).

    The fence is applied sentence by sentence in one pass: a sentence
    whose first delegation marker is followed by "whether"/"if" loses
    everything from that marker to its end (its final punctuation
    stays, as it did under the old regex). The old single regex scanned
    the remainder of the answer from every marker, so an answer of
    nothing but markers ("You decide " * 4000) took quadratic time;
    here each sentence is scanned a constant number of times, so the
    cost stays linear in the answer's length.
    """
    parts: list[str] = []
    for start, end in _sentence_spans(answer):
        sentence = answer[start:end]
        marker = _DELEGATION.search(sentence)
        if marker and _WHETHER_OR_IF.search(sentence, marker.end()):
            body_end = end - 1 if sentence[-1:] in ".!?" else end
            parts.append(answer[start : start + marker.start()])
            parts.append(answer[body_end:end])
        else:
            parts.append(sentence)
    return "".join(parts)


def _after_last_question(answer: str) -> str:
    """The text after the last question mark, or the whole answer.

    Evidence is looked for only here: a question states nothing, and
    anything after a question that is not its answer ("Let me check.")
    carries no evidence either. A question followed by its own answer
    ("Should we divide ...? Yes, divide output by capacity.") still
    confirms through the answer's sentence. Negation and hedging are
    checked on the whole answer first (see the callers), so doubt
    phrased as a question ("Use 8,760 hours. Is that right?") still
    fails closed instead of being stripped away with the question.
    """
    return answer.rsplit("?", 1)[-1]


# Words too generic to tie evidence to one specific gap.
_GENERIC_TERM_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "for",
        "in",
        "on",
        "to",
        "and",
        "or",
        "formula",
        "calculation",
        "rate",
        "total",
    }
)


def _significant_words(term: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", term.lower())
        if len(word) > 2 and word not in _GENERIC_TERM_WORDS
    }


def _term_mentioned(term: str, text: str) -> bool:
    """Whether the text is about this gap's term.

    Requires real overlap: at least two of the term's significant words (or
    all of them, when the term has just one) — a single shared word like
    "output" appears in unrelated definitions too.
    """
    words = _significant_words(term)
    if not words:
        return False
    present = words & set(re.findall(r"[a-z0-9]+", text.lower()))
    return len(present) >= min(2, len(words))


# Words that describe a gap's state rather than the part it is missing —
# they appear in missing descriptions ("exact calculation unspecified",
# "user referred to an unnamed standard") whatever the gap is about, so
# they cannot tie an exchange to the missing part.
_MISSING_STATE_WORDS = frozenset(
    {
        "exact",
        "specification",
        "unspecified",
        "missing",
        "still",
        "user",
        "referred",
        "unnamed",
        "standard",
        "calculated",
        "calculating",
        "computed",
        "computing",
        "derived",
        "deriving",
        "included",
        "include",
        "including",
        "required",
        "needed",
        "known",
        "provided",
        "specified",
        "considered",
        "applied",
        "handled",
        "unclear",
        "unknown",
    }
)

# English stopwords plus generic phrasing words: question words,
# pronouns, auxiliaries, prepositions, conjunctions and light verbs a
# missing description is phrased with ("which named standard defines
# it", "whether losses are included", "which constant to use for each
# panel"), and domain phrasing ("value", "number", "named", "defined",
# "based", "given", "shown", "apply") that names no part either. They
# appear in exchanges about anything at all, so they cannot tie an
# exchange to the missing part.
_MISSING_FUNCTION_WORDS = frozenset(
    {
        "about",
        "above",
        "across",
        "after",
        "again",
        "against",
        "all",
        "also",
        "any",
        "are",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "can",
        "could",
        "did",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "every",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "into",
        "its",
        "itself",
        "just",
        "many",
        "may",
        "might",
        "more",
        "most",
        "much",
        "must",
        "named",
        "defines",
        "defined",
        "based",
        "given",
        "shown",
        "not",
        "now",
        "off",
        "once",
        "only",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "per",
        "same",
        "shall",
        "she",
        "should",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "they",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "this",
        "those",
        "through",
        "too",
        "under",
        "until",
        "upon",
        "use",
        "used",
        "using",
        "value",
        "values",
        "number",
        "numbers",
        "applies",
        "apply",
        "very",
        "via",
        "was",
        "were",
        "what",
        "whatever",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "without",
        "within",
        "would",
        "yet",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def _missing_part_mentioned(
    term: str, missing: str, text: str, other_words: set[str]
) -> bool:
    """Whether the question addresses the part this gap is missing.

    A clarification question asks about the part that is actually missing
    (an operation, a constant, a governing definition), so an answer that
    settles that part settles it for the parent gap even when the exchange
    never names the gap's term: "How many hours per year should we use?" /
    "Use 8,760 hours." supplies the annual operating hours a solar-panel
    formula gap is missing, though neither text mentions solar, panel or
    output.

    The tie has to be distinctive, so only a content word of the missing
    description counts — not a state word ("unspecified", "exact", ...),
    not a question or function word ("which", "use", ...), not one of
    the gap's own term words (the term path sets its own bar for those,
    see _term_mentioned), and not a word another prior gap's term or
    missing description also uses: when two gaps are missing an
    hours-like part, an exchange that settles "hours" for both
    descriptions equally and names neither gap's distinctive part is
    ambiguous, and resolves neither.

    *text* is the clarification question, not the whole exchange: the
    question is what targets the missing part, while the answer only
    supplies its value — so a word that appears solely in an answer
    ("Use the operating hours." to a question about something else)
    cannot create the association.
    """
    words = (
        _significant_words(missing)
        - _MISSING_STATE_WORDS
        - _MISSING_FUNCTION_WORDS
        - _significant_words(term)
        - other_words
    )
    if not words:
        return False
    present = words & set(re.findall(r"[a-z0-9]+", text.lower()))
    return bool(present)


def _other_prior_words(prior: list[tuple[str, str]], index: int) -> set[str]:
    """Significant words of the OTHER prior gaps' terms and missing
    descriptions — the words a missing-part association for the gap at
    *index* must not rely on (see _missing_part_mentioned).

    Every prior gap counts, not only the ones the verdict dropped: a gap
    the verdict kept still shares the ambiguous word, so an exchange
    that settles "hours" for both descriptions equally resolves
    neither — whether the sibling was dropped or retained."""
    words: set[str] = set()
    for i, (term, missing) in enumerate(prior):
        if i != index:
            words |= _significant_words(term)
            words |= _significant_words(missing)
    return words


def _terms_match(dropped_term: str, surviving_term: str) -> bool:
    """Whether a surviving gap is the dropped gap renamed or narrowed.

    Terms are matched loosely (significant-word overlap), because the
    completeness model sometimes renames a gap ("solar panel output formula"
    becomes "solar output calculation"); an exact-name check would restore
    the old term alongside the new one, and the user would be asked about
    both.
    """
    if dropped_term.lower() == surviving_term.lower():
        return True
    dropped_words = _significant_words(dropped_term)
    surviving_words = _significant_words(surviving_term)
    if not dropped_words or not surviving_words:
        return False
    overlap = len(dropped_words & surviving_words)
    return overlap / min(len(dropped_words), len(surviving_words)) >= 0.5


def _answer_formula_evidence(answer: str) -> bool:
    """Whether the answer itself states a calculation.

    Gated on negation and hedging, like every other answer-derived path: a
    refusal that happens to contain an operator or an operation word ("No,
    I won't confirm 24 × 365 hours", "I can't tell you the ratio of those")
    states no calculation the user confirmed, and neither does a hedged
    operation ("I'm unsure whether to divide by the period", "Perhaps
    multiply by hours?") — failing closed costs one more clarifying
    question, while failing open here is exactly the invented-rule bug.
    A question states no calculation either ("Should we divide output by
    capacity?" asks about a candidate; "Divide output by capacity."
    instructs it) — evidence is looked for only after the last question
    mark (see _after_last_question), so a question followed by a
    non-answer confirms nothing. Negation and hedging are checked on the
    whole answer first, so doubt phrased as a question still fails
    closed. And a candidate inside a delegation ("You decide whether
    output should be area × efficiency") is handed over, not asserted:
    only the rest of the answer can confirm anything (see
    _without_delegated_candidates).
    """
    if _NEGATION.search(answer) or _HEDGE.search(answer):
        return False
    evidence_text = _after_last_question(answer)
    return bool(
        _STRONG_FORMULA_EVIDENCE.search(_without_delegated_candidates(evidence_text))
    )


def _answer_constant_evidence(answer: str) -> bool:
    """Whether the answer affirms a numeric constant or comparison.

    A bare digit is not evidence: it appears in refusals ("No, I won't
    confirm N hours"), years and prose alike. The constant must sit in an
    affirming context, and any negation — or a hedge ("maybe N, I'm
    unsure") — in the answer voids it. Evidence is looked for only after
    the last question mark (see _after_last_question), so a question
    itself ("Use 8,760 hours?" settles nothing) and doubt phrased as one
    ("Use 8,760 hours. Is that right?") confirm nothing: failing closed
    costs one more clarifying question, while failing open here is
    exactly the invented-constant bug.
    """
    if _NEGATION.search(answer) or _HEDGE.search(answer):
        return False
    answer = _after_last_question(answer)
    return bool(_AFFIRMED_CONSTANT.search(_without_delegated_candidates(answer)))


def _accepted_proposal_evidence(term: str, last_turn: dict) -> bool:
    """Whether the user accepted a concrete formula proposed for THIS gap.

    The completeness prompt resolves a gap when the user "explicitly accepts
    a concrete formula that was proposed to them verbatim" — the proposal
    lives in the question just asked, so an affirmative answer plus a
    formula stated in that question counts as evidence. Guards: any
    negation in the answer voids the acceptance ("OK, but I'd rather not
    confirm the period" accepts nothing — that is the declined-operating-
    period replay), a hedge ("Yeah, maybe.") accepts nothing either, a
    deferral ("OK, let me check and get back to you")
    accepts nothing yet either, and the question must actually be about
    this gap's term, so a "yes" to one gap's proposal cannot drop another
    gap.
    """
    answer = str(last_turn.get("a") or "")
    question = str(last_turn.get("q") or "")
    if _NEGATION.search(answer) or _HEDGE.search(answer) or _DEFERRAL.search(answer):
        return False
    return bool(
        _AFFIRMATIVE.search(answer)
        and _STRONG_FORMULA_EVIDENCE.search(question)
        and _term_mentioned(term, question)
    )


def _delegation_covers(term: str, last_turn: dict) -> bool:
    """Whether the answer delegates THIS gap's choice to the agent.

    A delegation about something else ("you decide the sort order") must not
    close a formula gap, so the exchange (question + answer) has to be about
    the gap's term — and it has to name the term in full, a stricter tie
    than the confirmation paths use (see _term_mentioned). A delegation
    closes a gap with no confirmation at all, and gaps from one question
    share domain words: "solar panel output formula" and "solar panel
    efficiency" both overlap an exchange about the output formula in two
    words, so the looser overlap would let one delegation close both.
    Only the gap the exchange actually names is delegated; failing closed
    costs one more clarifying question. A negated delegation delegates
    nothing either: "It's not up to you" is the opposite of delegating.
    Neither does a hedged or deferred one: "Maybe it's up to you; let me
    check." floats the choice without settling it and promises an answer
    later, so the hedge and deferral controls apply here just as they do
    on the confirmation paths — only an unqualified "You decide."
    delegates.
    """
    answer = str(last_turn.get("a") or "")
    if _NEGATION.search(answer):
        return False
    if _HEDGE.search(answer) or _DEFERRAL.search(answer):
        return False
    if not _DELEGATION.search(answer):
        return False
    words = _significant_words(term)
    if not words:
        # A generic-only term ("total rate") cannot be tied to the exchange
        # at all — fail closed like every other path instead of letting any
        # delegation cover it.
        return False
    context = f"{last_turn.get('q') or ''} {answer}"
    present = words & set(re.findall(r"[a-z0-9]+", context.lower()))
    return present == words


def _kb_evidence_for(term: str, relevant_knowledge: str) -> bool:
    """Whether the KB authoritatively defines THIS gap's term.

    The grounded knowledge covers the whole question and is identical every
    turn, so only a chunk that both states a calculation and mentions the
    gap's term counts — a formula for something else resolves nothing here.
    Chunks are KB entries, split at their "- name" headings: an entry keeps
    its heading and its Definition: line together, so a definition whose
    heading names the term and whose definition states the calculation
    passes both checks in one chunk. Text with no entry headings is a
    single chunk, as before.
    """
    if not relevant_knowledge:
        return False
    for chunk in re.split(r"(?m)(?=^- )", relevant_knowledge):
        if not chunk.strip():
            continue
        if _STRONG_FORMULA_EVIDENCE.search(chunk) and _term_mentioned(term, chunk):
            return True
    return False


def _gap_has_confirmation_evidence(
    term: str,
    missing: str,
    last_turn: dict,
    relevant_knowledge: str,
    other_words: set[str],
) -> bool:
    """Whether this turn confirms the calculation for one specific gap.

    The answer's own signals (a stated calculation, an affirmed constant,
    acceptance of a proposed formula) are this turn's new information; the
    knowledge-base path is tied to the gap's term, because the KB ranges over
    the whole question. Delegation is separate (see _delegation_covers): it
    closes a gap without confirming anything.

    Answer-derived evidence is evaluated at turn level — the answer rarely
    says which gap it settles — so it counts only for a gap the exchange
    (question + answer) is actually about, regardless of how many gaps are
    open. "About" means the exchange names the gap's term (see
    _term_mentioned) or the question addresses the part the gap is
    missing (see _missing_part_mentioned): a clarification may ask only
    about that part ("How many hours per year should we use?"), and its
    answer settles the part for the parent gap. With one gap left, a
    constant-only answer to another question ("Use 3 columns." to an
    output-column question) must not resolve a formula gap whose term
    and missing part it never mentions; the same answer cannot remove
    that gap when another gap is open either.
    """
    answer = str(last_turn.get("a") or "")
    answer_evidence = bool(
        _answer_formula_evidence(answer)
        or _answer_constant_evidence(answer)
        or _accepted_proposal_evidence(term, last_turn)
    )
    if answer_evidence:
        context = f"{last_turn.get('q') or ''} {answer}"
        answer_evidence = _term_mentioned(term, context) or _missing_part_mentioned(
            term, missing, str(last_turn.get("q") or ""), other_words
        )
    return answer_evidence or _kb_evidence_for(term, relevant_knowledge)


def _gap_has_resolution_evidence(
    term: str,
    missing: str,
    last_turn: dict,
    relevant_knowledge: str,
    other_words: set[str],
) -> bool:
    """Whether a dropped gap may stay dropped: confirmed, or delegated."""
    return _gap_has_confirmation_evidence(
        term, missing, last_turn, relevant_knowledge, other_words
    ) or _delegation_covers(term, last_turn)


def _dropped_gaps(
    gaps: list[tuple[str, str]], current_gaps: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """Prior gaps whose term vanished from the new list entirely.

    A prior gap that survives — exactly, or renamed/narrowed (see
    _terms_match) — was updated, not dropped. Matching is one-to-one: exact
    terms are paired first, then each surviving term can account for at
    most one renamed prior gap, and a survivor that exactly matches
    another prior gap never stands in for a rename. Gaps from one question
    share domain words, so loose many-to-one matching would let several
    dropped gaps all claim the same survivor and skip the evidence gate.
    """
    surviving_terms = [term for term, _ in gaps]
    claimed: set[int] = set()
    unmatched: list[tuple[str, str]] = []
    for gap in current_gaps:
        exact = next(
            (
                i
                for i, term in enumerate(surviving_terms)
                if i not in claimed and term.lower() == gap[0].lower()
            ),
            None,
        )
        if exact is None:
            unmatched.append(gap)
        else:
            claimed.add(exact)
    prior_terms = {term.lower() for term, _ in current_gaps}
    dropped: list[tuple[str, str]] = []
    for gap in unmatched:
        rename = next(
            (
                i
                for i, term in enumerate(surviving_terms)
                if i not in claimed
                and term.lower() not in prior_terms
                and _terms_match(gap[0], term)
            ),
            None,
        )
        if rename is None:
            dropped.append(gap)
        else:
            claimed.add(rename)
    return dropped


def _restore_unevidenced_drops(
    gaps: list[tuple[str, str]],
    current_gaps: list[tuple[str, str]],
    last_turn: dict,
    relevant_knowledge: str,
) -> list[tuple[str, str]]:
    """Put back prior gaps the verdict dropped without resolution evidence.

    Each dropped gap is checked on its own evidence (see
    _gap_has_resolution_evidence): one gap's confirmation must not carry
    another gap whose calculation was never stated, accepted, delegated or
    authoritatively defined.
    """
    if not current_gaps:
        return gaps
    dropped = _dropped_gaps(gaps, current_gaps)
    if not dropped:
        return gaps
    restored = [
        gap
        for gap in dropped
        if not _gap_has_resolution_evidence(
            gap[0],
            gap[1],
            last_turn,
            relevant_knowledge,
            _other_prior_words(current_gaps, current_gaps.index(gap)),
        )
    ]
    if not restored:
        return gaps
    logger.warning(
        "Completeness — verdict dropped %s without resolution evidence; "
        "keeping the gaps unresolved",
        [term for term, _ in restored],
    )
    return restored + gaps


def find_delegated_drops(
    gaps: list[tuple[str, str]],
    current_gaps: list[tuple[str, str]],
    last_turn: dict,
    relevant_knowledge: str = "",
) -> list[tuple[str, str]]:
    """Prior gaps dropped this turn because the user delegated the choice.

    A delegated gap is closed, but it was never confirmed — the caller records
    these separately so SQL generation can tell a delegated choice from a
    confirmed rule. Only drops the delegation actually covers (see
    _delegation_covers) and that no confirmation evidence explains are
    reported: a gap the user confirmed in the same answer is confirmed.
    """
    dropped = _dropped_gaps(gaps, current_gaps)
    return [
        gap
        for gap in dropped
        if _delegation_covers(gap[0], last_turn)
        and not _gap_has_confirmation_evidence(
            gap[0],
            gap[1],
            last_turn,
            relevant_knowledge,
            _other_prior_words(current_gaps, current_gaps.index(gap)),
        )
    ]


def _parse_gaps(
    response: str, current_gaps: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    if response.upper().startswith("COMPLETE"):
        return []
    gaps: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in response.splitlines():
        if line.upper().startswith("INCOMPLETE:"):
            body = line[len("INCOMPLETE:") :].strip()
            if "|" in body:
                term, missing = body.split("|", 1)
                term = term.strip()
            else:
                term, missing = body.strip(), "exact specification missing"
            if term not in seen:
                seen.add(term)
                gaps.append((term, missing.strip()))
    if not gaps:
        # Response was neither "COMPLETE" nor any recognizable "INCOMPLETE:"
        # line — malformed LLM output, not a genuine completeness verdict.
        # Preserve whatever was already tracked rather than silently wiping it.
        logger.warning(
            "Completeness — unparseable response, keeping prior gaps: %s",
            response[:200],
        )
        return list(current_gaps)
    return gaps


def detect_incomplete_formulas(
    working_question: str,
    last_turn: dict | None,
    relevant_knowledge: str,
    current_gaps: list[tuple[str, str]],
    llm,
) -> list[tuple[str, str]]:
    """Return an updated (term, what_is_missing) gap list.

    When last_turn is None (turn 0): scans the KB and the question for missing
    formulas — no user answer to evaluate.
    When last_turn is provided: evaluates the answer against prior gaps and KB,
    dropping resolved terms, keeping unresolved ones, adding new gaps. A prior
    gap is only dropped when the turn evidences, for that gap, a confirmed or
    authoritatively defined calculation, or the user delegated that gap's
    choice (see _restore_unevidenced_drops) — confirming operands or units,
    or referring to an unnamed standard, leaves it unresolved.
    """
    if last_turn is None:
        prompt = _COMPLETENESS_PROMPT_KB_ONLY.format(
            working_question=working_question,
            relevant_knowledge=relevant_knowledge or "None",
        )
    else:
        prior_text = (
            "\n".join(f"- {t}: {m}" for t, m in current_gaps)
            if current_gaps
            else "None"
        )
        prompt = _COMPLETENESS_PROMPT.format(
            working_question=working_question,
            prior_gaps=prior_text,
            last_q=last_turn["q"],
            last_a=last_turn["a"],
            relevant_knowledge=relevant_knowledge or "None",
        )

    response = safe_invoke_text(llm, prompt).strip()
    logger.debug("Completeness — raw response: %s", response[:600])
    gaps = _parse_gaps(response, current_gaps)
    if last_turn is not None:
        gaps = _restore_unevidenced_drops(
            gaps, current_gaps, last_turn, relevant_knowledge
        )
    logger.info("Completeness — gaps found: %s", gaps)
    return gaps
