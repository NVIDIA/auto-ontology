# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a ReAct episode's tools share.

Built once per question and passed to every tool call. It is the only state
the tools keep, so an episode can be replayed by rebuilding it and resending
the same calls — which is what an RL environment needs from them.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.conversations.store import SLACK_MEMORY
from auto_ontology.dal.uploaded_files import UPLOADS_SCOPE
from auto_ontology.retrieval.conversation.cutoff import RecordedCutoff
from auto_ontology.retrieval.evidence import Citations, Reference

if TYPE_CHECKING:
    from auto_ontology.retrieval.text_to_sql.react.loop import Submission


@dataclass(frozen=True)
class SqlRun:
    """A query ``run_sql`` ran: its SQL as submitted, where, and the frame it got.

    The frame is the connector's, before its columns are deduplicated.
    """

    sql: str
    connector: SQLDatabase
    frame: Any


class SubmitStatus:
    """What the caller's grader made of a submission; see :class:`SubmitOutcome`."""

    PASSED = "passed"
    PHASE1_PASSED = "phase1_passed"
    FAILED = "failed"
    UNAFFORDABLE = "unaffordable"


@dataclass(frozen=True)
class SubmitOutcome:
    """The reply of a caller that grades each submission itself.

    ``PASSED`` and ``UNAFFORDABLE`` end the episode. ``FAILED`` hands
    *message* back to the model to fix the query. ``PHASE1_PASSED`` starts the
    next question in the same conversation: *follow_up* is that question.
    """

    status: str
    message: str = ""
    follow_up: str = ""


@dataclass(frozen=True)
class DocumentPassage:
    """A passage of a document as the model was shown it."""

    reference: Reference
    label: str
    file_name: str
    text: str


@dataclass
class ToolContext:
    """Per-question inputs and memory for the ReAct tools.

    ``seen_tables`` is the memory that lets a later ``retrieve`` connect what it
    finds to what earlier calls found: a join is only worth showing between
    tables the model already has in view. ``schemas`` holds the catalog the SQL
    checks resolve names against, per database, loaded on first use because a
    question that never drafts SQL should not pay for it.

    ``join_paths`` keeps the catalog joins ``retrieve`` found between tables in
    view, in the shape KumoRFM links its graph with. ``question``,
    ``prediction_llm`` and ``custom_prompts`` are what ``predict`` hands
    KumoRFM: the question as the user asked it, not as the model rephrased it,
    and the organization's instructions and glossary the episode's model sees.

    ``evidence`` is the question's clarifications as given. The names they and
    the question quote are searched by name once, on the episode's first
    ``retrieve``, which ``quoted_names_searched`` records: the model rewrites
    them into its own search text and drops the quoting that made them exact.

    ``row_counts`` caches the SIMILAR-line counts for the episode;
    ``counts_left`` is how many more the current ``retrieve`` call may run.

    ``pages`` holds the ``run_sql`` results too long to show, for ``grep`` to
    search; page *n* is ``pages[n - 1]``.

    ``submitted_database`` is the database the accepted submission was written
    for, whether it ran or was accepted unrun for lack of budget.

    ``shown_tables`` is every table a ``retrieve`` result named — in a table
    block, a JOIN route, a SIMILAR line or a definition's SQL — as lowercased
    ``(schema, name)``. It is wider than ``seen_tables`` on purpose: a bridge
    table on a join route or the other copy on a SIMILAR line is one the model
    is told to use, though its columns were never listed.

    ``shown_analyses`` holds each saved custom analysis (``id``, ``name``, full
    ``sql``) a ``retrieve`` result showed the model, keyed by id; it is what the
    response's ``custom_analyses_used`` provenance is built from.

    ``information_answers`` lets ``submit`` take an information question's answer
    with no SQL; it stays off wherever a grader scores the SQL.
    ``information_retrieved`` records that ``retrieve`` showed the information
    view, which such an answer has to come from; a SQL-view search does not count.

    ``conversation_answers`` is the same switch for a third source, this
    database's past conversations, and off by default because most databases
    have none. ``conversation_retrieved`` is its half of the same evidence
    rule: an answer that cites a past conversation has to have searched one.

    ``calculation_answers`` is whether querying the data is on the table at
    all. Off, no ``run_sql`` is offered and ``connectors`` may be empty -- the
    state a database holding transcripts and no tables is in.

    ``cost_status`` is for callers that charge for queries: it returns what the
    model has left to spend and what each action costs, read fresh each time
    because every query changes it. ``None`` when queries are free.
    ``can_run_queries`` comes with it: False once the next query would be
    refused, so the episode can still submit instead of trying to run one.

    ``ask_user`` is for callers whose user can be asked, such as a benchmark's
    simulated user: it takes the model's question and returns the user's reply.
    The episode offers the ``ask_user`` tool only when it is set and
    ``TEXT_TO_SQL_REACT_ASK_USER`` is on or ``submit_sql`` is set, and only in
    a ``sql`` episode.
    ``answered_questions`` holds the questions the user replied to; asking one
    again is refused, while a question whose call failed can be asked again.
    ``can_ask`` is for a caller that charges for asking: False once the next
    question could not be paid for, which takes ``ask_user`` off the tools.

    ``information_lookup`` offers ``retrieve(purpose="information")`` as a view
    only, unlike ``information_answers``: ``submit`` still needs SQL.
    ``knowledge`` is a caller's own reference text, searched by
    ``retrieve(purpose="knowledge")``: it takes the query and returns what it
    found, and ``None`` means there is none.

    ``submit_sql`` is for a caller that grades every submission itself, such as
    a benchmark's checker. A submission the local checks accept is sent to it,
    with the result it got, and its :class:`SubmitOutcome` decides whether the episode ends, fixes the
    query, or goes on to a follow-up question. ``max_tool_calls`` overrides
    :func:`config.max_tool_calls` for such an episode, which spans several
    attempts and is bounded by the caller's budget rather than by the count.
    ``graded_wrong`` holds the queries the grader failed for the current
    question; ``follow_ups`` counts the follow-up questions started.
    ``ask_before_resubmit`` is set by a wrong grade and cleared by the user's
    next answer: while it is set and a question can still be paid for, a new
    submission is refused without grading, so a wrong grade sends the model to
    the user rather than to the next guess. ``submit_refusal`` is the caller's
    own reason not to grade a submission yet, such as a budget it wants spent
    on questions first; ``None`` from it, or no hook, grades the submission.
    ``precision_asked`` records a question about rounding or decimals for the
    current question, and ``precision_checked`` that a submission returning
    an average or a ratio was sent back once to ask one (:mod:`.precision`).

    ``empty_result_checked`` holds the queries ``submit`` held back once for
    an empty result to check their filters, with the connector and result; the
    same query is accepted next, with that result on the same connector, and a
    query on the last answer attempt is accepted without checking. A query sent
    back as a snapshot keeps its result there too.

    ``saw_empty_source_probe`` records when an exploratory read of a table finds
    nothing, so a final query that returns the finding as a constant is sent
    back (:mod:`.replayable`); ``snapshot_checked`` holds the queries sent back
    once for it.

    ``fanout_refused`` holds the SQL texts ``submit`` refused once for a join
    that repeats an aggregate's rows; the same text is accepted the second time,
    and on the last answer attempt the first.

    ``last_run`` is the latest ``run_sql`` call that returned rows, kept so a
    ``submit`` of the same SQL on the same connector takes its result instead
    of running the query a second time.

    ``requirements`` is what the question states, read once on the first SQL
    submission (``None`` until then); ``requirements_checked`` holds the queries
    ``submit`` held back once for missing one of them.

    ``evidence_conflicts`` is where the question and the supplied evidence
    cannot both hold, read once on the first SQL submission (``None`` until
    then); ``evidence_denominator_refused`` holds the indexes of the
    denominator conflicts it has held a query back for, once per conflict
    per episode whether every ratio agrees or a single ratio states it: a
    rewrite that keeps an extra column on the evidence's basis is not
    bounced again for it. ``evidence_population_refused`` likewise holds
    the indexes of the population conflicts it has already held a query
    back for — that kind is held back once per episode rather than once
    per query text, since no check can read which population a rewrite
    uses.
    ``evidence_conflicts_applied`` holds the denominator conflicts the
    accepted query still applies, which the answer names
    (:mod:`.evidence_conflict`). ``evidence_conflicts_mixed`` holds
    the denominator conflicts the accepted query only partly applies
    — one ratio on the evidence's basis, another on the question's or
    unreadable — which the answer names neutrally, without claiming a
    side was followed.

    ``document_answers`` and ``document_retrieved`` are the same pair for the
    uploaded documents. ``document_passages`` holds each passage a search showed
    the model, under the short id it was shown with: the id is what an answer
    cites, and one that is not here was never shown. ``citation_asked`` is
    whether ``submit`` has already sent an answer back to name its passages.
    ``other_source_searched`` is whether the SQL view of the catalog or the
    caller's ``knowledge`` was searched, which have no flag of their own: an
    answer that had only documents to rest on has to name a passage.

    ``shown`` and ``received`` are what the episode has been given to read, as
    evidence references. ``shown`` is everything a search printed, the turns
    named by their question alone included; ``received`` is the narrower set
    whose text was actually in front of the model -- the turns printed in full
    and the ones ``read_turn`` returned. Two sets, because they answer
    different questions: whether a thing may be opened, and whether an answer
    may rest on it. ``conversation_retrieved`` is the one bit they refine, and
    it cannot tell a title from a body. ``noted`` is the turns a note line the
    model read was taken from: their words were not shown, but what they said
    was.

    ``citations`` is what the submission said it rests on, read against those
    sets. Set only where ``submit`` was given any; it is the record a run
    is measured from. ``unread_refused`` holds the citations ``submit`` refused
    for naming turns that were not read -- empty until it does, which is at
    most once an episode, and only under :func:`config.citations_read_first`.

    ``recorded_cutoff`` is the limit the user put on when the evidence was
    recorded, as the first conversation search stated it. It holds for the
    rest of the episode: a later search that leaves it out is still limited,
    and one stating a different day is refused, because the question named one
    limit and a second can only be a misreading of it. ``recorded_anchors`` and
    ``recorded_bounds`` are the memory's stored dates and the latest day each
    turn can have been said on, read once when the cutoff is accepted: the
    dates do not change within an episode, and every search, read and
    citation check under the cutoff judges turns by them.
    ``recorded_dates_read`` says they were read, so a memory with no turns is
    not read again on every call.
    ``cutoff_admits_nothing`` is the error for a cutoff that leaves no turn of
    the memory, empty otherwise: such a cutoff is kept, searches without a
    date repeat the error, and only while it is set may a restated date
    replace the cutoff. ``cutoff_refused``
    holds the citations ``submit`` refused once for naming turns outside it.
    ``note_within_cutoff`` is whether a note was shown while the cutoff held:
    one shown before it was stated may carry later turns, and ``note`` names
    no turn the check could place.

    ``database_chosen`` is whether the request named ``database_name``, rather
    than the episode defaulting to the one connected     database. Only a chosen
    database scopes conversation memory: memories are filed under databases
    that need no connection, and a default would hide every one of them.

    ``memory_owner`` is the user the episode answers for. Conversation memory
    is read from their transcripts alone, and an episode answering for no one
    reads none.

    ``slack_memory`` is whether learning from Slack is on, so the Slack memory
    is read beside the chosen database. Its transcripts are still only the
    ones ``memory_owner`` may read: of the channels they are a member of.

    ``uploaded_memory`` is whether uploaded transcripts are read beside the
    chosen database too. An upload is filed under no database a user could
    choose, so without it a chosen database would hide every one of them.
    """

    connectors: list[SQLDatabase]
    database_name: str | None = None
    database_chosen: bool = True
    memory_owner: str | None = None
    slack_memory: bool = False
    uploaded_memory: bool = False
    calculation_answers: bool = True
    information_answers: bool = False
    information_retrieved: bool = False
    conversation_answers: bool = False
    conversation_retrieved: bool = False
    document_answers: bool = False
    document_retrieved: bool = False
    document_passages: dict[str, DocumentPassage] = field(default_factory=dict)
    citation_asked: bool = False
    other_source_searched: bool = False
    #: Conversation searches that ran, and undated notes reads that returned
    #: notes. A summary submitted after a notes read is sent back once when
    #: few searches ran since.
    conversation_searches: int = 0
    whole_notes_reads: int = 0
    question: str = ""
    evidence: str = ""
    quoted_names_searched: bool = False
    prediction_llm: Any = None
    custom_prompts: str = ""
    seen_tables: dict[str, dict[str, Any]] = field(default_factory=dict)
    submitted_database: str | None = None
    joined_pairs: set[frozenset[str]] = field(default_factory=set)
    deferred_join_pairs: dict[frozenset[str], int] = field(default_factory=dict)
    join_paths: list[dict[str, Any]] = field(default_factory=list)
    sibling_pairs: set[frozenset[str]] = field(default_factory=set)
    catalog_tables: list[dict[str, Any]] | None = None
    row_counts: dict[str, int | None] = field(default_factory=dict)
    counts_left: int = 0
    schemas: dict[str | None, dict[str, Any]] = field(default_factory=dict)
    sql_runs: int = 0
    predict_calls: int = 0
    prediction_refusal: str = ""
    pages: list[Any] = field(default_factory=list)
    shown_tables: set[tuple[str, str]] = field(default_factory=set)
    shown_analyses: dict[str, dict[str, str]] = field(default_factory=dict)
    cost_status: Callable[[], str | None] | None = None
    can_run_queries: Callable[[], bool] | None = None
    incompatible_reviewed_sql: Callable[[str, str], list[str]] | None = None
    reviewed_sql_checks: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    ask_user: Callable[[str], str] | None = None
    can_ask: Callable[[], bool] | None = None
    information_lookup: bool = False
    knowledge: Callable[[str], str] | None = None
    submit_sql: Callable[[Submission], SubmitOutcome] | None = None
    max_tool_calls: int | None = None
    graded_wrong: set[str] = field(default_factory=set)
    ask_before_resubmit: bool = False
    submit_refusal: Callable[[], str | None] | None = None
    precision_asked: bool = False
    precision_checked: bool = False
    follow_ups: int = 0
    answered_questions: set[str] = field(default_factory=set)
    empty_result_checked: dict[str, Any] = field(default_factory=dict)
    last_answer_attempt: bool = False
    fanout_refused: set[str] = field(default_factory=set)
    last_run: SqlRun | None = None
    requirements: list[Any] | None = None
    requirements_checked: set[str] = field(default_factory=set)
    evidence_conflicts: list[Any] | None = None
    evidence_denominator_refused: set[int] = field(default_factory=set)
    evidence_population_refused: set[int] = field(default_factory=set)
    evidence_conflicts_applied: list[Any] = field(default_factory=list)
    evidence_conflicts_mixed: list[Any] = field(default_factory=list)
    saw_empty_source_probe: bool = False
    snapshot_checked: set[str] = field(default_factory=set)
    value_anchors_shown: bool = False
    shown: set[Reference] = field(default_factory=set)
    received: set[Reference] = field(default_factory=set)
    noted: set[Reference] = field(default_factory=set)
    citations: Citations | None = None
    unread_refused: tuple[str, ...] = ()
    recorded_cutoff: RecordedCutoff | None = None
    recorded_anchors: dict[tuple[str, int], str | None] = field(default_factory=dict)
    recorded_bounds: dict[tuple[str, int], date | None] = field(default_factory=dict)
    recorded_dates_read: bool = False
    cutoff_admits_nothing: str = ""
    cutoff_refused: tuple[str, ...] = ()
    note_within_cutoff: bool = False

    @property
    def memory_scope(self) -> str | tuple[str, ...] | None:
        """The memory conversation tools read: the chosen database, else every one.

        A chosen database that came out empty reads no memory, not all of it.
        ``uploaded_memory`` and ``slack_memory`` are read beside the chosen
        database, or on their own beside an empty one.
        """
        if not self.database_chosen:
            return None
        beside = [
            memory
            for memory, read in (
                (UPLOADS_SCOPE, self.uploaded_memory),
                (SLACK_MEMORY, self.slack_memory),
            )
            if read and memory != self.database_name
        ]
        if not beside:
            return self.database_name or ""
        return (*filter(None, [self.database_name]), *beside)

    def show_table(self, schema: str | None, name: str | None) -> None:
        if name:
            self.shown_tables.add(((schema or "").lower(), name.lower()))

    def was_shown(
        self, schema: str | None, name: str, owners: Collection[str] = ()
    ) -> bool:
        """Whether a ``retrieve`` result named the table *schema*.*name* is.

        *owners* are the schemas the catalog has a table *name* in. A name
        without a schema, on either side, stands for its one owner. With more
        than one owner it matches only another name without a schema: the
        database's search path picks between them, not this check.
        """
        wanted = name.lower()
        owner_set = {o.lower() for o in owners}
        only = next(iter(owner_set)) if len(owner_set) == 1 else ""
        target = (schema or "").lower() or only
        return any(
            shown == wanted and (s or only) == target for s, shown in self.shown_tables
        )
