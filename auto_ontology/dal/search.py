# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Global search across the catalog and semantic tables.

One query term, ten tables, one ranked list. Three decisions shape the rest:

* **It is a substring match, and only that.** ``contains`` is the sole
  ``text_match_option`` the API offers, so typing ``mount`` must find
  ``total_amount``. That is why the indexes behind this are ``pg_trgm`` GIN
  rather than ``tsvector``: full-text search reaches the front of a token and no
  further, so it would silently stop finding the word it sits inside of.
* **Each field is matched separately, not together.** A hit needs *every*
  token in its name, or *every* token in its description; never some of each.
  Splitting a search across two fields is how "revenue report" starts matching
  a column named ``revenue`` on a table described as a report.
* **Synonyms match whole words instead.** ``unit`` finds the Term whose synonym
  is ``Business Unit``; ``uni`` does not. Substring-matching an alias list
  produces noise the user cannot see the cause of, because the alias that
  matched is not the text on screen.

The label vocabulary is deliberate, not a leftover from the graph. ``label`` is
the API's ``type`` field and the key the frontend tabs results by, so ``Term``
and ``ColumnAttribute`` are part of the response contract -- renaming them here
renames them in the UI.

**Nothing here filters by zone.** Every other read path in ``auto_ontology.dal`` takes a
``zone_ids`` argument -- :func:`auto_ontology.dal.terms.fetch_all_terms` calls it "a hard
authorization boundary" -- and these functions have no such parameter. That is
not a leak today, because every router passes ``zone_ids=None`` and the
filtering is switched off application-wide; the point is that when it is
switched on, this is the module with nowhere to pass it.
"""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy import (
    ARRAY,
    Boolean,
    ColumnElement,
    Select,
    Text,
    and_,
    case,
    cast,
    func,
    literal,
    not_,
    null,
    or_,
    select,
    true,
    union,
    union_all,
)

from auto_ontology.catalog.constants import Labels, TableTypes
from auto_ontology.dal import schema as s
from auto_ontology.dal.column_attribute_reviews import (
    review_status as column_review_status,
    with_review as column_with_review,
)
from auto_ontology.dal.search_filters import (
    ATTRIBUTE_TERM_LINKS,
    LABEL_TAG,
    MODIFIED_TABLES,
    NO_NARROWING,
    SearchNarrowing,
    _term_is_visible,
    attribute_certification_expr,
    modified_search_expr,
)
from auto_ontology.dal.session import store
from auto_ontology.dal.sql_attribute_reviews import (
    review_status as sql_review_status,
    with_review as sql_with_review,
)
from auto_ontology.dal.terms import term_certification_expr
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_PQL_ANALYSIS,
    LABEL_SQL_ATTRIBUTE,
    LABEL_TERM,
)

#: The most hits one list call returns. The count path is deliberately uncapped:
#: the tab badges have to report the real total, not the size of the page.
LIST_LIMIT = 200

#: Not a label of its own -- a view is a ``catalog_table`` row whose
#: ``table_type`` says so. It is a filter key and a count bucket, which is what
#: lets the UI tab tables and views apart while both come from one table.
SEARCH_TYPE_VIEW = "View"

#: Every label that maps to a table of its own, in the order the UI tabs them.
_SEARCH_LABELS = (
    Labels.DB,
    Labels.SCHEMA,
    Labels.TABLE,
    Labels.COLUMN,
    Labels.CUSTOM_ANALYSIS,
    LABEL_TERM,
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_SQL_ATTRIBUTE,
    LABEL_PQL_ANALYSIS,
    LABEL_TAG,
)

SEARCH_OBJECT_TYPES = (*_SEARCH_LABELS, SEARCH_TYPE_VIEW)

#: Which table each label reads from. ``View`` is absent for the reason given on
#: :data:`SEARCH_TYPE_VIEW`; it shares ``catalog_table`` with ``Table``.
SEARCH_TABLES = {
    Labels.DB: s.catalog_database,
    Labels.SCHEMA: s.catalog_schema,
    Labels.TABLE: s.catalog_table,
    Labels.COLUMN: s.catalog_column,
    Labels.CUSTOM_ANALYSIS: s.custom_analysis,
    LABEL_TERM: s.term,
    LABEL_COLUMN_ATTRIBUTE: s.column_attribute,
    LABEL_SQL_ATTRIBUTE: s.sql_attribute,
    LABEL_PQL_ANALYSIS: s.pql_analysis,
    LABEL_TAG: s.tag,
}

#: Labels whose table has no ``description`` column, so there is nothing for
#: ``include_description`` to widen into and nothing for a hit to carry.
#:
#: Only ``tag``, which is a name and its authorship and no prose at all. Held
#: as a set rather than as a branch because two places have to agree about it
#: -- what is matched and what is selected -- and they are in different
#: functions.
_LABELS_WITHOUT_DESCRIPTION = frozenset({LABEL_TAG})

_VIEW_TYPES = (TableTypes.VIEW, TableTypes.MATERIALIZED_VIEW)

#: The one ``tag_target`` column each label's labels live in.
#:
#: Absent for Database, the two analysis kinds and Tag itself, which is not an
#: omission: ``tag_target`` has a column per taggable kind and those four have
#: none, so nothing can carry a tag. :func:`_tag_where` reads the
#: absence as "always untagged" rather than as a missing case -- see the note
#: there.
#:
#: ``View`` is absent for the reason given on :data:`SEARCH_TYPE_VIEW`: it is a
#: ``catalog_table`` row, so a tag on one is a tag on a Table and it shares
#: ``Labels.TABLE``'s column.
_TAG_TARGET_COLUMNS = {
    LABEL_TERM: s.tag_target.c.term_id,
    Labels.SCHEMA: s.tag_target.c.schema_id,
    Labels.TABLE: s.tag_target.c.table_id,
    Labels.COLUMN: s.tag_target.c.column_id,
    LABEL_COLUMN_ATTRIBUTE: s.tag_target.c.column_attribute_id,
    LABEL_SQL_ATTRIBUTE: s.tag_target.c.sql_attribute_id,
}

#: The labels the data filter can reach, and how each one gets to its schema.
#:
#: ``None`` for Table, which holds ``schema_id`` itself; Column has to go
#: through its table to find one. Everything else is absent, which is what
#: :func:`_data_filter_rules_out` reads as "this kind does not live under a
#: schema": a Term or an analysis is not part of any database, so a search
#: narrowed to one has no business returning it.
#:
#: Database and Schema are absent too, and that is the less obvious call. A
#: schema *is* the thing being filtered on rather than something sitting under
#: it, so returning the very schema somebody just ticked tells them nothing
#: they did not already know. The reference implementation takes the same
#: line: its condition admits the ``schema`` label, and then the object-type
#: narrowing beside it drops Schema and Database from the results anyway.
#:
#: ``View`` is absent for the reason given on :data:`SEARCH_TYPE_VIEW`: it is
#: a ``catalog_table`` row and shares ``Labels.TABLE``'s route.
_DATA_SCHEMA_ROUTES = {
    Labels.TABLE: None,
    Labels.COLUMN: s.catalog_table,
}

#: How each attribute kind attaches its last review and reads its effective
#: certification: the raw flag stays set on a definition its source no longer
#: binds, which search must not show as certified.
_ATTRIBUTE_REVIEWS = {
    LABEL_COLUMN_ATTRIBUTE: (column_with_review, column_review_status),
    LABEL_SQL_ATTRIBUTE: (sql_with_review, sql_review_status),
}

# Punctuation that separates tokens rather than belonging to one. Identifiers
# are the thing being searched, so the set is "everything an identifier does not
# contain" -- note `_` is absent, because splitting `total_amount` in two would
# make it match every table with a total and every table with an amount.
#
# `-` is here so `created-at` finds `created_at`, which only works if the two
# halves are matched independently.
_SEPARATORS = (
    "-",
    "\\",
    "/",
    "#",
    "%",
    "*",
    ",",
    '"',
    "$",
    "&",
    "?",
    "!",
    "@",
    "^",
    "<",
    ">",
    "|",
    "+",
    ":",
    ";",
    "~",
    "(",
    ")",
    "{",
    "}",
    "[",
    "]",
)

#: Escape character for the patterns built in :func:`_like_pattern`.
#:
#: ``LIKE`` has wildcards of its own that a search term must not smuggle in, and
#: ``_`` is the one that matters: it is legal in an identifier *and* a
#: single-character wildcard to Postgres, so an unescaped search for ``order_id``
#: would also match ``orderXid``.
_LIKE_ESCAPE = "\\"

_WORD_RE = re.compile(r"[a-z0-9]+")

# Typed NULLs, so every arm of the UNION agrees on a column's type. Postgres
# rejects a bare NULL in a union branch it cannot infer a type for, and these
# are immutable expressions, so one instance each is enough.
_NULL_TEXT = cast(null(), Text)
_NULL_BOOL = cast(null(), Boolean)
_NULL_TEXT_ARRAY = cast(null(), ARRAY(Text))


def is_view_table_type(table_type: str | None) -> bool:
    """True when a table's ``table_type`` should surface as a view."""
    return (table_type or "").lower() in {item.lower() for item in _VIEW_TYPES}


def search_object_type(label: str | None, table_type: str | None = None) -> str | None:
    """Map a label (plus optional ``table_type``) to a search type key.

    Matches the frontend's ``searchObjectTypeFromHit``: every key is a label
    except ``View``, which is a ``Table`` carrying a view ``table_type``.
    """
    if not label:
        return None
    if label == Labels.TABLE and is_view_table_type(table_type):
        return SEARCH_TYPE_VIEW
    return label


def filter_special_characters(input_string: str) -> str:
    """Replace token separators with spaces."""
    out = input_string
    for char in _SEPARATORS:
        if char in out:
            out = out.replace(char, " ")
    return out


def search_tokens(search_term: str) -> list[str]:
    """The tokens a hit must contain, all of them, lowercased.

    ``created-at`` becomes ``["created", "at"]``. Returns ``[]`` when nothing
    searchable survives, which callers read as "match nothing" rather than
    "match everything" -- an empty token list ANDs to true.
    """
    cleaned = filter_special_characters(search_term).lower()
    return cleaned.split()


def synonym_word_tokens(search_term: str) -> list[str]:
    """Alphanumeric tokens for whole-word ``Term.synonyms`` matching.

    ``unit`` matches the synonym ``Business Unit``; ``uni`` does not. Unlike the
    name and description match, synonyms are never matched on a substring.
    """
    cleaned = filter_special_characters(search_term).lower()
    return _WORD_RE.findall(cleaned)


def synonym_matches_tokens(synonym: str, tokens: list[str]) -> bool:
    """True when every token appears as a whole word in *synonym*.

    The Python twin of the regex :func:`_synonym_exists` sends to Postgres. Both
    exist because the database decides which Terms come back and the service
    decides which of their synonyms to show, and a disagreement between the two
    surfaces as a hit with no visible reason for being there.
    """
    if not tokens:
        return False
    text = synonym.lower()
    return all(
        re.search(rf"(^|[^a-z0-9]){re.escape(tok)}([^a-z0-9]|$)", text) is not None
        for tok in tokens
    )


def _like_pattern(token: str) -> str:
    """``%token%``, with LIKE's wildcards escaped out of *token*."""
    escaped = token
    for char in (_LIKE_ESCAPE, "%", "_"):
        escaped = escaped.replace(char, _LIKE_ESCAPE + char)
    return f"%{escaped}%"


def _contains_all(column, tokens: list[str]):
    """*column* contains every token, case-insensitively.

    No tokens is every row: an empty search term is how the Discovery panel
    browses by filter alone, and ``and_()`` over nothing is deprecated.
    """
    if not tokens:
        return true()
    return and_(
        *(column.ilike(_like_pattern(token), escape=_LIKE_ESCAPE) for token in tokens)
    )


def _text_match(table, tokens: list[str], include_description: bool):
    """The whole term in the name, or -- when asked -- the whole term in the
    description.

    ``or_`` of two complete matches, never one match over both columns, for the
    reason in the module docstring.
    """
    match = _contains_all(table.c.name, tokens)
    if not include_description:
        return match
    return or_(match, _contains_all(table.c.description, tokens))


def _match_where(
    label: str,
    tokens: list[str],
    *,
    include_description: bool,
    include_tag_names: bool = False,
    exclude_rule_tag_names: bool = False,
) -> ColumnElement[bool]:
    """Everything the query text is matched against, for one label.

    The single definition of "this row matched", which is what the three read
    paths and the alias branch's negation all have to agree on -- a match
    applied to the list but not to the count puts a number on a tab that the
    page beneath it cannot produce.

    Takes a label rather than a table because every caller has the label in
    hand, and because the one thing this decides -- whether there is a
    description to search -- is a property of the label rather than of the
    text.

    ``include_description`` is dropped for a label with no description column
    rather than raising: a caller asking to search descriptions is asking of
    the whole search, and the one kind that has none is not a reason to refuse
    it -- see :data:`_LABELS_WITHOUT_DESCRIPTION`.
    """
    described = include_description and label not in _LABELS_WITHOUT_DESCRIPTION
    match = _text_match(SEARCH_TABLES[label], tokens, described)
    if include_tag_names and tokens and label in _TAG_TARGET_COLUMNS:
        # An object is also found by the name of a tag it carries, the way a Term is by an alias.
        return or_(
            match,
            _tag_name_match(
                label, tokens, exclude_rule_tag_names=exclude_rule_tag_names
            ),
        )
    return match


def _is_view():
    """``catalog_table`` rows the UI shows under the View tab."""
    return func.lower(func.coalesce(s.catalog_table.c.table_type, "")).in_(
        [item.lower() for item in _VIEW_TYPES]
    )


def fetch_two_part_name_hits(
    database_name: str, owner: str, name: str
) -> list[dict] | None:
    """Exact physical interpretations of owner.name, bounded for disambiguation.

    A table.column spelling is not an instruction to open a schema.table.
    One column witness suffices; two table ids already rule out a unique hit.
    """
    t, sc, db, c = (
        s.catalog_table,
        s.catalog_schema,
        s.catalog_database,
        s.catalog_column,
    )
    tables = t.join(sc, t.c.schema_id == sc.c.id).join(db, sc.c.database_id == db.c.id)
    table_hits = (
        select(
            t.c.id,
            case((_is_view(), SEARCH_TYPE_VIEW), else_=Labels.TABLE).label("label"),
        )
        .select_from(tables)
        .where(
            db.c.name == database_name,
            sc.c.name == owner,
            t.c.name == name,
        )
        .limit(2)
    )
    column_hit = (
        select(c.c.id, literal(Labels.COLUMN).label("label"))
        .select_from(tables.join(c, c.c.table_id == t.c.id))
        .where(db.c.name == database_name, t.c.name == owner, c.c.name == name)
        .limit(1)
    )
    hits = store().query_read(table_hits.union_all(column_hit))
    if hits:
        return [dict(r) for r in hits]
    # A lone component could open a real but misqualified table in ordinary
    # (case-insensitive) search. Never promote that table to an exact hit.
    partial = (
        select(t.c.id)
        .select_from(tables)
        .where(
            db.c.name == database_name,
            func.lower(t.c.name).in_([owner.lower(), name.lower()]),
        )
        .limit(1)
    )
    return [] if store().query_read(partial) else None


def _all_of(*clauses):
    """``and_`` of the clauses that are not ``None``.

    The tag filter is absent from most searches, and every branch below has to
    combine it with its own text match. Spelling that as a conditional append
    at each call site is what this replaces.

    At least one clause has to be real: ``and_()`` over nothing is deprecated
    in SQLAlchemy and every caller here leads with a text match, so the
    optional clauses are the ones that follow.
    """
    return and_(*(clause for clause in clauses if clause is not None))


def _tagged_exists(label: str, tag_ids: list[str] | None):
    """EXISTS a label on this entity -- any label, or one of *tag_ids*.

    ``None`` for *tag_ids* asks whether the entity carries any tag at all,
    which negated is what "untagged" means. One function for both so the
    correlation and the column lookup have a single definition.

    Labels applied by hand and labels applied by a rule are the same rows here:
    a rule's labels are materialised into ``tag_target`` with ``rule_id`` set
    (see :func:`auto_ontology.dal.tags.apply_labels_now_matched`), so nothing
    has to consult the rules to know what an object carries.
    """
    table = SEARCH_TABLES[label]
    column = _TAG_TARGET_COLUMNS[label]
    narrow = () if tag_ids is None else (s.tag_target.c.tag_id.in_(tag_ids),)
    return (
        select(literal(1))
        .select_from(s.tag_target)
        .where(column == table.c.id, *narrow)
        .correlate(table)
        .exists()
    )


def _tag_name_match(
    label: str, tokens: list[str], *, exclude_rule_tag_names: bool
) -> ColumnElement[bool]:
    """EXISTS a tag on this entity whose name contains every token.

    What "Search In Tags" asks for: typing ``PII`` finds the objects labelled
    PII as well as those named for it. One tag has to carry all the tokens,
    which is how the name and description matches treat their column.
    Correlated on the same ``tag_target`` column :func:`_tagged_exists` reads,
    so a label that cannot carry a tag never reaches here.
    """
    table = SEARCH_TABLES[label]
    statement = (
        select(literal(1))
        .select_from(s.tag_target.join(s.tag, s.tag.c.id == s.tag_target.c.tag_id))
        .where(
            _TAG_TARGET_COLUMNS[label] == table.c.id,
            _contains_all(s.tag.c.name, tokens),
        )
        .correlate(table)
    )
    if exclude_rule_tag_names:
        # Rules must not match each other's output: two rules could otherwise
        # keep both labels alive after the original match disappeared.
        statement = statement.where(s.tag_target.c.rule_id.is_(None))
    return statement.exists()


def _tag_where(label: str, tag_ids: list[str], *, include_untagged: bool):
    """This label's rows that pass the tag filter, or ``None`` for no filter.

    *tag_ids* is satisfied by **any** one of them rather than all: a person
    ticking two tags is widening the search, which is also how the count has to
    read it for the tabs to add up.

    *include_untagged* is the ``(blanks)`` option beside the tags, and it is
    unioned onto them rather than replacing them -- "tagged PII, or tagged
    nothing at all" is one selection in the panel and has to be one condition
    here.

    An untaggable label needs no condition when untagged objects are wanted and
    cannot satisfy one otherwise, which is :func:`_tag_filter_rules_out` rather
    than a ``false`` returned from here: a branch that can produce nothing is
    better left out of the union than joined to it and filtered away.
    """
    if not tag_ids and not include_untagged:
        return None
    if label not in _TAG_TARGET_COLUMNS:
        return None
    clauses = []
    if tag_ids:
        clauses.append(_tagged_exists(label, tag_ids))
    if include_untagged:
        clauses.append(not_(_tagged_exists(label, None)))
    return or_(*clauses) if len(clauses) > 1 else clauses[0]


def _tag_filter_rules_out(
    label: str, tag_ids: list[str], *, include_untagged: bool
) -> bool:
    """Whether the tag filter leaves this label nothing to match.

    True only for a label with no ``tag_target`` column when the filter asks
    for tagged objects: Database, the two analysis kinds and Tag carry
    no labels at all, so a search narrowed to a tag has no business scanning
    them.
    They come back as soon as ``(blanks)`` is asked for, since an object that
    cannot be tagged is untagged -- which is the same answer the reference
    implementation gives, where the tags come from an ``optional match`` that
    leaves those kinds with an empty list.
    """
    if not tag_ids and not include_untagged:
        return False
    return label not in _TAG_TARGET_COLUMNS and not include_untagged


def _data_where(label: str, data_ids: list[str]):
    """This label's rows living under one of *data_ids*, or ``None``.

    *data_ids* mixes database ids and schema ids in one list, because the tree
    they are ticked in mixes the two: somebody selects a whole database, or
    picks schemas out of it, and both are the same question -- "is this row
    somewhere below what I chose". Keeping them in one list is also what lets a
    ticked database stay one id rather than being expanded client-side into
    however many schemas it has today, which would go stale the moment one was
    added.

    The two are told apart here rather than by the caller: an id matches if it
    is the row's own schema, or that schema's database. Nothing distinguishes a
    database id from a schema id in the request, and nothing needs to -- the ids
    are unique across both tables, so an id that is neither simply matches
    nothing.

    A Column reaches its schema through its table (see
    :data:`_DATA_SCHEMA_ROUTES`), which is why this is an ``EXISTS`` over a join
    rather than a column test: the filter is about where a row *lives*, and only
    Table knows that about itself.
    """
    if not data_ids or label not in _DATA_SCHEMA_ROUTES:
        return None
    table = SEARCH_TABLES[label]
    through = _DATA_SCHEMA_ROUTES[label]

    source = s.catalog_schema
    if through is None:
        anchor = s.catalog_schema.c.id == table.c.schema_id
    else:
        source = through.join(
            s.catalog_schema, s.catalog_schema.c.id == through.c.schema_id
        )
        anchor = through.c.id == table.c.table_id

    return (
        select(literal(1))
        .select_from(source)
        .where(
            anchor,
            or_(
                s.catalog_schema.c.id.in_(data_ids),
                s.catalog_schema.c.database_id.in_(data_ids),
            ),
        )
        .correlate(table)
        .exists()
    )


def _data_filter_rules_out(label: str, data_ids: list[str]) -> bool:
    """Whether the data filter leaves this label nothing to match.

    True for every kind that does not live under a schema, which is every kind
    but Table, View and Column. The reference implementation spells this as a
    separate narrowing of the requested object types; here it is the same
    ``continue`` the tag filter uses, for the same reason given on
    :func:`_tag_filter_rules_out` -- a branch that can produce nothing is better
    left out of the union than joined to it and filtered away.

    Note what this does *not* do: it never widens. A caller that asked only for
    Terms and also picked a database gets nothing, rather than silently being
    given the tables under it.
    """
    return bool(data_ids) and label not in _DATA_SCHEMA_ROUTES


def _hit_select(
    table,
    label: str,
    *,
    table_type=None,
    certification_status=None,
    synonyms=None,
    synonym_hit=None,
):
    """One branch of the union with a shared result shape.

    Every entity supplies an id and a name; the rest differ by label and
    default to a typed NULL, so the branches stay union-compatible without each
    one restating the columns it has nothing to say about.

    ``description`` is nearly in the first group and not quite: a tag has no
    such column, so it takes the same typed NULL as the rest rather than being
    read off the table. See :data:`_LABELS_WITHOUT_DESCRIPTION`.
    """
    described = label not in _LABELS_WITHOUT_DESCRIPTION
    return select(
        table.c.id.label("id"),
        table.c.name.label("name"),
        (table.c.description if described else _NULL_TEXT).label("description"),
        cast(literal(label), Text).label("label"),
        (_NULL_TEXT if table_type is None else table_type).label("table_type"),
        (_NULL_TEXT if certification_status is None else certification_status).label(
            "certification_status"
        ),
        (_NULL_TEXT_ARRAY if synonyms is None else synonyms).label("synonyms"),
        (_NULL_BOOL if synonym_hit is None else synonym_hit).label("synonym_hit"),
    )


def _attribute_is_visible(label: str):
    """An attribute a Term page can actually focus.

    :func:`_term_is_visible` argument, applied where it holds just as well: an
    attribute has no page of its own, so its only route in the UI is its Term's
    (``/terms?focus=<term>&colAttr=<attr>``). With no visible Term behind it
    there is no ``parent_id`` to build that link from, and the frontend falls
    back to a bare ``/terms`` -- a result that opens onto a list which cannot
    focus the thing the user clicked.

    A Term that is itself hidden is no better than a missing one, so this asks
    for the same Terms :func:`_term_is_visible` does rather than merely for a
    link.
    """
    attribute = SEARCH_TABLES[label]
    link = ATTRIBUTE_TERM_LINKS[label]
    return (
        select(literal(1))
        .select_from(link.join(s.term, s.term.c.id == link.c.term_id))
        .where(link.c.attribute_id == attribute.c.id, _term_is_visible())
        .correlate(attribute)
        .exists()
    )


def _term_select(synonym_tokens: list[str]):
    """The Term branch, before its WHERE clause.

    ``synonym_hit`` is the rank's middle bucket, and it asks the same question
    the service asks when it decides which synonyms to *show*: does one alias
    contain every token as a whole word. Carrying it as a column rather than
    recomputing it over the union keeps the two answers identical -- a Term
    whose aliases have nothing to do with the query must not outrank a
    description hit, or the cap starts dropping the rows the tab still counts.
    """
    return _hit_select(
        s.term,
        LABEL_TERM,
        synonyms=s.term.c.synonyms,
        synonym_hit=_synonym_exists(synonym_tokens) if synonym_tokens else None,
    )


def _synonym_exists(synonym_tokens: list[str]):
    """Whole-word match of every token against one of the Term's synonyms.

    All tokens must land in the *same* synonym, which is what makes searching
    "business unit" find the alias ``Business Unit`` rather than any Term with
    one alias mentioning business and another mentioning units.

    Tokens are ``[a-z0-9]+`` by construction, so they are safe to concatenate
    into a pattern -- there is no regex metacharacter left to escape.
    """
    # ``render_derived`` and not ``alias``: the alias alone emits
    # ``AS syn``, which names the table but leaves its one column called ``syn``
    # too, so ``syn.synonym`` is then an undefined column at runtime. This emits
    # ``AS syn(synonym)``, naming both.
    synonym = (
        func.unnest(s.term.c.synonyms).table_valued("synonym").render_derived("syn")
    )
    return (
        select(literal(1))
        .select_from(synonym)
        .where(
            and_(
                *(
                    func.lower(synonym.c.synonym).op("~")(
                        f"(^|[^a-z0-9]){token}([^a-z0-9]|$)"
                    )
                    for token in synonym_tokens
                )
            )
        )
        .correlate(s.term)
        .exists()
    )


def _synonym_term_select(
    synonym_tokens: list[str],
    object_types: set[str],
    *,
    tokens: list[str],
    include_description: bool,
    include_tag_names: bool = False,
    exclude_rule_tag_names: bool = False,
    tag_ids: list[str],
    include_untagged: bool,
    data_ids: list[str],
    narrow: SearchNarrowing = NO_NARROWING,
):
    """Visible Terms reached *only* by their synonyms, or ``None``.

    Kept out of the main union so it is not competing for the list cap: a Term
    whose *name* looks nothing like the query is exactly the hit a user typing
    an alias is looking for, and it must not be sliced away by 200 name matches.

    "Only" is the negated :func:`_match_where` -- the *same* match the main
    branch was given, or the two stop being disjoint the moment one of them
    is widened. That disjointness is what makes this branch, rather than an
    overlapping copy of the Term branch of :func:`_hit_selects`. Two things
    follow. The count's ``UNION`` stops depending on both branches building a
    byte-identical row for the ``DISTINCT`` to collapse, and the list's cap in
    :func:`fetch_global_search` gets spent on Terms that are not already in the
    page rather than on duplicates of it.

    ``coalesce`` is load-bearing, not defensive. ``description`` is nullable, so
    an unmatched name over a NULL description leaves :func:`_text_match` NULL
    rather than false -- and ``NOT NULL`` is NULL, which a WHERE clause drops.
    Without it, every alias-only Term that has no description disappears.

    The tag filter applies here too, and has to: this branch is a second route
    to a Term, not an exemption from the narrowing -- a search for the tag PII
    that returned untagged Terms because an alias matched would be reporting
    hits its own count does not include.

    The data filter ends the branch outright rather than narrowing it, for the
    same reason it ends the Term branch of :func:`_hit_selects`: a Term does
    not live under a schema, so a search confined to one cannot return Terms
    however they were reached.
    """
    if LABEL_TERM not in object_types or not synonym_tokens:
        return None
    if _data_filter_rules_out(LABEL_TERM, data_ids):
        return None
    if narrow.rules_out(LABEL_TERM):
        return None
    aliased = _term_select(synonym_tokens).where(
        _term_is_visible(),
        _synonym_exists(synonym_tokens),
        not_(
            func.coalesce(
                _match_where(
                    LABEL_TERM,
                    tokens,
                    include_description=include_description,
                    include_tag_names=include_tag_names,
                    exclude_rule_tag_names=exclude_rule_tag_names,
                ),
                False,
            )
        ),
    )
    tagged = _tag_where(LABEL_TERM, tag_ids, include_untagged=include_untagged)
    narrowed = narrow.where(LABEL_TERM)
    if narrowed is not None:
        aliased = aliased.where(narrowed)
    return aliased if tagged is None else aliased.where(tagged)


def _table_where(
    tokens: list[str],
    object_types: set[str],
    *,
    include_description: bool,
    include_tag_names: bool = False,
    exclude_rule_tag_names: bool = False,
) -> ColumnElement[bool]:
    """The ``catalog_table`` filter, which serves two tabs from one table."""
    wants_table = Labels.TABLE in object_types
    wants_view = SEARCH_TYPE_VIEW in object_types
    match = _match_where(
        Labels.TABLE,
        tokens,
        include_description=include_description,
        include_tag_names=include_tag_names,
        exclude_rule_tag_names=exclude_rule_tag_names,
    )
    if wants_table and wants_view:
        return match
    return and_(match, _is_view() if wants_view else ~_is_view())


def _hit_selects(
    tokens: list[str],
    object_types: set[str],
    *,
    include_description: bool,
    include_tag_names: bool = False,
    exclude_rule_tag_names: bool = False,
    synonym_tokens: list[str],
    tag_ids: list[str],
    include_untagged: bool,
    data_ids: list[str],
    narrow: SearchNarrowing = NO_NARROWING,
) -> list[Any]:
    """One select per requested entity, ready to be unioned."""
    selects: list[Any] = []

    for label in _SEARCH_LABELS:
        table = SEARCH_TABLES[label]

        if label == Labels.TABLE:
            # Handled below with View, which shares this table.
            continue

        if label not in object_types:
            continue

        if _tag_filter_rules_out(label, tag_ids, include_untagged=include_untagged):
            continue

        if _data_filter_rules_out(label, data_ids):
            continue

        if narrow.rules_out(label):
            continue

        tagged = _tag_where(label, tag_ids, include_untagged=include_untagged)
        located = _data_where(label, data_ids)
        narrowed = narrow.where(label)
        match = _match_where(
            label,
            tokens,
            include_description=include_description,
            include_tag_names=include_tag_names,
            exclude_rule_tag_names=exclude_rule_tag_names,
        )

        if label == LABEL_TERM:
            selects.append(
                _term_select(synonym_tokens).where(
                    _term_is_visible(),
                    _all_of(match, tagged, located, narrowed),
                )
            )
            continue

        if label in ATTRIBUTE_TERM_LINKS:
            with_review, review_status = _ATTRIBUTE_REVIEWS[label]
            selects.append(
                _hit_select(
                    table,
                    label,
                    certification_status=attribute_certification_expr(review_status()),
                )
                .select_from(with_review(table))
                .where(
                    _attribute_is_visible(label),
                    _all_of(match, tagged, located, narrowed),
                )
            )
            continue

        selects.append(
            _hit_select(table, label).where(_all_of(match, tagged, located, narrowed))
        )

    if (
        Labels.TABLE in object_types or SEARCH_TYPE_VIEW in object_types
    ) and not narrow.rules_out(Labels.TABLE):
        selects.append(
            _hit_select(
                s.catalog_table,
                Labels.TABLE,
                table_type=s.catalog_table.c.table_type,
            ).where(
                _all_of(
                    _table_where(
                        tokens,
                        object_types,
                        include_description=include_description,
                        include_tag_names=include_tag_names,
                        exclude_rule_tag_names=exclude_rule_tag_names,
                    ),
                    _tag_where(
                        Labels.TABLE, tag_ids, include_untagged=include_untagged
                    ),
                    _data_where(Labels.TABLE, data_ids),
                    narrow.where(Labels.TABLE),
                )
            )
        )

    return selects


def _crumb(row: dict[str, Any], prefix: str, label: str) -> dict[str, Any] | None:
    """One breadcrumb hop, or ``None`` when the join produced no parent."""
    name = row.get(f"{prefix}_name")
    if not name:
        return None
    return {"id": row.get(f"{prefix}_id"), "name": name, "type": label}


def _catalog_breadcrumbs(ids_by_label: dict[str, list[str]]) -> dict[str, list[dict]]:
    """Ancestor paths for Column, Table/View and Schema hits.

    One query per level rather than per hit: a search returning 200 columns from
    the same table would otherwise walk the same three parents 200 times.
    """
    out: dict[str, list[dict]] = {}

    schema_to_db = s.catalog_schema.join(
        s.catalog_database, s.catalog_database.c.id == s.catalog_schema.c.database_id
    )
    db_crumb = (
        s.catalog_database.c.id.label("db_id"),
        s.catalog_database.c.name.label("db_name"),
    )
    schema_crumb = (
        s.catalog_schema.c.id.label("schema_id"),
        s.catalog_schema.c.name.label("schema_name"),
    )
    table_crumb = (
        s.catalog_table.c.id.label("table_id"),
        s.catalog_table.c.name.label("table_name"),
    )

    column_ids = ids_by_label.get(Labels.COLUMN, [])
    if column_ids:
        for row in store().query_read(
            select(s.catalog_column.c.id, *db_crumb, *schema_crumb, *table_crumb)
            .select_from(
                s.catalog_column.join(
                    s.catalog_table,
                    s.catalog_table.c.id == s.catalog_column.c.table_id,
                ).join(
                    schema_to_db,
                    s.catalog_schema.c.id == s.catalog_table.c.schema_id,
                )
            )
            .where(s.catalog_column.c.id.in_(column_ids))
        ):
            out[row["id"]] = [
                crumb
                for crumb in (
                    _crumb(row, "db", Labels.DB),
                    _crumb(row, "schema", Labels.SCHEMA),
                    _crumb(row, "table", Labels.TABLE),
                )
                if crumb is not None
            ]

    table_ids = ids_by_label.get(Labels.TABLE, [])
    if table_ids:
        for row in store().query_read(
            select(s.catalog_table.c.id, *db_crumb, *schema_crumb)
            .select_from(
                s.catalog_table.join(
                    schema_to_db, s.catalog_schema.c.id == s.catalog_table.c.schema_id
                )
            )
            .where(s.catalog_table.c.id.in_(table_ids))
        ):
            out[row["id"]] = [
                crumb
                for crumb in (
                    _crumb(row, "db", Labels.DB),
                    _crumb(row, "schema", Labels.SCHEMA),
                )
                if crumb is not None
            ]

    schema_ids = ids_by_label.get(Labels.SCHEMA, [])
    if schema_ids:
        for row in store().query_read(
            select(s.catalog_schema.c.id, *db_crumb)
            .select_from(schema_to_db)
            .where(s.catalog_schema.c.id.in_(schema_ids))
        ):
            crumb = _crumb(row, "db", Labels.DB)
            out[row["id"]] = [crumb] if crumb is not None else []

    return out


def _attribute_breadcrumbs(ids_by_label: dict[str, list[str]]) -> dict[str, list[dict]]:
    """The Term each attribute is a property of.

    An attribute linked to several Terms shows the lowest-id one. Which Term
    wins is arbitrary either way; ordering makes it the *same* arbitrary answer
    on every call, instead of one that moves between requests.

    Hidden Terms are excluded, matching :func:`_attribute_is_visible`. Without
    that, an attribute linked to both a hidden Term and a visible one would
    pass the filter and then crumb to the hidden one whenever it held the lower
    id, which is the dead link the filter exists to prevent.
    """
    out: dict[str, list[dict]] = {}
    for label, link in ATTRIBUTE_TERM_LINKS.items():
        ids = ids_by_label.get(label, [])
        if not ids:
            continue
        for row in store().query_read(
            select(
                link.c.attribute_id,
                s.term.c.id.label("term_id"),
                s.term.c.name.label("term_name"),
            )
            .select_from(link.join(s.term, s.term.c.id == link.c.term_id))
            .where(link.c.attribute_id.in_(ids), _term_is_visible())
            .order_by(link.c.attribute_id, s.term.c.id)
        ):
            if row["attribute_id"] in out:
                continue
            crumb = _crumb(row, "term", LABEL_TERM)
            out[row["attribute_id"]] = [crumb] if crumb is not None else []
    return out


def _list_rank(
    name_col: Any, synonym_hit_col: Any, tokens: list[str]
) -> tuple[Any, Any, Any]:
    """ORDER BY for the list cap: name hit, then synonym hit, then shorter name.

    Mirrors ``auto_ontology.server.search.service.rank_key`` so LIMIT keeps the same 200
    rows that Python would have picked from the full match set. Without this,
    Postgres fills the cap from the first UNION ALL branches (Column before
    Table/View) and the later ranking only reorders that arbitrary subset.
    ``id`` is appended by the caller so equal ranks stay stable across plans.

    Mirroring is the whole point, so both the bucket and the tiebreak have to
    be the service's: ``synonym_hit`` rather than "has any alias" (see
    :func:`_term_select`), and ``C`` rather than the database collation, which
    orders equal-length names by locale rules Python's ``str`` does not share.
    """
    name = func.lower(func.coalesce(name_col, ""))
    if not tokens:
        # No text to rank by (browsing by filter alone): A to Z by name, the
        # same order the service's ``rank_key`` gives an empty term.
        return (literal(0), literal(0), name.collate("C"))
    name_hit = _contains_all(name_col, tokens)
    return (
        case((name_hit, 0), (func.coalesce(synonym_hit_col, False), 1), else_=2),
        func.length(name),
        name.collate("C"),
    )


#: Hits that show their own owner. Columns and attributes show the owner of
#: their table or Term instead, as they do on their detail pages.
_HIT_OWNER_TABLES = {
    Labels.DB: s.catalog_database,
    Labels.SCHEMA: s.catalog_schema,
    Labels.TABLE: s.catalog_table,
    Labels.CUSTOM_ANALYSIS: s.custom_analysis,
    LABEL_TERM: s.term,
    LABEL_PQL_ANALYSIS: s.pql_analysis,
}


def _hit_meta(
    ids_by_label: dict[str, list[str]], crumbs: dict[str, list[dict]]
) -> dict[str, dict[str, Any]]:
    """The owner, last edit and tags of each hit, for its card.

    ``modified`` is when a person last saved the object, null when nobody has.
    ``owner_id`` is the object's own, or for a column the table's and for a
    column or SQL attribute its Term's. ``tags`` are the labels on it, by name; only
    the kinds that can carry a tag have any. One query per table and per
    level, as in :func:`_catalog_breadcrumbs`, never one per hit.
    """
    meta: dict[str, dict[str, Any]] = {}

    def entry(hit_id: str) -> dict[str, Any]:
        return meta.setdefault(hit_id, {"modified": None, "owner_id": None, "tags": []})

    for label, ids in ids_by_label.items():
        owner_table = _HIT_OWNER_TABLES.get(label)
        modified_table = MODIFIED_TABLES.get(label)
        table = owner_table if owner_table is not None else modified_table
        if table is None or not ids:
            continue
        columns = [table.c.id]
        if owner_table is not None:
            columns.append(table.c.owner_id)
        if modified_table is not None:
            columns.append(modified_search_expr(label).label("modified"))
        for row in store().query_read(select(*columns).where(table.c.id.in_(ids))):
            item = entry(row["id"])
            if owner_table is not None:
                item["owner_id"] = row["owner_id"]
            if modified_table is not None and row["modified"] is not None:
                item["modified"] = row["modified"].isoformat()

    # Resolve owners through the same parents the cards link to in their breadcrumbs.
    inherited = (
        ((Labels.COLUMN,), Labels.TABLE, s.catalog_table),
        (ATTRIBUTE_TERM_LINKS, LABEL_TERM, s.term),
    )
    for labels, parent_label, parent_table in inherited:
        parent_of: dict[str, str] = {}
        for label in labels:
            for hit_id in ids_by_label.get(label, []):
                for crumb in crumbs.get(hit_id, []):
                    if crumb["type"] == parent_label and crumb.get("id"):
                        parent_of[hit_id] = crumb["id"]
        if not parent_of:
            continue
        owners = {
            row["id"]: row["owner_id"]
            for row in store().query_read(
                select(parent_table.c.id, parent_table.c.owner_id).where(
                    parent_table.c.id.in_(set(parent_of.values()))
                )
            )
        }
        for hit_id, parent_id in parent_of.items():
            entry(hit_id)["owner_id"] = owners.get(parent_id)

    for label, column in _TAG_TARGET_COLUMNS.items():
        ids = ids_by_label.get(label, [])
        if not ids:
            continue
        for row in store().query_read(
            select(
                column.label("target_id"),
                s.tag.c.id.label("tag_id"),
                s.tag.c.name.label("tag_name"),
            )
            .select_from(s.tag_target.join(s.tag, s.tag.c.id == s.tag_target.c.tag_id))
            .where(column.in_(ids))
            .order_by(s.tag.c.name, s.tag.c.id)
        ):
            tags = entry(row["target_id"])["tags"]
            if all(tag["id"] != row["tag_id"] for tag in tags):
                tags.append({"id": row["tag_id"], "name": row["tag_name"]})

    return meta


def _with_breadcrumbs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enrich displayed hits and preserve the legacy ``certified`` field."""
    ids_by_label: dict[str, list[str]] = {}
    for row in rows:
        ids_by_label.setdefault(row["label"], []).append(row["id"])

    crumbs = _catalog_breadcrumbs(ids_by_label) | _attribute_breadcrumbs(ids_by_label)
    meta = _hit_meta(ids_by_label, crumbs)

    # Roll up only the Terms selected for the page, not all name/alias matches.
    # The filter uses the same expression when it needs the status to match.
    term_statuses = {}
    if term_ids := ids_by_label.get(LABEL_TERM):
        term_statuses = {
            row["id"]: row["status"]
            for row in store().query_read(
                select(s.term.c.id, term_certification_expr().label("status")).where(
                    s.term.c.id.in_(term_ids)
                )
            )
        }

    out: list[dict[str, Any]] = []
    for row in rows:
        status = row["certification_status"]
        if row["label"] == LABEL_TERM:
            status = term_statuses.get(row["id"])
        certified = status
        if row["label"] in ATTRIBUTE_TERM_LINKS:
            certified = status == "certified"
        out.append(
            {
                "id": row["id"],
                "name": row["name"],
                "description": row["description"],
                "label": row["label"],
                "table_type": row["table_type"],
                "certified": certified,
                "certification_status": status,
                "breadcrumbs": crumbs.get(row["id"], []),
                "synonyms": row["synonyms"] or [],
                "modified": meta.get(row["id"], {}).get("modified"),
                "owner_id": meta.get(row["id"], {}).get("owner_id"),
                "tags": meta.get(row["id"], {}).get("tags", []),
            }
        )
    return out


def fetch_global_search(
    tokens: list[str],
    object_types: set[str],
    *,
    include_description: bool,
    include_tag_names: bool = False,
    exclude_rule_tag_names: bool = False,
    synonym_tokens: list[str] | None = None,
    tag_ids: list[str] | None = None,
    include_untagged: bool = False,
    data_ids: list[str] | None = None,
    narrow: SearchNarrowing = NO_NARROWING,
    limit: int = LIST_LIMIT,
    synonym_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Enriched hits for *tokens*, plus the Terms reached only by its synonyms.

    Two statements rather than one, capped independently, because an alias-only
    Term has to survive a page full of name matches. The service re-ranks the
    combination and cuts it back to *limit*.

    The text match takes its *limit* rows **after** ranking. An unordered
    ``LIMIT`` over the union fills the page from whichever branches come first
    -- Database, Schema, Column -- and can leave Table and View out of the list
    while their tabs still count them. Ranking first gives up the early exit
    that unordered ``LIMIT`` allowed: Postgres now reads the whole match set to
    sort it, and for a two-character query (see ``MIN_SEARCH_LENGTH``, which
    documents why those are not indexable) that is a sequential scan of all
    ten tables. The trade is deliberate -- a correct page for a slower worst
    case.

    *synonym_limit* caps the alias branch, which is otherwise as long as the
    catalog has Terms whose aliases match. The service seats only a bounded
    number of them, and every row past that bound costs a breadcrumb lookup and
    a normalisation to be discarded. ``None`` leaves it uncapped.
    """
    if not object_types:
        return []

    narrow = narrow.with_owner_directory()
    selects = _hit_selects(
        tokens,
        object_types,
        include_description=include_description,
        include_tag_names=include_tag_names,
        exclude_rule_tag_names=exclude_rule_tag_names,
        synonym_tokens=synonym_tokens or [],
        tag_ids=tag_ids or [],
        include_untagged=include_untagged,
        data_ids=data_ids or [],
        narrow=narrow,
    )
    # ``union_all``: each branch reads a different table, so no row can appear
    # in two of them, and paying for a DISTINCT over 200 rows with an array
    # column buys nothing. The alias branch cannot overlap either -- it excludes
    # the text match by construction -- so the id pass below is a guard against
    # a future branch, not a correction of these.
    rows: list[dict[str, Any]] = []
    if selects:
        hits = union_all(*selects).subquery()
        rows = store().query_read(
            select(hits)
            .order_by(*_list_rank(hits.c.name, hits.c.synonym_hit, tokens), hits.c.id)
            .limit(limit)
        )

    synonym_select = _synonym_term_select(
        synonym_tokens or [],
        object_types,
        tokens=tokens,
        include_description=include_description,
        include_tag_names=include_tag_names,
        exclude_rule_tag_names=exclude_rule_tag_names,
        tag_ids=tag_ids or [],
        include_untagged=include_untagged,
        data_ids=data_ids or [],
        narrow=narrow,
    )
    if synonym_select is not None:
        if synonym_limit is not None:
            # Same rank as the page it is about to compete for, so the rows kept
            # are the ones the service would have seated anyway. Every row here
            # is an alias hit, so the bucket is constant and this reduces to the
            # shorter name -- but going through `_list_rank` keeps one answer to
            # "which hit ranks higher" instead of two that can drift.
            aliases = synonym_select.subquery()
            synonym_select = (
                select(aliases)
                .order_by(
                    *_list_rank(aliases.c.name, aliases.c.synonym_hit, tokens),
                    aliases.c.id,
                )
                .limit(synonym_limit)
            )
        rows += store().query_read(synonym_select)

    seen: set[str] = set()
    unique = [row for row in rows if not (row["id"] in seen or seen.add(row["id"]))]
    return _with_breadcrumbs(unique)


def count_global_search(
    tokens: list[str],
    object_types: set[str],
    *,
    include_description: bool,
    include_tag_names: bool = False,
    synonym_tokens: list[str] | None = None,
    tag_ids: list[str] | None = None,
    include_untagged: bool = False,
    data_ids: list[str] | None = None,
    narrow: SearchNarrowing = NO_NARROWING,
) -> dict[str, int]:
    """Hit counts by object type, uncapped.

    ``UNION`` rather than ``UNION ALL``: a Term matching both its name and a
    synonym is one hit, and counting it twice puts a number on the tab that the
    list beneath it cannot produce. :func:`_synonym_term_select` excludes the
    text match, so the two branches cannot emit that Term twice in the first
    place. The ``DISTINCT`` stays because it costs nothing at this row count and
    the guarantee it used to provide now lives in another function.
    """
    if not object_types:
        return {}

    narrow = narrow.with_owner_directory()
    selects = _hit_selects(
        tokens,
        object_types,
        include_description=include_description,
        include_tag_names=include_tag_names,
        synonym_tokens=synonym_tokens or [],
        tag_ids=tag_ids or [],
        include_untagged=include_untagged,
        data_ids=data_ids or [],
        narrow=narrow,
    )
    synonym_select = _synonym_term_select(
        synonym_tokens or [],
        object_types,
        tokens=tokens,
        include_description=include_description,
        include_tag_names=include_tag_names,
        tag_ids=tag_ids or [],
        include_untagged=include_untagged,
        data_ids=data_ids or [],
        narrow=narrow,
    )
    if synonym_select is not None:
        selects.append(synonym_select)
    if not selects:
        return {}

    hits = union(*selects).subquery()
    rows = store().query_read(
        select(hits.c.label, hits.c.table_type, func.count().label("count")).group_by(
            hits.c.label, hits.c.table_type
        )
    )

    out: dict[str, int] = {}
    for row in rows:
        key = search_object_type(row["label"], row["table_type"])
        if not key:
            continue
        out[key] = out.get(key, 0) + int(row["count"])
    return out


def matching_id_selects(
    tokens: list[str],
    object_types: set[str],
    *,
    include_description: bool,
    include_tag_names: bool = False,
    exclude_rule_tag_names: bool = False,
    synonym_tokens: list[str] | None = None,
    tag_ids: list[str] | None = None,
    include_untagged: bool = False,
    data_ids: list[str] | None = None,
    narrow: SearchNarrowing = NO_NARROWING,
) -> dict[str, Select]:
    """The same match as the list, as one ``SELECT id`` per label — unexecuted.

    The third path through this module, beside the list and the count, and the
    one a *rule* replays. A rule labels everything its search finds, so it needs
    neither of the other two: the list is capped at :data:`LIST_LIMIT`, which
    would stop a rule at 200 objects however far the catalog had grown, and the
    count says how many there are without saying which.

    Statements rather than rows, because the caller does not want the rows
    either. ``auto_ontology.dal.tags.apply_labels_now_matched`` embeds these in an
    ``INSERT ... SELECT`` and a ``DELETE``, so a rule matching fifty thousand
    columns moves no id into Python and back — Postgres reads the match and
    writes the labels without the result set ever leaving it. That is also why
    they are keyed by label: ``tag_target`` has a column per kind, so each kind
    is its own statement whichever way it is used.

    Uncapped *and* unranked. The rank exists to decide which rows survive the
    cap (see :func:`_list_rank`), and with no cap there is nothing for it to
    decide -- so dropping it is not a shortcut but the absence of a question.
    It is also what makes this cheaper than the list it mirrors: ``ORDER BY``
    is what forces Postgres to read the whole match set before returning
    anything, and without it these stream.

    Only ``id`` is selected, for the same reason: a label needs something to
    point at and nothing else. The list's other columns -- name,
    description, the synonym array -- exist to be rendered, and the breadcrumb
    lookups that follow them in :func:`_with_breadcrumbs` are per-hit work this
    path never does.

    Terms reached only by an alias are folded in with ``or_`` rather than
    branched off as :func:`_synonym_term_select` does. That branch is separate
    so it cannot be evicted from the page by 200 name matches; no page, no
    eviction, and one disjunction is the same set of Terms in one statement.

    ``View`` shares ``Labels.TABLE``'s key, because it shares its table: a view
    is a ``catalog_table`` row whose ``table_type`` says so, and a tag applied
    to one is a tag on a Table. :func:`_table_where` already decides which of
    the two tabs the caller asked for.

    Rule replay requires text. Its tag-name match ignores labels applied by
    any rule, just like the list search used when first applying a rule.
    """
    if not tokens or not object_types:
        return {}

    narrow = narrow.with_owner_directory()
    aliases = synonym_tokens or []
    tags = tag_ids or []
    data = data_ids or []
    selects: dict[str, Select] = {}

    for label in _SEARCH_LABELS:
        if label == Labels.TABLE:
            # Handled below with View, which shares this table.
            continue
        if label not in object_types:
            continue
        if _tag_filter_rules_out(label, tags, include_untagged=include_untagged):
            continue
        if _data_filter_rules_out(label, data):
            continue
        if narrow.rules_out(label):
            continue

        table = SEARCH_TABLES[label]
        match = _match_where(
            label,
            tokens,
            include_description=include_description,
            include_tag_names=include_tag_names,
            exclude_rule_tag_names=exclude_rule_tag_names,
        )
        tagged = _tag_where(label, tags, include_untagged=include_untagged)
        located = _data_where(label, data)
        narrowed = narrow.where(label)

        if label == LABEL_TERM:
            if aliases:
                match = or_(match, _synonym_exists(aliases))
            selects[label] = select(table.c.id).where(
                _term_is_visible(), _all_of(match, tagged, located, narrowed)
            )
        elif label in ATTRIBUTE_TERM_LINKS:
            statement = select(table.c.id)
            if narrow.needs_review_join:
                # Certification reads the attribute's last review.
                statement = statement.select_from(_ATTRIBUTE_REVIEWS[label][0](table))
            selects[label] = statement.where(
                _attribute_is_visible(label), _all_of(match, tagged, located, narrowed)
            )
        else:
            selects[label] = select(table.c.id).where(
                _all_of(match, tagged, located, narrowed)
            )

    if (
        Labels.TABLE in object_types or SEARCH_TYPE_VIEW in object_types
    ) and not narrow.rules_out(Labels.TABLE):
        selects[Labels.TABLE] = select(s.catalog_table.c.id).where(
            _all_of(
                _table_where(
                    tokens,
                    object_types,
                    include_description=include_description,
                    include_tag_names=include_tag_names,
                    exclude_rule_tag_names=exclude_rule_tag_names,
                ),
                _tag_where(Labels.TABLE, tags, include_untagged=include_untagged),
                _data_where(Labels.TABLE, data),
                narrow.where(Labels.TABLE),
            )
        )

    return selects
