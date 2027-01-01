# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Global-search orchestration: validate, query, rank."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from sqlalchemy import Select

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal import search as search_dal
from auto_ontology.dal.search_filters import (
    NarrowingError,
    SearchNarrowing,
    parse_narrowing,
)
from auto_ontology.infra.feature_flags import is_flag_enabled
from auto_ontology.semantic.constants import LABEL_COLUMN_ATTRIBUTE, LABEL_SQL_ATTRIBUTE
from auto_ontology.server.search.constants import (
    MIN_SEARCH_LENGTH,
    TEXT_MATCH_CONTAINS,
    UNTAGGED_FILTER_VALUE,
)

_PARENT_FROM_LAST_CRUMB = {Labels.COLUMN, LABEL_COLUMN_ATTRIBUTE, LABEL_SQL_ATTRIBUTE}


class SearchValidationError(ValueError):
    """Caller sent an unsupported match option or object type."""


#: The feature flag each analysis kind lives behind. While it is off the kind
#: is not searched, so a hit can never lead to a page that is not there.
_FLAG_FOR_TYPE = {
    Labels.CUSTOM_ANALYSIS: "custom_analysis_enabled",
    search_dal.LABEL_PQL_ANALYSIS: "kumo_prediction_enabled",
}


def _disabled_types() -> set[str]:
    """Object types whose feature flag is off."""
    return {kind for kind, flag in _FLAG_FOR_TYPE.items() if not is_flag_enabled(flag)}


def resolve_object_types(objects: list[str] | None) -> set[str]:
    """Return the object types to search; empty/None means all of them.

    Kinds behind a feature flag that is off are left out either way, so asking
    for one of them by name searches nothing rather than failing.
    """
    allowed = set(search_dal.SEARCH_OBJECT_TYPES)
    if not objects:
        return allowed - _disabled_types()
    unknown = sorted({item for item in objects if item not in allowed})
    if unknown:
        raise SearchValidationError(
            f"Unsupported search object type(s): {', '.join(unknown)}"
        )
    return set(objects) - _disabled_types()


def rank_key(search_term: str) -> Any:
    """Sort key: name contains every token, then synonym whole-word, then shorter names.

    Matching is per-token (``created-at`` → ``created`` and ``at``), so the
    name bucket must be too: the raw query as one needle would never be a
    substring of ``created_at`` and every hit would sort by length alone.

    The middle bucket reads as "has any alias" and is not one. By the time a row
    reaches here :func:`_normalize_item` has replaced ``synonyms`` with
    :func:`_matching_synonyms` of it, so a non-empty list means an alias matched
    *this* query. That is what makes this agree with ``search._list_rank``,
    which asks Postgres for ``synonym_hit`` and not for the presence of aliases:
    ranking a Term by aliases it merely has would put every aliased Term above
    every description hit, and the cap would then drop rows the count tab still
    reports.
    """
    tokens = search_dal.search_tokens(search_term)

    def _key(item: dict[str, Any]) -> tuple[int, int, str]:
        name = (item.get("name") or "").lower()
        if not tokens:
            # Browsing by filter alone: nothing was typed, so no hit is closer
            # than another and relevance has nothing to say. A to Z by name.
            return (0, 0, name)
        if tokens and all(token in name for token in tokens):
            bucket = 0
        elif item.get("synonyms"):
            bucket = 1
        else:
            bucket = 2
        return (bucket, len(name), name)

    return _key


#: The largest share of one page the synonym rescue may claim.
#:
#: The rescue evicts from the worst-ranked end first, and every swap it makes is
#: a name or description hit the user loses. Unbounded -- and the set of Terms
#: an alias reaches is unbounded, which is why the DAL is asked to stop at this
#: many -- a query matching a few hundred of them walks the page down to index 0
#: and takes the exact name match with it.
_SYNONYM_RESCUE_SHARE = 0.1


def _synonym_rescue_budget(limit: int) -> int:
    """How many alias-only Terms one page of *limit* rows may seat.

    Read twice -- once to tell the DAL how many to fetch, once to bound the
    eviction in :func:`_fit_list_limit` -- and it has to be one definition.
    Fetching more than can be seated spends a breadcrumb lookup and a
    normalisation on rows that are then thrown away; fetching fewer under-fills
    the rescue, and does it silently, because a short page and a page with
    nothing left to rescue look identical from here.
    """
    return max(1, int(limit * _SYNONYM_RESCUE_SHARE))


def _name_key(item: dict[str, Any]) -> tuple[str, str]:
    """A to Z by name, ``id`` breaking ties so the order is stable."""
    return ((item.get("name") or "").lower(), str(item.get("id") or ""))


def _fit_list_limit(
    items: list[dict[str, Any]], *, search_term: str
) -> list[dict[str, Any]]:
    """Cap the ranked list at ``LIST_LIMIT`` without dropping synonym-only Terms.

    Fulltext already filled the 200 slots with name/description hits, so a
    Term that matched only via ``synonyms`` would otherwise be sliced away
    on the All tab even though the count tab still includes it.

    Rescuing them costs a name hit each, so it is bounded by
    :func:`_synonym_rescue_budget` -- aliases stay visible without becoming the
    whole page. The DAL is capped at the same number, so ``extras`` is normally
    already that short; the slice is what keeps the bound true of any caller,
    including one that passes no ``synonym_limit``.
    """
    key = rank_key(search_term)
    items.sort(key=key)
    limit = search_dal.LIST_LIMIT
    if len(items) <= limit:
        return items
    kept = items[:limit]
    kept_ids = {item["id"] for item in kept}
    extras = [
        item
        for item in items[limit:]
        if item.get("synonyms") and item["id"] not in kept_ids
    ]
    if not extras:
        return kept
    replaceable = [index for index, item in enumerate(kept) if not item.get("synonyms")]
    for extra in extras[: _synonym_rescue_budget(limit)]:
        if not replaceable:
            break
        kept[replaceable.pop()] = extra
    kept.sort(key=key)
    return kept


def _normalize_crumb(crumb: dict[str, Any]) -> dict[str, Any] | None:
    if not crumb.get("name"):
        return None
    out: dict[str, Any] = {
        "name": crumb.get("name"),
        "type": crumb.get("type"),
    }
    crumb_id = crumb.get("id")
    if crumb_id:
        out["id"] = crumb_id
    return out


def _matching_synonyms(row: dict[str, Any], synonym_tokens: list[str]) -> list[str]:
    out: list[str] = []
    for raw in row.get("synonyms") or []:
        if not isinstance(raw, str) or raw in out:
            continue
        if search_dal.synonym_matches_tokens(raw, synonym_tokens):
            out.append(raw)
    return out


def _normalize_item(
    row: dict[str, Any], *, synonym_tokens: list[str]
) -> dict[str, Any]:
    crumbs: list[dict[str, Any]] = []
    for crumb in row.get("breadcrumbs") or []:
        if not isinstance(crumb, dict):
            continue
        normalized = _normalize_crumb(crumb)
        if normalized is not None:
            crumbs.append(normalized)
    parent_id = None
    if crumbs and row.get("label") in _PARENT_FROM_LAST_CRUMB:
        parent_id = crumbs[-1].get("id")
    return {
        "id": row.get("id"),
        "name": row.get("name"),
        "type": row.get("label"),
        "table_type": row.get("table_type"),
        "description": row.get("description"),
        "certified": row.get("certified"),
        "certification_status": row.get("certification_status"),
        "parent_id": parent_id,
        "breadcrumbs": crumbs,
        "synonyms": _matching_synonyms(row, synonym_tokens),
        "modified": row.get("modified"),
        "owner_id": row.get("owner_id"),
        "tags": row.get("tags") or [],
    }


def resolve_tag_filter(tags: list[str] | None) -> tuple[list[str], bool]:
    """Split ``filters.tags`` into tag ids and the ``(blanks)`` sentinel.

    The wire format is one list because the control is one picker -- see
    :data:`UNTAGGED_FILTER_VALUE` -- and the DAL takes the two apart because
    they are different SQL: an ``EXISTS`` narrowed to those ids, and a ``NOT
    EXISTS`` over any label at all.

    An unknown id is not rejected. A tag deleted from the vocabulary between a
    rule being saved and the rule being replayed is exactly that case, and it
    means the rule now matches less rather than that it has become invalid --
    where :func:`resolve_object_types` raises for an unknown object type,
    because that one can only be a caller sending something the search does not
    implement.
    """
    if not tags:
        return [], False
    return [tag for tag in tags if tag != UNTAGGED_FILTER_VALUE], (
        UNTAGGED_FILTER_VALUE in tags
    )


class _Prepared(NamedTuple):
    """A validated, expanded query -- what all three read paths run on.

    A named tuple rather than the plain one this used to be: every field is
    threaded into the DAL by keyword, and two ``list[str]`` beside a
    ``set[str]`` beside a ``bool`` is an unpacking order worth naming.
    """

    tokens: list[str]
    types: set[str]
    stripped: str
    synonym_tokens: list[str]
    tag_ids: list[str]
    include_untagged: bool
    #: Database and schema ids in one list, passed through unvalidated -- an
    #: id belonging to neither table narrows the search to nothing, which is
    #: the same answer a deleted schema gives and needs no separate error.
    data_ids: list[str]
    #: Owners, dates, counts and the other attribute filters, validated.
    narrow: SearchNarrowing


def _tokens_or_empty(search_term: str) -> list[str] | None:
    stripped = search_term.strip()
    if stripped == "":
        # Browsing by filter alone: no tokens, which the DAL reads as every row.
        return []
    if len(stripped) < MIN_SEARCH_LENGTH:
        return None
    return search_dal.search_tokens(stripped) or None


def _prepare_search(
    *,
    search_term: str,
    text_match_option: str,
    objects: list[str] | None,
    include_synonyms: bool,
    tags: list[str] | None,
    data: list[str] | None,
    narrowing: Mapping[str, Any] | None = None,
) -> _Prepared | None:
    """Validate and expand a query. ``None`` means nothing searchable.

    *include_synonyms* is honoured by returning no synonym tokens rather than
    by a flag the rest of the module has to remember. That is the whole switch,
    and it works because every place aliases are consulted already treats an
    empty token list as "no alias can match": the DAL leaves ``synonym_hit``
    NULL and drops its alias-only branch (see ``_term_select`` and
    ``_synonym_term_select`` in ``auto_ontology/dal/search.py``), and here
    :func:`_matching_synonyms` reduces every hit's aliases to none -- which in
    turn puts :func:`rank_key`'s middle bucket and :func:`_fit_list_limit`'s
    rescue out of reach.

    So there is exactly one thing to get right, and no second definition of
    "synonyms are off" to fall out of step with the first.
    """
    if text_match_option != TEXT_MATCH_CONTAINS:
        raise SearchValidationError(
            f"Unsupported text_match_option {text_match_option!r}; "
            f"only {TEXT_MATCH_CONTAINS!r} is implemented"
        )
    tokens = _tokens_or_empty(search_term)
    if tokens is None:
        return None
    types = resolve_object_types(objects)
    stripped = search_term.strip()
    synonym_tokens = (
        search_dal.synonym_word_tokens(stripped) if include_synonyms else []
    )
    tag_ids, include_untagged = resolve_tag_filter(tags)
    try:
        narrow = parse_narrowing(narrowing)
    except NarrowingError as exc:
        raise SearchValidationError(str(exc)) from exc
    return _Prepared(
        tokens,
        types,
        stripped,
        synonym_tokens,
        tag_ids,
        include_untagged,
        data or [],
        narrow,
    )


def global_search(
    *,
    search_term: str,
    text_match_option: str,
    objects: list[str] | None,
    include_description: bool,
    include_synonyms: bool,
    include_tag_names: bool = False,
    exclude_rule_tag_names: bool = False,
    tags: list[str] | None = None,
    data: list[str] | None = None,
    narrowing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the list path: fulltext + enrichment, capped and ranked."""
    prepared = _prepare_search(
        search_term=search_term,
        text_match_option=text_match_option,
        objects=objects,
        include_synonyms=include_synonyms,
        tags=tags,
        data=data,
        narrowing=narrowing,
    )
    if prepared is None:
        return {"data": [], "count": 0}

    synonym_tokens = prepared.synonym_tokens
    rows = search_dal.fetch_global_search(
        prepared.tokens,
        prepared.types,
        include_description=include_description,
        include_tag_names=include_tag_names,
        exclude_rule_tag_names=exclude_rule_tag_names,
        synonym_tokens=synonym_tokens,
        tag_ids=prepared.tag_ids,
        include_untagged=prepared.include_untagged,
        data_ids=prepared.data_ids,
        narrow=prepared.narrow,
        limit=search_dal.LIST_LIMIT,
        synonym_limit=_synonym_rescue_budget(search_dal.LIST_LIMIT),
    )
    items = [_normalize_item(row, synonym_tokens=synonym_tokens) for row in rows]
    items = _fit_list_limit(items, search_term=prepared.stripped)
    # Relevance decided which rows made the cap; the page itself reads A to Z.
    items.sort(key=_name_key)
    return {"data": items, "count": len(items)}


def match_selects(
    *,
    search_term: str,
    text_match_option: str,
    objects: list[str] | None,
    include_description: bool,
    include_synonyms: bool,
    include_tag_names: bool = False,
    exclude_rule_tag_names: bool = False,
    tags: list[str] | None = None,
    data: list[str] | None = None,
    narrowing: Mapping[str, Any] | None = None,
) -> dict[str, Select]:
    """The same match as :func:`global_search`, uncapped, as unexecuted
    statements — one ``SELECT id`` per object type.

    The path a rule replays on ingest. It goes through :func:`_prepare_search`
    like the other two, which is the whole point of it being here rather than
    a direct call into the DAL: what counts as a match -- the tokens, the
    object types, whether aliases are consulted -- is decided once. Both rule
    paths exclude rule-applied tags from text matching.

    What it does *not* share with :func:`global_search` is the cap. That is
    deliberate and is the difference between the two callers: a person is shown
    a page and a rule labels a catalog, so stopping a rule at
    ``LIST_LIMIT`` would silently cap what it labels at the size of a page
    however far the catalog had grown. See
    :func:`auto_ontology.dal.search.matching_id_selects`.

    Raises for a term it cannot replay, where the other two return an empty
    result for one. That is not an inconsistency but the same answer read by
    a different caller: the list and the count are drawing a screen for
    somebody who has typed one character so far, while this feeds
    :func:`auto_ontology.server.rules.service.replay_search`, whose caller reads
    no targets as "this rule matches nothing now" and takes back every label it
    applied. A term that cannot be tokenized is not a rule that matches
    nothing, and quietly erasing its labels is the wrong half of that
    ambiguity to land on -- raising instead leaves them standing and puts the
    rule in the pass's failure tally, before either write phase touches it.

    A guard rather than a reachable path: the create route holds a term to
    ``MIN_SEARCH_LENGTH`` and an update cannot change it, so reaching this
    means a rule was written straight to the DAL.
    """
    prepared = _prepare_search(
        search_term=search_term,
        text_match_option=text_match_option,
        objects=objects,
        include_synonyms=include_synonyms,
        tags=tags,
        data=data,
        narrowing=narrowing,
    )
    if prepared is None or not prepared.tokens:
        raise SearchValidationError(
            f"Search term {search_term!r} cannot be replayed; a rule's term "
            f"must be at least {MIN_SEARCH_LENGTH} characters and hold "
            f"something searchable"
        )

    return search_dal.matching_id_selects(
        prepared.tokens,
        prepared.types,
        include_description=include_description,
        include_tag_names=include_tag_names,
        exclude_rule_tag_names=exclude_rule_tag_names,
        synonym_tokens=prepared.synonym_tokens,
        tag_ids=prepared.tag_ids,
        include_untagged=prepared.include_untagged,
        data_ids=prepared.data_ids,
        narrow=prepared.narrow,
    )


def global_search_count(
    *,
    search_term: str,
    text_match_option: str,
    objects: list[str] | None,
    include_description: bool,
    include_synonyms: bool,
    include_tag_names: bool = False,
    tags: list[str] | None = None,
    data: list[str] | None = None,
    narrowing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the count path: same match as list, grouped by type, no cap."""
    prepared = _prepare_search(
        search_term=search_term,
        text_match_option=text_match_option,
        objects=objects,
        include_synonyms=include_synonyms,
        tags=tags,
        data=data,
        narrowing=narrowing,
    )
    if prepared is None:
        return {"data": {}}

    counts = search_dal.count_global_search(
        prepared.tokens,
        prepared.types,
        include_description=include_description,
        include_tag_names=include_tag_names,
        synonym_tokens=prepared.synonym_tokens,
        tag_ids=prepared.tag_ids,
        include_untagged=prepared.include_untagged,
        data_ids=prepared.data_ids,
        narrow=prepared.narrow,
    )
    return {"data": counts}
