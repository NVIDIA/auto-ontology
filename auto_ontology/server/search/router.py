# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API route handlers for global search."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from auto_ontology.server.responses import (
    GlobalSearchCountResponse,
    GlobalSearchListResponse,
)
from auto_ontology.server.search import service as search_service
from auto_ontology.server.search.constants import TEXT_MATCH_CONTAINS

router = APIRouter()


class CountFilter(BaseModel):
    """A numeric comparison against a count.

    ``value_to`` is the upper bound of ``between`` and is required for it;
    the other operators ignore it.
    """

    op: Literal["gt", "gte", "lt", "lte", "eq", "between"]
    value: int
    value_to: int | None = None

    @model_validator(mode="after")
    def _between_requires_upper_bound(self) -> CountFilter:
        if self.op == "between" and self.value_to is None:
            raise ValueError("value_to is required when op is 'between'")
        return self


#: The filters that narrow by an attribute of the object, as the service takes
#: them -- everything in :class:`GlobalSearchFilters` bar the text match, the
#: kinds, the tags and the data tree.
_NARROWING_FIELDS = {
    "owners",
    "modified",
    "documentation",
    "zones",
    "queries_count",
    "data_types",
    "columns_count",
    "certification",
    "attributes_count",
    "conflicted",
}


class GlobalSearchFilters(BaseModel):
    """What a query is matched against, and which kinds of object it may hit.

    Three flags widen the match beyond an object's name: ``description`` adds
    its description, ``synonyms`` adds a Term's aliases, and ``tag_names`` adds
    the names of the tags on an object.

    Tag-name matching is opt-in, independently of Term aliases.
    ``description`` is off because matching prose is the narrower, more
    surprising behaviour to opt into. ``synonyms`` is on because alias
    matching is what this endpoint did for its whole life before the flag
    existed, and defaulting it off would quietly take Terms away from every
    caller that does not send the flag.

    ``objects``, ``tags`` and ``data`` all narrow rather than widen, and
    ``None`` for any of them means no narrowing -- an empty list would
    otherwise have to mean "nothing", which is not a search anyone asks for.

    ``tags`` holds tag ids, and may hold ``UNTAGGED_FILTER_VALUE`` beside them
    for the objects carrying no tag at all. Any one of the entries is enough
    for a hit, so ticking two tags widens the selection within the narrowing.
    Only six kinds can carry a tag, so a search narrowed to a tag returns no
    Database or analysis -- they come back only when the untagged
    sentinel is present, since a kind that cannot be tagged is untagged.

    ``data`` holds database ids and schema ids together, and narrows to what
    lives under them: a row matches if its own schema, or that schema's
    database, is among them. Only Table, View and Column live anywhere, so
    this one narrows the result to those three outright -- a Term picked out
    by an alias is dropped along with the rest.

    The rest narrow by an attribute of the object and are all optional. Each
    reaches only the kinds that have the attribute, and a kind that does not
    is dropped while the filter is set -- a Tag has no owner, so ``owners``
    returns no Tag:

    ``owners`` holds owner ids (a user or a group), and may hold the
    ``(blanks)`` sentinel for objects with no owner or a deleted owner; it
    matches the object's owner, except that columns use their table's owner
    and both kinds of attribute use their term's owner. ``modified`` is
    ``never`` or the current ``today`` / ``week`` /
    ``month`` / ``year`` and reaches Terms, attributes, analyses and Tags.
    An unedited Tag counts as ``never``. ``documentation`` is ``documented``
    or ``undocumented``, judged on
    the description. ``zones`` holds zone ids and may hold the ``(blanks)``
    sentinel for "in no zone"; it reaches Database, Schema, Table, View and
    Column, which sit in zones directly or through what they live under.

    ``queries_count`` counts the stored SQL statements linked to a Table,
    View, Column, SQL attribute or analysis; ``columns_count`` the columns of
    a Table or View; ``attributes_count`` the visible attributes of a Term
    (SQL attributes need a stored statement). Each is a
    comparison (``op`` against ``value``, and ``value_to`` for ``between``).
    ``data_types`` is a family of a Column's SQL type. ``certification``
    reaches Terms (which can be partially certified) and attributes, where
    ``error`` is a review found incompatible. ``conflicted`` keeps the SQL
    attributes holding more than one SQL snippet.
    """

    description: bool = False
    synonyms: bool = True
    tag_names: bool = False
    objects: list[str] | None = None
    tags: list[str] | None = None
    data: list[str] | None = None
    owners: list[str] | None = None
    modified: Literal["never", "today", "week", "month", "year"] | None = None
    documentation: Literal["documented", "undocumented"] | None = None
    zones: list[str] | None = None
    queries_count: CountFilter | None = None
    data_types: (
        list[
            Literal["text", "integer", "decimal", "datetime", "boolean", "unrecognized"]
        ]
        | None
    ) = None
    columns_count: CountFilter | None = None
    certification: list[Literal["certified", "partial", "pending", "error"]] | None = (
        None
    )
    attributes_count: CountFilter | None = None
    conflicted: bool = False


class GlobalSearchRequest(BaseModel):
    search_term: str = Field(min_length=0)
    text_match_option: str = TEXT_MATCH_CONTAINS
    filters: GlobalSearchFilters = Field(default_factory=GlobalSearchFilters)


def _run(
    payload: GlobalSearchRequest,
    *,
    count: bool,
) -> dict:
    try:
        kwargs = {
            "search_term": payload.search_term,
            "text_match_option": payload.text_match_option,
            "objects": payload.filters.objects,
            "include_description": payload.filters.description,
            "include_tag_names": payload.filters.tag_names,
            "include_synonyms": payload.filters.synonyms,
            "tags": payload.filters.tags,
            "data": payload.filters.data,
            "narrowing": payload.filters.model_dump(
                include=_NARROWING_FIELDS, exclude_none=True
            ),
        }
        if count:
            return search_service.global_search_count(**kwargs)
        return search_service.global_search(**kwargs)
    except search_service.SearchValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/search/global-search", response_model=GlobalSearchListResponse)
def post_global_search(payload: GlobalSearchRequest) -> dict:
    """Fulltext global search across catalog and semantic nodes.

    Needs at least two characters after trimming, or none at all: an empty term
    matches every object and is narrowed by the filters alone. ``contains`` is
    the only match option. Relevance decides which rows make the 200-row cap (names that
    contain every token first, then Terms an alias matched); the page itself
    comes back A to Z by name.

    ``filters.synonyms`` turns that alias matching off, which drops the Terms
    reached only by one and empties the ``synonyms`` reported on every hit --
    with it off, no alias caused a hit, so there is none to name.

    ``filters.tags`` narrows to the objects carrying one of those tags, or --
    for the untagged sentinel among them -- carrying none. Labels a rule
    applied count the same as labels applied by hand.

    ``filters.data`` narrows to what lives under the given databases and
    schemas, which leaves Tables, Views and Columns and nothing else.
    """
    return _run(payload, count=False)


@router.post("/search/global-search/count", response_model=GlobalSearchCountResponse)
def post_global_search_count(payload: GlobalSearchRequest) -> dict:
    """Hit counts by type for the same query as ``/search/global-search``."""
    return _run(payload, count=True)
