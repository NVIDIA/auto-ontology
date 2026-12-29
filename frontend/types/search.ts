// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { SearchObjectType } from '@/enums/search';
import type { DiscoveryFilters } from '@/types/discovery';

export type GlobalSearchBreadcrumb = {
	name: string;
	type: string;
	id?: string | null;
};

export type GlobalSearchItem = {
	id: string;
	name: string | null;
	/** Entity label (`Term`, `Table`, `ColumnAttribute`, …). Views stay `Table`. */
	type: SearchObjectType;
	/** Present on `Table` nodes; the UI maps view table types to the View tab. */
	table_type?: string | null;
	description: string | null;
	certified: boolean | string | null;
	certification_status?: CertificationFilter | null;
	parent_id: string | null;
	breadcrumbs: GlobalSearchBreadcrumb[];
	synonyms?: string[];
	/** When a person last saved the object (ISO), null when nobody has. */
	modified?: string | null;
	/** Owner shown in Discovery: the table's for a column, the term's for an attribute. */
	owner_id?: string | null;
	tags?: { id: string; name: string }[];
};

/**
 * What a query is matched against, and which kinds of object it may hit.
 *
 * `description`, `synonyms`, and `tag_names` widen the match past an object's
 * name. Only `synonyms` defaults to on at the backend. See
 * `GlobalSearchFilters` in `auto_ontology/server/search/router.py` for why.
 *
 * `objects`, `tags` and `data` narrow instead, and omitting any of them
 * narrows by nothing.
 */
/** A numeric comparison. `value_to` is the upper bound of `between` only. */
export type CountFilterOp = 'gt' | 'gte' | 'lt' | 'lte' | 'eq' | 'between';

export type CountFilter = {
	op: CountFilterOp;
	value: number;
	value_to?: number;
};

export type ModifiedFilter = 'never' | 'today' | 'week' | 'month' | 'year';
export type DocumentationFilter = 'documented' | 'undocumented';
export type DataTypeFilter =
	| 'text'
	| 'integer'
	| 'decimal'
	| 'datetime'
	| 'boolean'
	| 'unrecognized';
export type CertificationFilter = 'certified' | 'partial' | 'pending' | 'error';

export type GlobalSearchFilters = {
	description?: boolean;
	synonyms?: boolean;
	tag_names?: boolean;
	objects?: SearchObjectType[];
	/**
	 * Tag ids a hit may carry, plus `UNTAGGED_TAG_FILTER` for the objects
	 * carrying none. Any one entry is enough, so two tags widen the selection
	 * within the narrowing.
	 *
	 * Only five kinds can be tagged, so this also drops Databases, Schemas and
	 * both analysis kinds — unless the untagged sentinel is present, since a
	 * kind that cannot be tagged is untagged.
	 */
	tags?: string[];
	/**
	 * Database and schema ids in one list. A hit matches when its own schema,
	 * or that schema's database, is among them.
	 *
	 * Narrows the kinds too, and harder than `tags` does: only Tables, Views
	 * and Columns live under a schema, so everything else is dropped — a Term
	 * reached by an alias included.
	 */
	data?: string[];
	/**
	 * The attribute filters. Each narrows by something only some kinds have and
	 * drops the kinds that do not while it is set — see `GlobalSearchFilters` in
	 * `auto_ontology/server/search/router.py` for which kind answers which.
	 */
	/** Owner ids (a user or a group), plus `UNASSIGNED_OWNER_FILTER` for nobody. */
	owners?: string[];
	modified?: ModifiedFilter;
	documentation?: DocumentationFilter;
	/** Zone ids, plus `UNZONED_FILTER` for "in no zone". */
	zones?: string[];
	queries_count?: CountFilter;
	data_types?: DataTypeFilter[];
	columns_count?: CountFilter;
	certification?: CertificationFilter[];
	attributes_count?: CountFilter;
	conflicted?: boolean;
};

export type GlobalSearchRequest = {
	search_term: string;
	text_match_option?: string;
	filters?: GlobalSearchFilters;
};

/**
 * A search someone ran, kept so it can be run again from the "Recent searches"
 * list.
 *
 * `filters` is what Discovery searched with, null for a search with none of
 * its filters narrowed (the quick-search dialog has none). `summary` is the
 * "Filtered by: …" text the list shows, worked out when the search is kept so
 * the list needs nothing of Discovery's filter vocabulary to draw it.
 */
export type RecentSearch = {
	term: string;
	filters: DiscoveryFilters | null;
	summary: string | null;
};

export type RecentSearchesProps = {
	searches: readonly RecentSearch[];
	/** Runs the chosen search again. */
	onSelect: (search: RecentSearch) => void;
	className?: string;
};
