// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { IconName } from '@/common/icons';
import { SearchObjectType } from '@/enums/search';
import type { GlobalSearchItem } from '@/types/search';

const VIEW_TABLE_TYPES = new Set(['view', 'materialized view']);

export const isViewTableType = (tableType: string | null | undefined): boolean =>
	VIEW_TABLE_TYPES.has((tableType ?? '').toLowerCase());

/**
 * The hit types a tag can be applied to, as `TAGGABLE_SEARCH_TYPES` in
 * `auto_ontology/server/rules/service.py` lists them.
 *
 * Raw `type` rather than the tab a hit is shown under: a view arrives as a
 * `Table` whose `table_type` says so and is labelled as one, which is why
 * `View` is deliberately absent. Databases are a container a tag is
 * not applied to, and the two analysis kinds have no tag column at all.
 */
const TAGGABLE_SEARCH_TYPES = new Set<SearchObjectType>([
	SearchObjectType.Term,
	SearchObjectType.Schema,
	SearchObjectType.Table,
	SearchObjectType.Column,
	SearchObjectType.Attribute,
	SearchObjectType.SqlAttribute,
]);

/**
 * Whether a rule saved over a search would put its tags on this hit.
 *
 * Mirrors `_taggable_targets`: a kind that cannot carry a tag is dropped, and
 * so is a hit with no id, because a label needs something to point at. `id` is
 * typed as a string, but the search normalises a missing one to null rather
 * than leaving the row out.
 */
export const isTaggableSearchHit = (item: GlobalSearchItem): boolean =>
	TAGGABLE_SEARCH_TYPES.has(item.type) && Boolean(item.id);

/** UI type for a hit. Graph labels pass through; Table + view table_type → View. */
export const searchObjectTypeFromHit = (
	item: Pick<GlobalSearchItem, 'type' | 'table_type'>,
): SearchObjectType => {
	if (item.type === SearchObjectType.Table && isViewTableType(item.table_type)) {
		return SearchObjectType.View;
	}
	return item.type;
};

export const SEARCH_TYPE_LABEL: Record<SearchObjectType, string> = {
	[SearchObjectType.Term]: 'Term',
	[SearchObjectType.Attribute]: 'Column Attribute',
	[SearchObjectType.SqlAttribute]: 'SQL Attribute',
	[SearchObjectType.Analysis]: 'Analysis',
	[SearchObjectType.PqlAnalysis]: 'PQL Analysis',
	[SearchObjectType.Db]: 'Database',
	[SearchObjectType.Schema]: 'Schema',
	[SearchObjectType.Table]: 'Table',
	[SearchObjectType.View]: 'View',
	[SearchObjectType.Column]: 'Column',
	[SearchObjectType.Tag]: 'Tag',
};

export const SEARCH_TYPE_TAB_LABEL: Record<SearchObjectType, string> = {
	[SearchObjectType.Term]: 'Terms',
	[SearchObjectType.Attribute]: 'Column Attributes',
	[SearchObjectType.SqlAttribute]: 'SQL Attributes',
	[SearchObjectType.Analysis]: 'Analyses',
	[SearchObjectType.PqlAnalysis]: 'PQL Analyses',
	[SearchObjectType.Db]: 'Databases',
	[SearchObjectType.Schema]: 'Schemas',
	[SearchObjectType.Table]: 'Tables',
	[SearchObjectType.View]: 'Views',
	[SearchObjectType.Column]: 'Columns',
	[SearchObjectType.Tag]: 'Tags',
};

export const SEARCH_TYPE_ICON: Record<SearchObjectType, IconName> = {
	[SearchObjectType.Term]: IconName.Terms,
	[SearchObjectType.Attribute]: IconName.Attributes,
	[SearchObjectType.SqlAttribute]: IconName.CodeBracket,
	[SearchObjectType.Analysis]: IconName.Analyses,
	[SearchObjectType.PqlAnalysis]: IconName.ChartLine,
	[SearchObjectType.Db]: IconName.Database,
	[SearchObjectType.Schema]: IconName.Schema,
	[SearchObjectType.Table]: IconName.Table,
	[SearchObjectType.View]: IconName.View,
	[SearchObjectType.Column]: IconName.Column,
	[SearchObjectType.Tag]: IconName.Tag,
};

export const SEARCH_TYPE_TAB_ORDER: SearchObjectType[] = [
	SearchObjectType.Term,
	SearchObjectType.Attribute,
	SearchObjectType.SqlAttribute,
	SearchObjectType.Analysis,
	SearchObjectType.PqlAnalysis,
	SearchObjectType.Db,
	SearchObjectType.Schema,
	SearchObjectType.Table,
	SearchObjectType.View,
	SearchObjectType.Column,
	SearchObjectType.Tag,
];

/**
 * The AO "System Tags - Textual" classes of each kind of hit (✓System Tags page,
 * Tags - Light and Tags - Dark): the type's Object BG colour at 20% as the fill,
 * and its Object Visual colour as the text.
 *
 * Whole literal class strings, so Tailwind finds each one. A kind with no tag of
 * its own borrows the nearest one the design has, as the Exploration legend does:
 * a SQL attribute wears Metric's, and both analyses wear Analysis's.
 */
export const SEARCH_TYPE_TAG_CLASS: Record<SearchObjectType, string> = {
	[SearchObjectType.Term]:
		'bg-[#47bac533] text-[#27737a] dark:bg-[#5ec4dc33] dark:text-[#5ec4dc]',
	[SearchObjectType.Attribute]:
		'bg-[#21843d33] text-[#1d7335] dark:bg-[#3ca35933] dark:text-[#43b663]',
	[SearchObjectType.SqlAttribute]:
		'bg-[#f3c65b33] text-[#845e03] dark:bg-[#4c4432] dark:text-[#f5ca63]',
	[SearchObjectType.Analysis]:
		'bg-[#bb3bdc33] text-[#a123c1] dark:bg-[#b160e833] dark:text-[#c284ed]',
	[SearchObjectType.PqlAnalysis]:
		'bg-[#bb3bdc33] text-[#a123c1] dark:bg-[#b160e833] dark:text-[#c284ed]',
	[SearchObjectType.Db]: 'bg-[#2da9d733] text-[#1c7292] dark:bg-[#47bce833] dark:text-[#47bce8]',
	[SearchObjectType.Schema]:
		'bg-[#7cd49f33] text-[#287b49] dark:bg-[#90dec433] dark:text-[#90dec4]',
	[SearchObjectType.Table]:
		'bg-[#f19f7a33] text-[#b94714] dark:bg-[#f4aa9033] dark:text-[#f4aa90]',
	[SearchObjectType.View]:
		'bg-[#7ac29733] text-[#377750] dark:bg-[#70c1d733] dark:text-[#70c1d7]',
	[SearchObjectType.Column]:
		'bg-[#da308b33] text-[#b62171] dark:bg-[#e34ba033] dark:text-[#ea77b7]',
	[SearchObjectType.Tag]: 'bg-[#a7cb7733] text-[#58762d] dark:bg-[#b6d48b33] dark:text-[#b6d48b]',
};
