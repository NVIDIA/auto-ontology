// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { EditActions } from '@/components/dataPage/CatalogListParts';
import { FilterMenu } from '@/common/FilterMenu';
import { Icon, IconName } from '@/common/icons';
import { InputsSearch } from '@/common/InputsSearch';
import { SortMenu, TOOLBAR_BUTTON } from '@/common/SortMenu';
import { TermSortKey, TermsViewMode } from '@/enums/termsListing';
import { EMPTY_TERM_FILTERS } from '@/lib/termsListing';
import type { TermFilters, TermsToolbarProps } from '@/types/termsListing';

const SORT_OPTIONS = [
	{ key: TermSortKey.Name, label: 'Name' },
	{ key: TermSortKey.Certification, label: 'Certification' },
	{ key: TermSortKey.ColumnAttributes, label: 'Column Attributes' },
	{ key: TermSortKey.SqlAttributes, label: 'SQL Attributes' },
	{ key: TermSortKey.RelatedTerms, label: 'Related Terms' },
];

const FILTER_GROUPS = [
	{ key: 'ownerIds', label: 'Owners', options: 'owners' },
	{
		key: 'certifications',
		label: 'Certification',
		options: 'certifications',
		allLabel: 'All Status',
	},
	{ key: 'tagIds', label: 'Tags', options: 'tags' },
] as const;

/**
 * The glossary's "Glossary Header" row: the 350px search field, then 36px
 * bordered buttons for Filter By, Sort and the card/table switch.
 */
export const TermsToolbar = ({
	searchQuery,
	onSearchChange,
	filters,
	onFiltersChange,
	filterOptions,
	sortBy,
	direction,
	onSortChange,
	viewMode,
	onViewModeChange,
	onEdit,
	editing,
}: TermsToolbarProps) => {
	const isCard = viewMode === TermsViewMode.Card;
	return (
		<div className="mb-5 flex items-center gap-2">
			<InputsSearch
				value={searchQuery}
				onChange={onSearchChange}
				placeholder="Search Terms…"
				aria-label="Search terms"
				className="min-w-0 flex-1"
			/>
			<div className="flex shrink-0 items-center gap-2">
				<FilterMenu
					groups={FILTER_GROUPS.map((group) => ({
						key: group.key,
						label: group.label,
						options: filterOptions[group.options],
						allLabel: 'allLabel' in group ? group.allLabel : undefined,
					}))}
					selected={filters}
					onChange={(key, values) =>
						onFiltersChange({ ...filters, [key]: values } as TermFilters)
					}
					onReset={() => onFiltersChange(EMPTY_TERM_FILTERS)}
				/>
				<SortMenu
					bordered
					options={SORT_OPTIONS}
					sortBy={sortBy}
					direction={direction}
					onChange={(nextSortBy, nextDirection) =>
						onSortChange(nextSortBy, nextDirection)
					}
				/>
				<button
					type="button"
					onClick={() =>
						onViewModeChange(isCard ? TermsViewMode.Table : TermsViewMode.Card)
					}
					aria-label={isCard ? 'Switch to table view' : 'Switch to card view'}
					className={`inline-flex items-center justify-center transition-colors ${TOOLBAR_BUTTON}`}
				>
					<Icon
						name={isCard ? IconName.ViewList : IconName.ViewCard}
						className="h-6 w-6"
					/>
				</button>
				<EditActions onEdit={onEdit} editing={editing} />
			</div>
		</div>
	);
};
