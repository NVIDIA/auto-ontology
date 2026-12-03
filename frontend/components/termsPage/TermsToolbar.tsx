// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';

import { EditActions } from '@/components/dataPage/CatalogListParts';
import { Icon, IconName } from '@/common/icons';
import type { CatalogToolbarProps } from '@/types/dataConnectors';
import { InputsSearch } from '@/common/InputsSearch';
import { OwnerLabel } from '@/common/OwnerLabel';
import { Popover } from '@/common/Popover';
import { SortMenu, TOOLBAR_BUTTON, type SortDirection } from '@/common/SortMenu';
import { TermSortKey, TermsViewMode } from '@/enums/termsListing';
import { EMPTY_TERM_FILTERS, hasActiveFilters } from '@/lib/termsListing';
import type { TermFilterOption, TermFilters } from '@/types/termsListing';

export type TermFilterOptions = {
	owners: TermFilterOption[];
	certifications: TermFilterOption[];
	tags: TermFilterOption[];
};

type TermsToolbarProps = {
	searchQuery: string;
	onSearchChange: (value: string) => void;
	filters: TermFilters;
	onFiltersChange: (filters: TermFilters) => void;
	filterOptions: TermFilterOptions;
	sortBy: TermSortKey;
	direction: SortDirection;
	onSortChange: (sortBy: TermSortKey, direction: SortDirection) => void;
	viewMode: TermsViewMode;
	onViewModeChange: (mode: TermsViewMode) => void;
	/** Shows the Edit button when given. */
	onEdit?: CatalogToolbarProps['onEdit'];
	/** Edit mode: Discard and Save replace Edit. */
	editing?: CatalogToolbarProps['editing'];
};

const SORT_OPTIONS = [
	{ key: TermSortKey.Name, label: 'Name' },
	{ key: TermSortKey.Owner, label: 'Owner' },
	{ key: TermSortKey.Certification, label: 'Certification' },
	{ key: TermSortKey.ColumnAttributes, label: 'Column Attributes' },
	{ key: TermSortKey.SqlAttributes, label: 'SQL Attributes' },
	{ key: TermSortKey.RelatedTerms, label: 'Related Terms' },
];

/** "AO-IL Menu Items": a 32px row with 16px left padding, hovering to the action's light tint. */
const ROW =
	'flex h-8 w-full items-center justify-between pr-2 pl-4 text-left text-sm text-[#4c5054] transition-colors hover:bg-[#f1f8e5] hover:text-[#76b900] dark:text-[#f0f0f3] dark:hover:bg-[#8ad21a]/12 dark:hover:text-[#8ad21a]';

const FILTER_GROUPS = [
	{ key: 'ownerIds', label: 'Owners', options: 'owners' },
	{ key: 'certifications', label: 'Certification', options: 'certifications' },
	{ key: 'tagIds', label: 'Tags', options: 'tags' },
] as const;

/** A list longer than this gets a search field in its dropdown. */
const SEARCH_THRESHOLD = 8;

const toggled = <T extends string>(values: T[], value: T): T[] =>
	values.includes(value) ? values.filter((held) => held !== value) : [...values, value];

const LINK_BUTTON =
	'text-link transition-colors hover:text-link-hover disabled:cursor-default disabled:text-disabled disabled:hover:text-disabled';

/** One group's dropdown: its options with a tick on each chosen one, and a search field when the list is long. */
const FilterDropdown = ({
	options,
	selected,
	onChange,
}: {
	options: TermFilterOption[];
	selected: string[];
	onChange: (values: string[]) => void;
}) => {
	const [query, setQuery] = useState('');
	const searchable = options.length > SEARCH_THRESHOLD;
	const needle = query.trim().toLowerCase();
	const shown = needle ? options.filter((o) => o.label.toLowerCase().includes(needle)) : options;
	return (
		<div className="absolute top-full right-0 left-0 z-10 mt-1 rounded-lg bg-white shadow-menu dark:bg-[var(--color-surface-default)]">
			{searchable && (
				<>
					<div className="py-1.5 pr-4 pl-4 text-sm">
						<span className="text-[#5a5e64] dark:text-[#b8b8c1]">Filter By</span>
					</div>
					<div className="px-2 pb-1.5">
						<InputsSearch
							value={query}
							onChange={setQuery}
							aria-label="Search filter options"
							className="w-full"
						/>
					</div>
				</>
			)}
			<div role="menu" className="max-h-64 overflow-y-auto py-1.5">
				{shown.length === 0 ? (
					<p className="py-1.5 pl-4 text-sm text-[#5a5e64] dark:text-[#b8b8c1]">
						{options.length === 0 ? 'Nothing to filter by' : 'No matches'}
					</p>
				) : (
					shown.map((option) => (
						<button
							key={option.value}
							type="button"
							role="menuitemcheckbox"
							aria-checked={selected.includes(option.value)}
							onClick={() => onChange(toggled(selected, option.value))}
							className={ROW}
						>
							{option.owner ? (
								<OwnerLabel owner={option.owner} inheritColor />
							) : (
								<span className="truncate">{option.label}</span>
							)}
							{selected.includes(option.value) && (
								<Icon name={IconName.Checked} className="h-6 w-6 shrink-0" />
							)}
						</button>
					))
				)}
			</div>
		</div>
	);
};

const FilterMenu = ({
	filters,
	onChange,
	options,
}: {
	filters: TermFilters;
	onChange: (filters: TermFilters) => void;
	options: TermFilterOptions;
}) => {
	const [expanded, setExpanded] = useState<string | null>(null);
	const active = hasActiveFilters(filters);

	return (
		<Popover
			className="flex items-center"
			onOpenChange={(open) => {
				if (!open) setExpanded(null);
			}}
			trigger={({ open, toggle }) => (
				<button
					type="button"
					onClick={toggle}
					aria-label="Filter"
					aria-haspopup="dialog"
					aria-expanded={open}
					className={`inline-flex items-center justify-center transition-colors ${TOOLBAR_BUTTON}`}
				>
					<Icon
						name={active ? IconName.FilterFilled : IconName.Filter}
						className="h-6 w-6"
					/>
				</button>
			)}
			surfaceClassName="rounded-lg bg-[var(--color-menu-surface)] shadow-menu"
			panelClassName="w-[211px] py-1.5"
		>
			{() => (
				<div>
					<div className="flex h-7 items-center justify-between pr-4 pl-4 text-sm">
						<span className="text-[#5a5e64] dark:text-[#b8b8c1]">Filter By</span>
						{active && (
							<button
								type="button"
								onClick={() => {
									onChange(EMPTY_TERM_FILTERS);
									setExpanded(null);
								}}
								className={LINK_BUTTON}
							>
								Reset
							</button>
						)}
					</div>
					{FILTER_GROUPS.map((group) => {
						const selected: string[] = filters[group.key];
						const isOpen = expanded === group.key;
						return (
							<div key={group.key} className="relative">
								<button
									type="button"
									aria-haspopup="menu"
									aria-expanded={isOpen}
									onClick={() => setExpanded(isOpen ? null : group.key)}
									className="group flex w-full items-center justify-between py-1 pr-3 pl-4 text-left text-sm text-[#4c5054] dark:text-[#f0f0f3]"
								>
									<span>{group.label}</span>
									{/* "AO-IL Select" pill: 1px action-main border, 12px action-main text, a 24px arrow; fills on hover or while open. */}
									<span
										className={`inline-flex items-center gap-1 rounded-lg border py-px pr-1 pl-2 text-xs leading-[18px] transition-colors ${
											isOpen
												? 'border-transparent bg-[var(--color-action-fill-hover)] text-white dark:text-[#202026]'
												: 'border-[#76b900] text-[#76b900] group-hover:border-transparent group-hover:bg-[var(--color-action-fill-hover)] group-hover:text-white dark:border-[#8ad21a] dark:text-[#8ad21a] dark:group-hover:text-[#202026]'
										}`}
									>
										{selected.length === 0 ? 'All' : 'Filtered'}
										<Icon
											name={IconName.ChevronDown}
											className={`h-6 w-6 shrink-0 transition-transform ${isOpen ? 'rotate-180' : ''}`}
										/>
									</span>
								</button>
								{isOpen && (
									<FilterDropdown
										options={options[group.options]}
										selected={selected}
										onChange={(values) =>
											onChange({ ...filters, [group.key]: values })
										}
									/>
								)}
							</div>
						);
					})}
				</div>
			)}
		</Popover>
	);
};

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
		<div className="mb-5 flex flex-wrap items-center justify-between gap-2">
			<InputsSearch
				value={searchQuery}
				onChange={onSearchChange}
				placeholder="Search Terms…"
				aria-label="Search terms"
				className="w-full max-w-[350px]"
			/>
			<div className="flex items-center gap-2">
				<FilterMenu filters={filters} onChange={onFiltersChange} options={filterOptions} />
				<SortMenu
					bordered
					options={SORT_OPTIONS}
					sortBy={sortBy}
					direction={direction}
					onChange={(nextSortBy, nextDirection) =>
						onSortChange(nextSortBy as TermSortKey, nextDirection)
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
