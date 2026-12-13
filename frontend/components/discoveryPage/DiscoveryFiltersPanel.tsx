// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState, type ReactNode } from 'react';
import { useQuery } from '@tanstack/react-query';

import { SelectButton } from '@/common/Button';
import { Checkbox } from '@/common/Checkbox';
import { SEARCH_TYPE_TAB_LABEL, SEARCH_TYPE_TAB_ORDER } from '@/common/globalSearchMeta';
import { Icon, IconName } from '@/common/icons';
import { Popover } from '@/common/Popover';
import { InputsSearch } from '@/common/InputsSearch';
import { DEFAULT_DISCOVERY_FILTERS } from '@/constants/discovery';
import { UNTAGGED_TAG_FILTER } from '@/constants/search';
import { SelectButtonTheme } from '@/enums/button';
import { PopoverAlign } from '@/enums/popover';
import { SearchObjectType } from '@/enums/search';
import { tagQueries } from '@/lib/queries/tags';
import type { DiscoveryFilters } from '@/types/discovery';
import { DataFilter } from './DataFilter';
import { FilterMenuHeader } from './FilterMenuHeader';

export type DiscoveryFiltersPanelProps = {
	/** The filters being edited, which are not yet the ones a search ran with. */
	filters: DiscoveryFilters;
	onChange: (filters: DiscoveryFilters) => void;
	onReset: () => void;
	hiddenTypes?: readonly SearchObjectType[];
};

/**
 * How many filters stand at something other than their default.
 *
 * Counted rather than read off a separate "changed" copy of the filters: the
 * panel offers a reset, and what it resets to is
 * `DEFAULT_DISCOVERY_FILTERS` — so that object is the only definition of
 * untouched there needs to be.
 */
export const changedDiscoveryFilterCount = (filters: DiscoveryFilters): number =>
	(filters.objects === null ? 0 : 1) +
	(filters.tags === null ? 0 : 1) +
	(filters.data === null ? 0 : 1) +
	(filters.description === DEFAULT_DISCOVERY_FILTERS.description ? 0 : 1);

/**
 * Whether these filters exclude everything, so there is nothing to search for.
 *
 * Reachable only through Deselect All, and a real answer rather than an error:
 * a search restricted to no kind of object, to no tag, or to no part of the
 * catalog has nowhere to look. `DiscoveryView` uses it to answer such a
 * search itself, since the request has no way to ask for nothing.
 */
export const discoveryFiltersMatchNothing = (filters: DiscoveryFilters): boolean =>
	filters.objects?.length === 0 || filters.tags?.length === 0 || filters.data?.length === 0;

/** What the closed select field says about a selection. */
const selectionSummary = (selected: string[] | null): string => {
	if (selected === null) return 'All';
	if (selected.length === 0) return 'None';
	return `Selected (${selected.length})`;
};

/**
 * The width every filter's control is laid out in.
 *
 * Fixed, and the panel's own width fixed with it (see `DiscoveryView`), so
 * nothing in the panel moves whatever is chosen: "Selected (12)" and
 * "Selected (100)" fit where "All" sits, a folded section does not narrow the
 * label column, and the Reset link appearing does not widen the header. The
 * controls line up down the panel because they are one width.
 */
const CONTROL_WIDTH = 'w-40';

type FilterRowProps = {
	icon: IconName;
	title: string;
	changed: boolean;
	children: ReactNode;
};

/**
 * One filter: what it is on the left, the control for it on the right.
 *
 * Every row the same way round, whether its control is a select field or a
 * toggle, so the panel reads as one list of settings rather than as a form
 * whose fields happen to sit near some switches.
 */
const FilterRow = ({ icon, title, changed, children }: FilterRowProps) => (
	<div className="col-span-2 grid grid-cols-subgrid items-center gap-x-2 px-4 py-1">
		<span className="flex min-w-0 items-center gap-1.5">
			<Icon name={icon} className="h-6 w-6 shrink-0 text-secondary" />
			<span className="truncate text-sm text-body">{title}</span>
			{changed && (
				<span
					className="h-1.5 w-1.5 shrink-0 self-start rounded-full bg-error"
					aria-hidden
				/>
			)}
		</span>
		<span className={`flex justify-end ${CONTROL_WIDTH}`}>{children}</span>
	</div>
);

/**
 * A titled group of filters that folds away, as the design's panel groups them.
 *
 * Open to begin with: every filter is one a person may be looking for, and a
 * panel that opened folded would hide them behind a click each. Folding only
 * hides the rows — their values stay held by the panel, so a filter in a
 * closed section still narrows the search.
 */
const FilterSection = ({ title, children }: { title: string; children: ReactNode }) => {
	const [open, setOpen] = useState(true);
	return (
		<section className="col-span-2 grid grid-cols-subgrid content-start border-b border-divider py-1">
			<button
				type="button"
				onClick={() => setOpen((value) => !value)}
				aria-expanded={open}
				className="group col-span-2 flex w-full cursor-pointer items-center justify-between px-4 py-2 text-sm text-body transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-none"
			>
				<span>{title}</span>
				<Icon
					name={IconName.ArrowDownFull}
					className={`h-6 w-6 shrink-0 text-secondary transition-colors group-hover:text-action-text group-focus-visible:text-action-text ${open ? '' : '-rotate-90'}`}
					aria-hidden
				/>
			</button>
			{open && (
				<div className="col-span-2 grid grid-cols-subgrid gap-y-1 pb-2">{children}</div>
			)}
		</section>
	);
};

/**
 * The object list's sections, in the order the design system lays them out.
 *
 * Only kinds the search can send are listed: the design's BI objects, queries
 * and documents have no `SearchObjectType`, so offering them would narrow the
 * panel without narrowing the query.
 */
const OBJECT_FILTER_GROUPS: { title: string; types: SearchObjectType[] }[] = [
	{
		title: 'All Semantic Objects',
		types: [
			SearchObjectType.Term,
			SearchObjectType.Attribute,
			SearchObjectType.SqlAttribute,
			SearchObjectType.Analysis,
			SearchObjectType.PqlAnalysis,
		],
	},
	{
		title: 'All Data Objects',
		types: [
			SearchObjectType.Db,
			SearchObjectType.Schema,
			SearchObjectType.Table,
			SearchObjectType.View,
			SearchObjectType.Column,
		],
	},
	{ title: 'System', types: [SearchObjectType.Tag] },
];

const OBJECT_FILTER_ICON: Record<SearchObjectType, IconName> = {
	[SearchObjectType.Term]: IconName.Terms,
	[SearchObjectType.Attribute]: IconName.Attributes,
	[SearchObjectType.SqlAttribute]: IconName.SystemQuery,
	[SearchObjectType.Analysis]: IconName.Analyses,
	[SearchObjectType.PqlAnalysis]: IconName.SystemMetric,
	[SearchObjectType.Db]: IconName.Database,
	[SearchObjectType.Schema]: IconName.Schema,
	[SearchObjectType.Table]: IconName.Table,
	[SearchObjectType.View]: IconName.View,
	[SearchObjectType.Column]: IconName.Column,
	[SearchObjectType.Tag]: IconName.Tag,
};

type ObjectOptionProps = {
	type: SearchObjectType;
	checked: boolean;
	onToggle: () => void;
};

const ObjectOption = ({ type, checked, onToggle }: ObjectOptionProps) => (
	<label className="flex w-full cursor-pointer items-center justify-between gap-2 py-1 pr-2 pl-3 text-sm leading-5 text-body hover:bg-action-light-hover hover:text-action-text has-focus-visible:bg-action-light-hover has-focus-visible:text-action-text">
		<input type="checkbox" checked={checked} onChange={onToggle} className="sr-only" />
		<span className="flex min-w-0 items-center gap-1">
			<Icon name={OBJECT_FILTER_ICON[type]} className="h-6 w-6 shrink-0" aria-hidden />
			<span className="truncate">{SEARCH_TYPE_TAB_LABEL[type]}</span>
		</span>
		{checked && <Icon name={IconName.Checked} className="h-6 w-6 shrink-0" aria-hidden />}
	</label>
);

/**
 * Which kinds of object a search may hit.
 *
 * Null is every kind, so the list opens with every box ticked — an unfiltered
 * panel showing eleven cleared boxes would read as "nothing will be searched".
 * Ticking the last missing box collapses back to null rather than storing all
 * eleven, so "untouched" has one representation and the reset button has one
 * thing to compare against.
 *
 * Clearing the last ticked box is allowed and means what it says: no kind is
 * searched, so nothing is found. That is what makes Deselect All honest.
 */
const ObjectsFilter = ({
	selected,
	onChange,
	types,
}: {
	selected: SearchObjectType[] | null;
	onChange: (selected: SearchObjectType[] | null) => void;
	types: readonly SearchObjectType[];
}) => {
	const effective = selected ?? types;
	const allSelected = selected === null;
	const groups = OBJECT_FILTER_GROUPS.map((group) => ({
		...group,
		types: group.types.filter((type) => types.includes(type)),
	})).filter((group) => group.types.length > 0);

	const toggleType = (type: SearchObjectType) => {
		const next = effective.includes(type)
			? effective.filter((item) => item !== type)
			: [...effective, type];

		onChange(types.every((item) => next.includes(item)) ? null : next);
	};

	return (
		<Popover
			className="w-full"
			// Right-aligned and wider than the field it hangs off, rather than
			// stretched to it: the field is sized to the panel's column and a
			// list of ten object names is not.
			align={PopoverAlign.Right}
			panelClassName="max-h-[70vh] w-[220px] overflow-y-auto py-1.5"
			placement="auto"
			restoreFocus
			trigger={({ open, toggle }) => (
				<SelectButton
					theme={SelectButtonTheme.SelectField}
					onClick={toggle}
					aria-expanded={open}
					aria-label="Filter by object type"
				>
					<span className="truncate">{selectionSummary(selected)}</span>
					<Icon
						name={IconName.ChevronRight}
						className="h-6 w-6 shrink-0 rotate-90 text-secondary transition-colors group-hover:text-action-dark-hover"
					/>
				</SelectButton>
			)}
		>
			{() => (
				<div className="flex flex-col">
					<FilterMenuHeader
						allSelected={allSelected}
						onBulk={() => onChange(allSelected ? [] : null)}
					/>
					<div className="py-1.5" role="separator">
						<div className="h-px bg-(--color-menu-divider)" />
					</div>
					{groups.map((group) => (
						<div key={group.title} role="group" aria-label={group.title}>
							<p className="py-1.5 pl-4 text-xs leading-[18px] text-secondary">
								{group.title}
							</p>
							{group.types.map((type) => (
								<ObjectOption
									key={type}
									type={type}
									checked={effective.includes(type)}
									onToggle={() => toggleType(type)}
								/>
							))}
						</div>
					))}
				</div>
			)}
		</Popover>
	);
};

type TagOptionProps = {
	label: string;
	checked: boolean;
	onToggle: () => void;
};

const TagOption = ({ label, checked, onToggle }: TagOptionProps) => (
	// The design system's menu item with a checkbox: a 24px AO checkbox, then
	// the label, on the same 4/8/4/12 padding as the object rows.
	<label className="group flex w-full cursor-pointer items-center gap-1 py-1 pr-2 pl-3 text-sm leading-5 text-body hover:bg-action-light-hover hover:text-action-text">
		<Checkbox checked={checked} onChange={onToggle} aria-label={label} groupHover />
		<span className="truncate">{label}</span>
	</label>
);

/**
 * Which tags a hit must carry, with "no tags at all" as one of the options.
 *
 * Reads like the object filter: null is every option and opens with every box
 * ticked, and ticking the last missing box collapses back to null. The
 * collapse is exact here only because `(Blanks)` is one of the options —
 * "carrying one of these tags, or carrying none" over the whole vocabulary is
 * every object there is, which is what
 * `test_tags_and_the_untagged_sentinel_together_narrow_nothing` pins down in
 * the DAL. Tick every real tag *without* it and the search genuinely does
 * narrow, so that state is a selection and is sent as one.
 *
 * `(Blanks)` sits first because it is the option somebody comes here for: the
 * question this filter answers most often is which objects nobody has labelled
 * yet. It is sent as `UNTAGGED_TAG_FILTER`, which the backend reads; a tag
 * cannot collide with it, since the others are sent as UUIDs.
 */
const TagsFilter = ({
	selected,
	onChange,
}: {
	selected: string[] | null;
	onChange: (selected: string[] | null) => void;
}) => {
	const [search, setSearch] = useState('');
	// The vocabulary the rest of the app already holds — the layout prefetches
	// it, so this panel usually opens on the tags rather than on "Loading".
	const { data: options = [], isPending, error } = useQuery(tagQueries.vocabulary());

	// Nothing is offered until the vocabulary is in hand. Mid-read the list is
	// empty, so `(Blanks)` would stand alone as the only option and ticking it
	// would read as having ticked everything — storing null, the opposite of
	// the narrowing the reader asked for.
	const ready = !isPending && error === null;
	const query = search.trim().toLowerCase();
	const matches = options.filter((tag) => tag.name.toLowerCase().includes(query));
	// Searchable like the tags are, so the option can be reached by typing
	// rather than only by scrolling past a long vocabulary to the top.
	const untaggedMatches = ready && (query === '' || '(blanks)'.includes(query));
	// A failed read and a pending one each leave the list empty for a reason
	// worth naming, and neither is "no tag matches this search".
	const emptyMessage =
		error !== null
			? 'Could not load tags'
			: isPending
				? 'Loading tags…'
				: options.length === 0
					? 'No tags exist yet'
					: matches.length === 0 && !untaggedMatches
						? 'No tag matches this search'
						: null;

	// Every option there is, in the order they are listed. Built from the
	// vocabulary as it stands, so a tag created elsewhere while this is open
	// widens "all" rather than leaving a stale list behind — and a selection
	// already collapsed to null stays correct, since null is not a list.
	const everyOption = [UNTAGGED_TAG_FILTER, ...options.map((tag) => tag.id)];
	const effective = selected ?? everyOption;
	const allSelected = selected === null;

	const toggle = (value: string) => {
		const held = effective.filter((item) => everyOption.includes(item));
		const next = held.includes(value)
			? held.filter((item) => item !== value)
			: [...held, value];
		onChange(everyOption.every((option) => next.includes(option)) ? null : next);
	};

	// Named by count rather than by name: tag names run to 25 characters and
	// the field is one column of a narrow panel, so a single name would be
	// truncated to nothing recognisable and two would not fit at all.
	const summary = selectionSummary(selected);

	return (
		<Popover
			className="w-full"
			align={PopoverAlign.Right}
			panelClassName="w-[220px] py-1.5"
			trigger={({ open, toggle: togglePanel }) => (
				<SelectButton
					theme={SelectButtonTheme.SelectField}
					onClick={togglePanel}
					aria-expanded={open}
					aria-label="Filter by tag"
				>
					<span className="truncate">{summary}</span>
					<Icon
						name={IconName.ChevronRight}
						className="h-6 w-6 shrink-0 rotate-90 text-secondary transition-colors group-hover:text-action-dark-hover"
					/>
				</SelectButton>
			)}
		>
			{() => (
				<div className="flex flex-col">
					<FilterMenuHeader
						allSelected={allSelected}
						onBulk={() => onChange(allSelected ? [] : null)}
						disabled={!ready}
					/>
					<div className="px-2 pb-1">
						<InputsSearch
							value={search}
							onChange={setSearch}
							placeholder="Search tags…"
							aria-label="Search tags"
							className="w-full"
						/>
					</div>
					<div className="max-h-56 overflow-y-auto [scrollbar-gutter:stable]">
						{untaggedMatches && (
							<TagOption
								label="(Blanks)"
								checked={effective.includes(UNTAGGED_TAG_FILTER)}
								onToggle={() => toggle(UNTAGGED_TAG_FILTER)}
							/>
						)}
						{ready &&
							matches.map((tag) => (
								<TagOption
									key={tag.id}
									label={tag.name}
									checked={effective.includes(tag.id)}
									onToggle={() => toggle(tag.id)}
								/>
							))}
						{emptyMessage !== null && (
							<p className="px-2 py-1.5 text-xs text-secondary">{emptyMessage}</p>
						)}
					</div>
				</div>
			)}
		</Popover>
	);
};

/**
 * The filters Discovery offers.
 *
 * Owner, usage, documentation, zones, status and the count filters the
 * equivalent screen elsewhere shows are deliberately absent: nothing in this
 * deployment's search request carries them, so each would be a control that
 * changes what the panel reports and not what the query matches.
 *
 * Synonym matching is the other way round — the request carries it, but it is
 * left on rather than offered, so it is not a filter this panel holds.
 */
export const DiscoveryFiltersPanel = ({
	filters,
	onChange,
	onReset,
	hiddenTypes = [],
}: DiscoveryFiltersPanelProps) => {
	const changedCount = changedDiscoveryFilterCount(filters);
	const types = SEARCH_TYPE_TAB_ORDER.filter((type) => !hiddenTypes.includes(type));

	return (
		<div className="flex h-full min-h-0 flex-col">
			<div className="flex shrink-0 items-center justify-between gap-2 border-b border-divider h-[60px] px-4">
				<span className="flex items-center gap-1.5">
					<span className="text-base font-semibold text-heading">Filters</span>
					<Icon name={IconName.Filter} className="h-6 w-6 text-body" />
				</span>
				{changedCount > 0 && (
					<button
						type="button"
						onClick={onReset}
						className="cursor-pointer text-sm text-link transition-colors hover:text-link-hover focus-visible:text-link-hover focus-visible:outline-none"
					>
						Reset All ({changedCount} {changedCount === 1 ? 'filter' : 'filters'})
					</button>
				)}
			</div>
			{/* One grid for every section, so the controls of all of them share a column. */}
			<div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)_auto] content-start overflow-y-auto">
				<FilterSection title="General">
					<FilterRow
						icon={IconName.Exploration}
						title="Objects"
						changed={filters.objects !== null}
					>
						<ObjectsFilter
							selected={filters.objects}
							onChange={(objects) => onChange({ ...filters, objects })}
							types={types}
						/>
					</FilterRow>
					<FilterRow icon={IconName.Tag} title="Tags" changed={filters.tags !== null}>
						<TagsFilter
							selected={filters.tags}
							onChange={(tags) => onChange({ ...filters, tags })}
						/>
					</FilterRow>
					<FilterRow
						icon={IconName.Pencil}
						title="Search In Description"
						changed={filters.description !== DEFAULT_DISCOVERY_FILTERS.description}
					>
						<Checkbox
							checked={filters.description}
							onChange={(description) => onChange({ ...filters, description })}
							aria-label="Search in description"
						/>
					</FilterRow>
				</FilterSection>
				<FilterSection title="Data">
					<FilterRow icon={IconName.Table} title="Data" changed={filters.data !== null}>
						<DataFilter
							selected={filters.data}
							onChange={(data) => onChange({ ...filters, data })}
						/>
					</FilterRow>
				</FilterSection>
			</div>
		</div>
	);
};
