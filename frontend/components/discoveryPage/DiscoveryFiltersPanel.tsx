// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { CertificationFileIcon, type CertificationIconFile } from '@/common/CertificationBadge';
import { useState, type ReactNode } from 'react';
import { useQuery } from '@tanstack/react-query';

import { OwnerLabel } from '@/common/OwnerLabel';

import { Button, SelectButton } from '@/common/Button';
import { Checkbox } from '@/common/Checkbox';
import { SEARCH_TYPE_TAB_LABEL, SEARCH_TYPE_TAB_ORDER } from '@/common/globalSearchMeta';
import { Icon, IconName } from '@/common/icons';
import { Popover } from '@/common/Popover';
import { InputsSearch } from '@/common/InputsSearch';
import { MenuAllRow } from '@/common/MenuAllRow';
import { DEFAULT_DISCOVERY_FILTERS } from '@/constants/discovery';
import { UNASSIGNED_OWNER_FILTER, UNTAGGED_TAG_FILTER } from '@/constants/search';
import { ButtonTheme, SelectButtonTheme, Size } from '@/enums/button';
import { PopoverAlign } from '@/enums/popover';
import { SearchObjectType } from '@/enums/search';
import { ownerQueries } from '@/lib/queries/owners';
import { tagQueries } from '@/lib/queries/tags';
import type { DiscoveryFilters } from '@/types/discovery';
import { DataFilter } from './DataFilter';
import {
	CountFilterField,
	MultiSelectFilter,
	SingleSelectFilter,
	selectionSummary,
	type MultiOption,
} from './FilterControls';
import { FilterMenuHeader } from './FilterMenuHeader';

export type DiscoveryFiltersPanelProps = {
	/** The filters being edited, which are not yet the ones a search ran with. */
	filters: DiscoveryFilters;
	onChange: (filters: DiscoveryFilters) => void;
	onReset: () => void;
	/** Runs the search with the filters as they now stand. */
	onApply: () => void;
	/** Whether the filters differ from the ones the results on screen came from. */
	dirty: boolean;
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
export const changedDiscoveryFilterCount = (filters: DiscoveryFilters): number => {
	// Compared field by field against the defaults, so a filter added to
	// `DiscoveryFilters` is counted by adding it here and nowhere else. The
	// nullable ones are untouched at null; the two flags at their default.
	const nullable: (keyof DiscoveryFilters)[] = [
		'objects',
		'tags',
		'data',
		'owners',
		'modified',
		'documentation',
		'dataTypes',
		'columnsCount',
		'certification',
		'attributesCount',
	];
	const flags: (keyof DiscoveryFilters)[] = ['description', 'tagNames'];
	return (
		nullable.filter((key) => filters[key] !== null).length +
		flags.filter((key) => filters[key] !== DEFAULT_DISCOVERY_FILTERS[key]).length
	);
};

/**
 * The "Filtered by: Objects; Tags" text a recent search shows for the filters
 * it ran with, or null when none was changed.
 *
 * Names the panel's sections, as the design's tag does, not their values: an
 * owner is an id here, and the list has to stay readable without the
 * vocabularies it is looked up in. Tags are left out because the list shows
 * them as their own `#name` chips.
 */
export const summarizeDiscoveryFilters = (filters: DiscoveryFilters): string | null => {
	const sections: [string, boolean][] = [
		['Objects', filters.objects !== null],
		['Data', filters.data !== null],
		['Owners', filters.owners !== null],
		['Modified', filters.modified !== null],
		['Documentation', filters.documentation !== null],
		['Data Types', filters.dataTypes !== null],
		['Columns Count', filters.columnsCount !== null],
		['Certification', filters.certification !== null],
		['Attributes Count', filters.attributesCount !== null],
		['Search In Description', filters.description !== DEFAULT_DISCOVERY_FILTERS.description],
		['Search In Tags', filters.tagNames !== DEFAULT_DISCOVERY_FILTERS.tagNames],
	];
	const names = sections.filter(([, changed]) => changed).map(([name]) => name);
	return names.length > 0 ? `Filtered by: ${names.join('; ')}` : null;
};

/**
 * Whether any filter narrows which objects come back, as opposed to how the
 * text is matched (Search In Tags, Search In Description).
 *
 * Those are enough to search on with no text at all: the search then browses
 * by filter alone. A panel holding only the matching options has nothing to
 * search for, and stays on the empty page.
 */
export const discoveryFiltersNarrow = (filters: DiscoveryFilters): boolean =>
	filters.objects !== null ||
	filters.tags !== null ||
	filters.data !== null ||
	filters.owners !== null ||
	filters.modified !== null ||
	filters.documentation !== null ||
	filters.dataTypes !== null ||
	filters.columnsCount !== null ||
	filters.certification !== null ||
	filters.attributesCount !== null;

/**
 * Whether these filters exclude everything, so there is nothing to search for.
 *
 * Reachable only through Deselect All, and a real answer rather than an error:
 * a search restricted to no kind of object, to no tag, or to no part of the
 * catalog has nowhere to look. `DiscoveryView` uses it to answer such a
 * search itself, since the request has no way to ask for nothing.
 */
export const discoveryFiltersMatchNothing = (filters: DiscoveryFilters): boolean =>
	filters.objects?.length === 0 ||
	filters.tags?.length === 0 ||
	filters.data?.length === 0 ||
	filters.owners?.length === 0 ||
	filters.dataTypes?.length === 0 ||
	filters.certification?.length === 0;

/**
 * The width every filter's control is laid out in.
 *
 * Fixed, and the panel's own width fixed with it (see `DiscoveryView`), so
 * nothing in the panel moves whatever is chosen: "Selected (12)" and
 * "Selected (100)" fit where "All" sits, a folded section does not narrow the
 * label column, and the Reset link appearing does not shift the footer. The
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
 * Every row the same height — a select field's, 44px with its padding — so a
 * checkbox row is spaced from its neighbours exactly as a select row is.
 * Every row the same way round, whether its control is a select field or a
 * toggle, so the panel reads as one list of settings rather than as a form
 * whose fields happen to sit near some switches.
 */
const FilterRow = ({ icon, title, changed, children }: FilterRowProps) => (
	<div className="col-span-2 grid min-h-11 grid-cols-subgrid items-center gap-x-2 px-4 py-1">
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
		<section className="col-span-2 grid grid-cols-subgrid content-start border-b border-divider py-1 last:border-b-0">
			<button
				type="button"
				onClick={() => setOpen((value) => !value)}
				aria-expanded={open}
				className="group col-span-2 flex w-full cursor-pointer items-center justify-between px-4 py-2 text-sm text-secondary transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-none"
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
	// The design system's menu item: the label, and a check at the far end while it is chosen.
	<button
		type="button"
		role="menuitemcheckbox"
		aria-checked={checked}
		onClick={onToggle}
		className="flex w-full cursor-pointer items-center justify-between gap-1 py-1 pr-2 pl-3 text-left text-sm leading-5 text-body transition-colors hover:bg-action-light-hover hover:text-action-text"
	>
		<span className="truncate">{label}</span>
		{checked && <Icon name={IconName.Checked} className="h-6 w-6 shrink-0" />}
	</button>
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
			panelClassName="w-[220px] overflow-hidden !border-0 !shadow-menu pb-1.5"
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
					<InputsSearch
						borderless
						value={search}
						onChange={setSearch}
						placeholder="Search tags…"
						aria-label="Search tags"
						className="mb-1.5 w-full"
					/>
					<MenuAllRow
						label="All Tags"
						active={allSelected}
						onClick={() => onChange(null)}
					/>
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

const MODIFIED_OPTIONS = [
	{ value: null, label: 'Anytime' },
	{ value: 'never', label: 'Never' },
	{ value: 'today', label: 'Today' },
	{ value: 'week', label: 'This Week' },
	{ value: 'month', label: 'This Month' },
	{ value: 'year', label: 'This Year' },
] as const;

const DOCUMENTATION_OPTIONS = [
	{ value: null, label: 'All' },
	{ value: 'documented', label: 'Documented Only' },
	{ value: 'undocumented', label: 'Not Documented' },
] as const;

const DATA_TYPE_OPTIONS: MultiOption[] = [
	{ value: 'text', label: 'Text' },
	{ value: 'integer', label: 'Integer' },
	{ value: 'decimal', label: 'Decimal' },
	{ value: 'datetime', label: 'Date & Time' },
	{ value: 'boolean', label: 'Boolean' },
	{ value: 'unrecognized', label: 'Unrecognized' },
];

// "Partially certified" is a Term's middle state; "Error" is an attribute
// whose last review found it incompatible. Each kind answers only the states
// it can be in, so a pick of one the kind lacks simply finds none of it.
const certificationOption = (value: CertificationIconFile, label: string): MultiOption => ({
	value,
	label,
	content: (
		<span className="flex items-center gap-1">
			<CertificationFileIcon file={value} />
			{label}
		</span>
	),
});

const CERTIFICATION_OPTIONS: MultiOption[] = [
	certificationOption('certified', 'Certified'),
	certificationOption('partial', 'Partially Certified'),
	certificationOption('pending', 'Pending Approval'),
	certificationOption('error', 'Error'),
];

const queryStatus = (pending: boolean, failed: boolean): 'ready' | 'loading' | 'error' =>
	failed ? 'error' : pending ? 'loading' : 'ready';

/**
 * Who owns a hit. The directory is the one the owner pickers use, so it lists
 * the users and groups an object can actually belong to, each with its avatar.
 */
const OwnersFilter = ({
	selected,
	onChange,
}: {
	selected: string[] | null;
	onChange: (selected: string[] | null) => void;
}) => {
	const { data: owners = [], isPending, error } = useQuery(ownerQueries.all());
	const options: MultiOption[] = [
		// First, as "(Blanks)" is in the tag menu: the question this
		// most often answers is which objects nobody owns yet.
		{
			value: UNASSIGNED_OWNER_FILTER,
			label: 'Unassigned',
			content: <OwnerLabel owner={null} inheritColor />,
		},
		...owners.map((owner) => ({
			value: owner.id,
			label: owner.name,
			content: <OwnerLabel owner={owner} inheritColor />,
		})),
	];
	return (
		<MultiSelectFilter
			label="Owners"
			selected={selected}
			onChange={onChange}
			options={options}
			status={queryStatus(isPending, error !== null)}
			emptyText="No owners exist yet"
			searchPlaceholder="Search owners…"
			allLabel="All Owners"
			panelClassName="w-[241px] overflow-hidden !border-0 !shadow-menu pb-1.5"
		/>
	);
};

/**
 * The filters Discovery offers: every one in the design that the search can
 * act on.
 *
 * Absent on purpose: Zones (hidden from the UI app-wide), Usage, Queries Count, Status, Visuals Count, Duplicated Only and
 * Calculated Only. The catalog holds no data for them (or, for Usage, no
 * definition of High / Medium / Low), so each would be a control that changes
 * nothing.
 */
export const DiscoveryFiltersPanel = ({
	filters,
	onChange,
	onReset,
	onApply,
	dirty,
	hiddenTypes = [],
}: DiscoveryFiltersPanelProps) => {
	const changedCount = changedDiscoveryFilterCount(filters);
	const types = SEARCH_TYPE_TAB_ORDER.filter((type) => !hiddenTypes.includes(type));

	return (
		<div className="flex h-full min-h-0 flex-col">
			{/* Filters are edited freely and searched on Apply, so a person setting
			    several does not run a search per click. Reset goes back to the
			    defaults and searches at once, as it always has. */}
			<div className="flex h-[60px] shrink-0 items-center justify-between gap-3 border-b border-divider px-4">
				<span className="flex items-center gap-1.5">
					<span className="text-base font-semibold text-heading">Filters</span>
					<Icon name={IconName.Filter} className="h-6 w-6 text-body" />
				</span>
				{changedCount > 0 && (
					<button
						type="button"
						onClick={onReset}
						className="cursor-pointer truncate text-xs text-link transition-colors hover:text-link-hover focus-visible:text-link-hover focus-visible:outline-none"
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
						icon={IconName.UserRole}
						title="Owners"
						changed={filters.owners !== null}
					>
						<OwnersFilter
							selected={filters.owners}
							onChange={(owners) => onChange({ ...filters, owners })}
						/>
					</FilterRow>
					<FilterRow
						icon={IconName.Date}
						title="Last Modified"
						changed={filters.modified !== null}
					>
						<SingleSelectFilter
							label="Last modified"
							value={filters.modified}
							onChange={(modified) => onChange({ ...filters, modified })}
							options={MODIFIED_OPTIONS}
						/>
					</FilterRow>
					<FilterRow
						icon={IconName.Description}
						title="Documentation"
						changed={filters.documentation !== null}
					>
						<SingleSelectFilter
							label="Documentation"
							value={filters.documentation}
							onChange={(documentation) => onChange({ ...filters, documentation })}
							options={DOCUMENTATION_OPTIONS}
						/>
					</FilterRow>
					<FilterRow
						icon={IconName.Tag}
						title="Search In Tags"
						changed={filters.tagNames !== DEFAULT_DISCOVERY_FILTERS.tagNames}
					>
						<Checkbox
							checked={filters.tagNames}
							onChange={(tagNames) => onChange({ ...filters, tagNames })}
							aria-label="Search in tags"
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
					<FilterRow
						icon={IconName.DataObjects}
						title="Data Types"
						changed={filters.dataTypes !== null}
					>
						<MultiSelectFilter
							label="Data types"
							selected={filters.dataTypes}
							onChange={(dataTypes) => onChange({ ...filters, dataTypes })}
							options={DATA_TYPE_OPTIONS}
							emptyText="No data types"
							panelClassName="w-[185px] py-1.5"
						/>
					</FilterRow>
					<FilterRow
						icon={IconName.Column}
						title="Columns Count"
						changed={filters.columnsCount !== null}
					>
						<CountFilterField
							label="Columns count"
							value={filters.columnsCount}
							onChange={(columnsCount) => onChange({ ...filters, columnsCount })}
						/>
					</FilterRow>
				</FilterSection>
				<FilterSection title="Semantic">
					<FilterRow
						icon={IconName.Certification}
						title="Certification"
						changed={filters.certification !== null}
					>
						<MultiSelectFilter
							label="Certification"
							selected={filters.certification}
							onChange={(certification) => onChange({ ...filters, certification })}
							options={CERTIFICATION_OPTIONS}
							allLabel="All Status"
							emptyText="No statuses"
							panelClassName="w-[197px] overflow-hidden !border-0 !shadow-menu py-1.5"
						/>
					</FilterRow>
					<FilterRow
						icon={IconName.Attributes}
						title="Attributes Count"
						changed={filters.attributesCount !== null}
					>
						<CountFilterField
							label="Attributes count"
							value={filters.attributesCount}
							onChange={(attributesCount) =>
								onChange({ ...filters, attributesCount })
							}
						/>
					</FilterRow>
				</FilterSection>
			</div>
			{/* Pinned under the scrolling list, so Apply is always in reach. */}
			<div className="flex shrink-0 items-center justify-end gap-3 border-t border-divider bg-surface-default px-4 py-3">
				<Button
					theme={ButtonTheme.Primary}
					size={Size.REGULAR}
					type="button"
					onClick={onApply}
					disabled={!dirty}
				>
					Apply Filters
				</Button>
			</div>
		</div>
	);
};
