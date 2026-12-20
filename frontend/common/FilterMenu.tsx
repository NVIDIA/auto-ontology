// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';

import { CertificationFileIcon, type CertificationIconFile } from '@/common/CertificationBadge';
import { Icon, IconName } from '@/common/icons';
import { MenuAllRow } from '@/common/MenuAllRow';
import { FilterMenuHeader } from '@/common/FilterMenuHeader';
import { InputsSearch } from '@/common/InputsSearch';
import { OwnerLabel } from '@/common/OwnerLabel';
import { Popover } from '@/common/Popover';
import { TOOLBAR_BUTTON } from '@/common/SortMenu';
import type { Owner } from '@/types/owners';

/** One choice in a filter group. */
export type FilterOption = {
	value: string;
	label: string;
	owner?: Owner;
	icon?: IconName;
	/** A certification status icon drawn ahead of the label. */
	certification?: CertificationIconFile;
};

/** One "Filter By" group: its label, its choices, and whether only one may be chosen. */
export type FilterGroup = {
	key: string;
	label: string;
	options: FilterOption[];
	/** Choosing an option replaces the current one instead of adding to it. */
	single?: boolean;
	/** Adds the design's "All …" row ("All Status") ahead of the options. */
	allLabel?: string;
};

type FilterMenuProps = {
	groups: FilterGroup[];
	/** The chosen values of each group, by group key. */
	selected: Record<string, string[]>;
	onChange: (groupKey: string, values: string[]) => void;
	onReset: () => void;
};

/** "AO-IL Menu Items": a 32px row with 16px left padding, hovering to the action's light tint. */
const ROW =
	'flex h-8 w-full items-center justify-between pr-2 pl-4 text-left text-sm text-body transition-colors hover:bg-action-light-hover hover:text-action-text';

/** A list longer than this gets a search field in its dropdown. */
const SEARCH_THRESHOLD = 8;

const LINK_BUTTON =
	'text-link transition-colors hover:text-link-hover disabled:cursor-default disabled:text-disabled disabled:hover:text-disabled';

const toggled = (values: string[], value: string): string[] =>
	values.includes(value) ? values.filter((held) => held !== value) : [...values, value];

/** One group's dropdown: its options with a tick on each chosen one, and a search field when the list is long. */
export const FilterDropdown = ({
	options,
	selected,
	single,
	onChange,
	searchable: forceSearchable = false,
	allLabel,
}: {
	options: FilterOption[];
	selected: string[];
	single: boolean;
	onChange: (values: string[]) => void;
	/** Shows the "Filter By" header and search field whatever the list's length. */
	searchable?: boolean;
	allLabel?: string;
}) => {
	const [query, setQuery] = useState('');
	// Stays visible while a query is applied, so a list that shrinks under it can still be cleared.
	const searchable = forceSearchable || options.length > SEARCH_THRESHOLD || query !== '';
	const needle = query.trim().toLowerCase();
	const shown = needle ? options.filter((o) => o.label.toLowerCase().includes(needle)) : options;
	const allSelected = options.length > 0 && selected.length === options.length;
	return (
		<div className="absolute top-full right-0 left-0 z-10 mt-1 rounded-lg bg-surface-default shadow-menu dark:bg-[var(--color-surface-default)]">
			{searchable && (
				<>
					{single ? (
						<div className="rounded-t-lg border-b border-[var(--color-menu-divider)] bg-surface-header px-4 py-3 text-sm leading-5 text-secondary">
							Filter By
						</div>
					) : (
						<FilterMenuHeader
							allSelected={allSelected}
							onBulk={() => onChange(allSelected ? [] : options.map((o) => o.value))}
						/>
					)}
					<InputsSearch
						borderless
						value={query}
						onChange={setQuery}
						aria-label="Search filter options"
						className="mb-1.5 w-full"
					/>
				</>
			)}
			<div
				role="menu"
				className={`max-h-64 overflow-y-auto ${searchable || (allLabel !== undefined && !single && needle === '') ? 'pb-1.5' : 'py-1.5'}`}
			>
				{allLabel !== undefined && !single && needle === '' && (
					<MenuAllRow
						label={allLabel}
						active={selected.length === 0}
						onClick={() => onChange([])}
					/>
				)}
				{shown.length === 0 ? (
					<p className="py-1.5 pl-4 text-sm text-secondary">
						{options.length === 0 ? 'Nothing to filter by' : 'No matches'}
					</p>
				) : (
					shown.map((option) => (
						<button
							key={option.value}
							type="button"
							role="menuitemcheckbox"
							aria-checked={selected.includes(option.value)}
							onClick={() =>
								onChange(
									single
										? selected.includes(option.value)
											? []
											: [option.value]
										: toggled(selected, option.value),
								)
							}
							className={ROW}
						>
							{option.owner ? (
								<OwnerLabel owner={option.owner} inheritColor />
							) : (
								<span className="flex min-w-0 items-center gap-1">
									{option.certification != null && (
										<CertificationFileIcon file={option.certification} />
									)}
									{option.icon != null && (
										<Icon
											name={option.icon}
											className="h-6 w-6 shrink-0"
											aria-hidden
										/>
									)}
									<span className="truncate">{option.label}</span>
								</span>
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

/** "AO-IL Select" pill: 1px action-main border, 12px action-main text, a 24px arrow; fills on hover (inside a `group`) or while open. */
export const FilterPill = ({ isOpen, filtered }: { isOpen: boolean; filtered: boolean }) => (
	<span
		className={`inline-flex items-center gap-1 rounded-lg border py-px pr-1 pl-2 text-xs leading-[18px] transition-colors ${
			isOpen
				? 'border-transparent bg-[var(--color-action-button-hover)] text-on-button'
				: 'border-action text-action-text group-hover:border-transparent group-hover:bg-[var(--color-action-button-hover)] group-hover:text-on-button'
		}`}
	>
		{filtered ? 'Filtered' : 'All'}
		<Icon
			name={IconName.ChevronDown}
			className={`h-6 w-6 shrink-0 transition-transform ${isOpen ? 'rotate-180' : ''}`}
		/>
	</span>
);

/**
 * The design system's "Filter By" menu behind its 36px toolbar button: a header
 * with a Reset link, then one "AO-IL Select" pill per group (All, or Filtered)
 * that opens that group's options. The Glossary's filter, shared so every list
 * filters the same way.
 */
export const FilterMenu = ({ groups, selected, onChange, onReset }: FilterMenuProps) => {
	const [expanded, setExpanded] = useState<string | null>(null);
	const active = groups.some((group) => (selected[group.key] ?? []).length > 0);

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
						<span className="text-secondary">Filter By</span>
						{active && (
							<button
								type="button"
								onClick={() => {
									onReset();
									setExpanded(null);
								}}
								className={LINK_BUTTON}
							>
								Reset
							</button>
						)}
					</div>
					{groups.map((group) => {
						const chosen = selected[group.key] ?? [];
						const isOpen = expanded === group.key;
						return (
							<div key={group.key} className="relative">
								<button
									type="button"
									aria-haspopup="menu"
									aria-expanded={isOpen}
									onClick={() => setExpanded(isOpen ? null : group.key)}
									className="group flex w-full items-center justify-between py-1 pr-3 pl-4 text-left text-sm text-body"
								>
									<span>{group.label}</span>
									<FilterPill isOpen={isOpen} filtered={chosen.length > 0} />
								</button>
								{isOpen && (
									<FilterDropdown
										options={group.options}
										selected={chosen}
										single={group.single ?? false}
										allLabel={group.allLabel}
										onChange={(values) => onChange(group.key, values)}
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
