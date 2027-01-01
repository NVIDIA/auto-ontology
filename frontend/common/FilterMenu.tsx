// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';

import { CertificationFileIcon, type CertificationIconFile } from '@/common/CertificationBadge';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { Popover } from '@/common/Popover';
import { TOOLBAR_BUTTON } from '@/common/SortMenu';
import { MultiSelectFilter, SingleSelectFilter } from '@/components/discoveryPage/FilterControls';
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

const LINK_BUTTON =
	'text-link transition-colors hover:text-link-hover disabled:cursor-default disabled:text-disabled disabled:hover:text-disabled';

/** A list longer than this gets a search field in its dropdown. */
const SEARCH_THRESHOLD = 8;

/** One choice as a menu row's content: an owner with an avatar, or a label with its icons. */
const optionContent = (option: FilterOption): ReactNode =>
	option.owner ? (
		<OwnerLabel owner={option.owner} inheritColor />
	) : (
		<span className="flex min-w-0 items-center gap-1">
			{option.certification != null && <CertificationFileIcon file={option.certification} />}
			{option.icon != null && (
				<Icon name={option.icon} className="h-6 w-6 shrink-0" aria-hidden />
			)}
			<span className="truncate">{option.label}</span>
		</span>
	);

/**
 * One group's field and menu, as Discovery draws them: the select field, and under it
 * the "Filter By" menu. A group holds nothing ticked as "no filter", so Deselect All
 * is not offered; Select All clears the filter.
 */
export const FilterGroupField = ({
	group,
	chosen,
	onChange,
}: {
	group: FilterGroup;
	chosen: string[];
	onChange: (values: string[]) => void;
}) => {
	if (group.single) {
		return (
			<SingleSelectFilter
				label={group.label}
				value={chosen[0] ?? null}
				onChange={(value) => onChange(value === null ? [] : [value])}
				options={[
					{ value: null, label: group.allLabel ?? 'All' },
					...group.options.map((option) => ({
						value: option.value,
						label: option.label,
					})),
				]}
			/>
		);
	}
	const checkStyle =
		group.allLabel !== undefined || group.options.some((option) => option.certification);
	return (
		<MultiSelectFilter
			label={group.label}
			selected={chosen.length === 0 ? null : chosen}
			onChange={(next) => onChange(next ?? [])}
			options={group.options.map((option) => ({
				value: option.value,
				label: option.label,
				content: optionContent(option),
			}))}
			emptyText="Nothing to filter by"
			searchPlaceholder={
				group.options.length > SEARCH_THRESHOLD
					? `Search ${group.label.toLowerCase()}…`
					: undefined
			}
			allLabel={checkStyle ? (group.allLabel ?? 'All') : undefined}
			canDeselectAll={false}
			panelClassName="w-[220px] overflow-hidden !border-0 !shadow-menu pb-1.5"
		/>
	);
};

/**
 * The design system's "Filter By" menu behind its 36px toolbar button: a header
 * with a Reset link, then one "AO-IL Select" pill per group (All, or Filtered)
 * that opens that group's options. The Glossary's filter, shared so every list
 * filters the same way.
 */
export const FilterMenu = ({ groups, selected, onChange, onReset }: FilterMenuProps) => {
	const active = groups.some((group) => (selected[group.key] ?? []).length > 0);

	return (
		<Popover
			className="flex items-center"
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
			panelClassName="w-[300px] overflow-hidden pb-1.5"
			// The groups' menus open as panels of their own: a press in one is not a press outside.
			ignorePress={(target) => !!(target as Element).closest?.('[data-popover-panel]')}
		>
			{() => (
				<div>
					<div className="mb-1.5 flex items-center justify-between rounded-t-lg border-b border-[var(--color-menu-divider)] bg-surface-header px-4 py-3 text-sm leading-5">
						<span className="text-secondary">Filter By</span>
						{active && (
							<button type="button" onClick={onReset} className={LINK_BUTTON}>
								Reset
							</button>
						)}
					</div>
					{groups.map((group) => (
						<div
							key={group.key}
							className="flex min-h-11 items-center justify-between gap-2 px-4 py-1"
						>
							<span className="min-w-0 truncate text-sm text-body">
								{group.label}
							</span>
							<span className="flex w-[112px] shrink-0 justify-end">
								<FilterGroupField
									group={group}
									chosen={selected[group.key] ?? []}
									onChange={(values) => onChange(group.key, values)}
								/>
							</span>
						</div>
					))}
				</div>
			)}
		</Popover>
	);
};
