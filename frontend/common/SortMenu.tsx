// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Icon, IconName } from '@/common/icons';
import { Popover } from '@/common/Popover';

export type SortDirection = 'asc' | 'desc';

export type SortMenuOption = {
	key: string;
	label: string;
};

type SortMenuProps = {
	/** What can be sorted by, in the order they are listed. */
	options: SortMenuOption[];
	sortBy: string;
	direction: SortDirection;
	onChange: (sortBy: string, direction: SortDirection) => void;
	/** Draws the trigger as the design's 36px bordered toolbar button instead of a bare icon. */
	bordered?: boolean;
};

/** "AO-IL Menu Items": a fixed 32px row, checked or not, with 20px text, 16px left padding, hover in the action's light tint. */
const ITEM =
	'flex h-8 w-full items-center justify-between pr-2 pl-4 text-left text-sm text-[#2b3036] transition-colors hover:bg-[#f1f8e5] hover:text-[#76b900] dark:text-[#f0f0f3] dark:hover:bg-[#8ad21a]/12 dark:hover:text-[#8ad21a]';

const TRIGGER_BARE =
	'h-6 w-6 rounded text-[#2b3036] hover:bg-[#f1f8e5] hover:text-[#76b900] dark:text-[#f0f0f3] dark:hover:bg-[#8ad21a]/12 dark:hover:text-[#8ad21a]';

/** The toolbar button: a 36px square with the design's border, hovering to the action tint. */
export const TOOLBAR_BUTTON =
	'h-9 w-9 rounded-lg border border-[#e9eaea] bg-white text-[#2b3036] hover:border-[#76b900] hover:bg-[#f1f8e5] hover:text-[#76b900] dark:border-[#2e2e33] dark:bg-[#18181b] dark:text-[#f0f0f3] dark:hover:border-[#8ad21a] dark:hover:bg-[#8ad21a]/12 dark:hover:text-[#8ad21a]';

/** "AO-IL Menu Items" used as a heading: secondary text, not clickable. */
const HEADING = 'py-1.5 pl-4 text-sm text-[#5a5e64] dark:text-[#b8b8c1]';

const DIRECTIONS: { key: SortDirection; label: string }[] = [
	{ key: 'asc', label: 'Ascending (A-Z)' },
	{ key: 'desc', label: 'Descending (Z-A)' },
];

/**
 * The design system's "Order and Sort" dropdown, behind its Sort Ascending
 * icon button: the direction first, then what to sort by, a check on each
 * current choice. Choosing keeps the menu open so both can be set.
 */
export const SortMenu = ({
	options,
	sortBy,
	direction,
	onChange,
	bordered = false,
}: SortMenuProps) => (
	<Popover
		menu
		// The anchor wraps the button, so it is a flex box too: as a block it would add a line box and push the button to the top of its row.
		className="flex items-center"
		trigger={({ open, toggle }) => (
			<button
				type="button"
				onClick={toggle}
				aria-label="Sort"
				aria-haspopup="menu"
				aria-expanded={open}
				className={`inline-flex items-center justify-center transition-colors ${bordered ? TOOLBAR_BUTTON : TRIGGER_BARE}`}
			>
				<Icon
					name={direction === 'asc' ? IconName.Sort : IconName.SortDescending}
					className="h-6 w-6"
				/>
			</button>
		)}
		panelClassName="w-[220px] overflow-hidden !border-0 !shadow-menu py-1.5"
	>
		{() => (
			<div role="menu">
				<div role="group" aria-labelledby="sort-order-heading">
					<p id="sort-order-heading" className={HEADING}>
						Order By
					</p>
					{DIRECTIONS.map((item) => (
						<button
							key={item.key}
							type="button"
							role="menuitemradio"
							aria-checked={direction === item.key}
							className={ITEM}
							onClick={() => onChange(sortBy, item.key)}
						>
							{item.label}
							{direction === item.key ? (
								<Icon name={IconName.Checked} className="h-6 w-6" />
							) : null}
						</button>
					))}
				</div>
				<div className="py-1.5" role="separator">
					<div className="h-px bg-[#e9eaea] dark:bg-[#2e2e33]" />
				</div>
				<div role="group" aria-labelledby="sort-field-heading">
					<p id="sort-field-heading" className={HEADING}>
						Sort By
					</p>
					{options.map((item) => (
						<button
							key={item.key}
							type="button"
							role="menuitemradio"
							aria-checked={sortBy === item.key}
							className={ITEM}
							onClick={() => onChange(item.key, direction)}
						>
							{item.label}
							{sortBy === item.key ? (
								<Icon name={IconName.Checked} className="h-6 w-6" />
							) : null}
						</button>
					))}
				</div>
			</div>
		)}
	</Popover>
);
