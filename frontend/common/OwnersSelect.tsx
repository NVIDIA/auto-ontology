// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import { Icon, IconName } from '@/common/icons';
import { initials } from '@/common/OwnerLabel';
import { Popover } from '@/common/Popover';
import { UserAvatar } from '@/common/UserAvatar';
import { groupAvatarStyle } from '@/lib/owners';
import { PopoverAlign } from '@/enums/popover';
import type { OwnerKind } from '@/types/owners';

export type OwnerOption = {
	id: string;
	name: string;
	kind: OwnerKind;
	color: string | null;
	/** A user's photo, when they set one on My Profile. */
	image?: string | null;
};

const UNASSIGNED_LABEL = 'Unassigned';

/** Design system "AO-IL Menu Items": 14/20 text, 4px vertical padding, 24px leading icon. */
const ITEM_BASE =
	'flex w-full items-center justify-between py-1 pr-2 pl-3 text-left text-sm leading-5 transition-colors';

const Avatar = ({ owner }: { owner: OwnerOption | null }) => {
	if (owner == null) {
		return (
			<span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-action-selected text-action-text">
				<Icon name={IconName.User} className="h-6 w-6" />
			</span>
		);
	}
	if (owner.kind === 'group') {
		// The group's colour as a circle, as OwnerLabel draws it.
		return (
			<span
				className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full"
				// The group's colour is user data, so it cannot be a Tailwind class; tint and glyph as on the Groups page.
				style={groupAvatarStyle(owner.color)}
			>
				<Icon name={IconName.Users} className="h-5 w-5" />
			</span>
		);
	}
	if (owner.image) {
		return (
			<UserAvatar size="md" image={owner.image}>
				{null}
			</UserAvatar>
		);
	}
	return (
		<span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-action text-xs font-semibold text-on-main">
			{initials(owner.name)}
		</span>
	);
};

const SectionHeading = ({ children }: { children: string }) => (
	<p className="pt-2.5 pb-1.5 pl-4 text-sm leading-5 text-secondary">{children}</p>
);

const OwnerItem = ({
	owner,
	selected,
	onSelect,
}: {
	owner: OwnerOption | null;
	selected: boolean;
	onSelect: () => void;
}) => (
	<button
		type="button"
		role="option"
		aria-selected={selected}
		onClick={onSelect}
		// Selected and hover are the design's "Action/Action Selected" and
		// "Action/Action Light Hover" fills with the brand-green text.
		className={`${ITEM_BASE} ${
			selected
				? 'bg-action-selected text-action-text'
				: 'text-body hover:bg-action-light-hover hover:text-action-text'
		}`}
	>
		<span className="flex min-w-0 items-center gap-1">
			<Avatar owner={owner} />
			<span className="truncate">{owner?.name ?? UNASSIGNED_LABEL}</span>
		</span>
	</button>
);

// Moves focus between the option buttons of a listbox, as Up and Down do in the
// listbox pattern; the browser scrolls the focused option into view.
const moveOptionFocus = (list: HTMLElement, from: Element | null, step: 1 | -1) => {
	const options = Array.from(list.querySelectorAll<HTMLElement>('[role="option"]'));
	if (options.length === 0) return;
	const index = from == null ? -1 : options.indexOf(from as HTMLElement);
	const next = index === -1 ? (step === 1 ? 0 : options.length - 1) : index + step;
	options[Math.min(options.length - 1, Math.max(0, next))]?.focus();
};

const OwnersMenu = ({
	owners,
	value,
	onSelect,
}: {
	owners: OwnerOption[];
	value: string;
	onSelect: (ownerId: string) => void;
}) => {
	const [query, setQuery] = useState('');
	const needle = query.trim().toLowerCase();
	const matches = (name: string): boolean => needle === '' || name.toLowerCase().includes(needle);
	const users = owners.filter((owner) => owner.kind === 'user' && matches(owner.name));
	const groups = owners.filter((owner) => owner.kind === 'group' && matches(owner.name));
	const showUnassigned = matches(UNASSIGNED_LABEL);
	const empty = !showUnassigned && users.length === 0 && groups.length === 0;
	const firstMatch = showUnassigned ? '' : (users[0]?.id ?? groups[0]?.id);

	return (
		<div data-owners-menu className="flex max-h-80 flex-col">
			{/* "Search" row, with the design's 1px divider under it. */}
			<div className="flex shrink-0 items-center justify-between border-b border-divider py-1 pr-2 pl-4">
				<input
					autoFocus
					type="text"
					value={query}
					onChange={(event) => setQuery(event.target.value)}
					onKeyDown={(event) => {
						// Enter confirms an IME candidate while composing; it must not pick an owner.
						if (
							event.key === 'Enter' &&
							!event.nativeEvent.isComposing &&
							firstMatch !== undefined
						) {
							event.preventDefault();
							onSelect(firstMatch);
						}
						if (event.key === 'ArrowDown') {
							event.preventDefault();
							const list = event.currentTarget
								.closest('[data-owners-menu]')
								?.querySelector<HTMLElement>('[role="listbox"]');
							if (list != null) moveOptionFocus(list, null, 1);
						}
					}}
					placeholder="Search"
					aria-label="Search owners"
					className="min-w-0 flex-1 bg-transparent text-sm leading-5 text-body outline-none placeholder:text-secondary"
				/>
				{query === '' ? (
					<Icon name={IconName.Search} className="h-6 w-6 shrink-0 text-body" />
				) : (
					// The search icon turns into a clear button once there is text.
					<button
						type="button"
						aria-label="Clear search"
						onClick={() => setQuery('')}
						className="shrink-0 text-body"
					>
						<Icon name={IconName.Close} className="h-6 w-6" />
					</button>
				)}
			</div>
			<div
				role="listbox"
				aria-label="Owner"
				className="min-h-0 overflow-y-auto pb-1.5"
				onKeyDown={(event) => {
					if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
					event.preventDefault();
					moveOptionFocus(
						event.currentTarget,
						document.activeElement,
						event.key === 'ArrowDown' ? 1 : -1,
					);
				}}
			>
				{(showUnassigned || users.length > 0) && (
					<>
						<SectionHeading>Users</SectionHeading>
						{showUnassigned && (
							<OwnerItem
								owner={null}
								selected={value === ''}
								onSelect={() => onSelect('')}
							/>
						)}
						{users.map((owner) => (
							<OwnerItem
								key={owner.id}
								owner={owner}
								selected={owner.id === value}
								onSelect={() => onSelect(owner.id)}
							/>
						))}
					</>
				)}
				{groups.length > 0 && (
					<>
						{(showUnassigned || users.length > 0) && (
							<div className="py-1.5">
								<div className="h-px bg-divider" />
							</div>
						)}
						<SectionHeading>Groups</SectionHeading>
						{groups.map((owner) => (
							<OwnerItem
								key={owner.id}
								owner={owner}
								selected={owner.id === value}
								onSelect={() => onSelect(owner.id)}
							/>
						))}
					</>
				)}
				{empty && (
					<p className="py-1.5 pl-4 text-sm leading-5 text-secondary">No owners found</p>
				)}
			</div>
		</div>
	);
};

/**
 * One owner, or nobody, picked from the design system's "Users & Search"
 * dropdown. Users and groups are separate sections in the list, which is how
 * an id that could be either stays obvious.
 */
export const OwnersSelect = ({
	owners,
	value,
	onChange,
	disabled = false,
	variant = 'field',
}: {
	owners: OwnerOption[];
	/** Empty when the object is unassigned. */
	value: string;
	onChange: (ownerId: string) => void;
	disabled?: boolean;
	/**
	 * `cell` is for a table cell: no border, and the trigger bleeds out to the
	 * cell's edges so the menu, which takes the trigger's width, is as wide as
	 * the column. `plain` is borderless too but stays the width it is given, and
	 * the menu takes that width.
	 */
	variant?: 'field' | 'cell' | 'plain';
}) => {
	const cell = variant === 'cell';
	const stretch = variant !== 'field';
	const selected = owners.find((owner) => owner.id === value) ?? null;
	return (
		<Popover
			className="w-full"
			// An open menu closes when the control is disabled, so a pick cannot land mid-save.
			disabled={disabled}
			restoreFocus
			align={stretch ? PopoverAlign.Stretch : PopoverAlign.Right}
			// The panel's default surface is a bordered card with a large shadow;
			// the design's menu has neither, only "Shadow - Menus" on the default
			// background, hence the importants. Its right edge meets the trigger's.
			panelClassName={`${stretch ? '' : 'w-60 '}overflow-hidden border-0! bg-surface-default! shadow-menu! dark:border-0! dark:bg-surface-default!`}
			trigger={({ open, toggle }) => (
				<button
					type="button"
					onClick={toggle}
					disabled={disabled}
					aria-label="Owner"
					aria-haspopup="listbox"
					aria-expanded={open}
					// "AO-IL Inputs and Dropdowns": 36px, 8px radius, divider border; the
					// text is secondary on hover, primary while open, disabled when off.
					className={`flex h-9 items-center justify-between py-1.5 text-sm leading-5 focus-visible:ring-2 focus-visible:ring-action/40 focus-visible:outline-none ${
						cell
							? // No fade: it changes with the row's hover, which is instant.
								'-mx-5 -my-1.5 w-[calc(100%+2.5rem)] bg-transparent px-5'
							: 'transition-colors w-full rounded-lg border border-divider bg-surface-default pr-1 pl-3'
					} ${
						disabled
							? 'cursor-default text-disabled'
							: cell
								? // The row's hover tints the name and the arrow with it.
									'text-inherit'
								: open
									? 'text-body'
									: 'text-body hover:bg-action-light-hover hover:text-action-text'
					}`}
				>
					<span className="flex min-w-0 items-center gap-1">
						<Avatar owner={selected} />
						<span className="truncate">{selected?.name ?? UNASSIGNED_LABEL}</span>
					</span>
					{/* The full down arrow; it takes the trigger's text colour. */}
					<Icon name={IconName.ArrowDownFull} className="h-6 w-6 shrink-0" />
				</button>
			)}
		>
			{({ close }) => (
				<OwnersMenu
					owners={owners}
					value={value}
					onSelect={(ownerId) => {
						close();
						if (!disabled) onChange(ownerId);
					}}
				/>
			)}
		</Popover>
	);
};
