// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { Popover } from '@/common/Popover';
import { Tag } from '@/common/Tag';
import { ButtonTheme, Size } from '@/enums/button';
import { PopoverAlign } from '@/enums/popover';
import type { Owner } from '@/types/owners';

const ROW_CLASS_NAME =
	'flex w-full cursor-pointer items-center justify-between gap-1 py-1 pr-2 pl-3 text-left text-sm leading-5 text-body transition-colors hover:bg-action-light-hover hover:text-action-text';

/** Tags a dropdown field shows before the rest are left to "...". */
const FIELD_TAG_LIMIT = 2;

const Divider = () => (
	<div role="separator" className="py-1.5">
		<div className="h-px w-full bg-[var(--color-menu-divider)]" />
	</div>
);

/**
 * Picks any number of users and groups: the chosen ones as removable tags, and
 * a plus that opens the rest, filtered by what is typed.
 */
export const MembersSelect = ({
	options,
	value,
	onChange,
	id,
	variant = 'tags',
	placeholder = 'Select members',
}: {
	options: Owner[];
	value: string[];
	onChange: (value: string[]) => void;
	id?: string;
	/**
	 * `tags` is the chips with a plus. `field` is a full-width dropdown field
	 * like the other form dropdowns, its menu as wide as the field, the chosen
	 * ones shown as tags inside it (the first two, then "...").
	 */
	variant?: 'tags' | 'field';
	placeholder?: string;
}) => {
	const field = variant === 'field';
	const [query, setQuery] = useState('');
	const chosen = value
		.map((memberId) => options.find((option) => option.id === memberId))
		.filter((option): option is Owner => option != null);
	const needle = query.trim().toLowerCase();
	const matches = options.filter((option) => option.name.toLowerCase().includes(needle));
	const sections = [
		{
			kind: 'user',
			title: 'Users',
			allLabel: 'All Users',
			rows: matches.filter((o) => o.kind === 'user'),
		},
		{
			kind: 'group',
			title: 'Groups',
			allLabel: 'All Groups',
			rows: matches.filter((o) => o.kind === 'group'),
		},
	].filter((section) => section.rows.length > 0);

	const toggle = (memberId: string) =>
		onChange(
			value.includes(memberId)
				? value.filter((current) => current !== memberId)
				: [...value, memberId],
		);
	// "All Users" / "All Groups" picks every listed one, or clears them when all are already picked.
	const toggleAll = (rows: Owner[]) => {
		const ids = rows.map((row) => row.id);
		onChange(
			ids.every((memberId) => value.includes(memberId))
				? value.filter((memberId) => !ids.includes(memberId))
				: [...value, ...ids.filter((memberId) => !value.includes(memberId))],
		);
	};

	// Arrow keys, Home and End move focus between the bulk buttons and the options.
	const moveOptionFocus = (event: React.KeyboardEvent<HTMLDivElement>) => {
		if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
		const rows = [...event.currentTarget.querySelectorAll<HTMLElement>('button')];
		if (rows.length === 0) return;
		event.preventDefault();
		const at = rows.indexOf(document.activeElement as HTMLElement);
		const next =
			event.key === 'Home'
				? 0
				: event.key === 'End'
					? rows.length - 1
					: event.key === 'ArrowDown'
						? Math.min(at + 1, rows.length - 1)
						: Math.max(at - 1, 0);
		rows[next]?.focus();
	};

	const tags = chosen.map((member) => (
		<Tag
			key={member.id}
			label={member.name}
			onRemove={() => onChange(value.filter((memberId) => memberId !== member.id))}
		/>
	));

	return (
		<div
			id={field ? undefined : id}
			className={field ? 'flex flex-col gap-2' : 'flex flex-wrap items-center gap-2'}
		>
			{field ? null : tags}
			<Popover
				className={field ? 'w-full' : undefined}
				align={field ? PopoverAlign.Stretch : PopoverAlign.Left}
				placement="auto"
				restoreFocus
				panelClassName={field ? 'p-0' : 'w-80 p-0'}
				onOpenChange={(open) => {
					if (!open) setQuery('');
				}}
				trigger={({ open, toggle }) =>
					field ? (
						<button
							id={id}
							type="button"
							onClick={toggle}
							aria-haspopup="listbox"
							aria-expanded={open}
							// "AO-IL Inputs and Dropdowns": 36px, 8px radius, divider border.
							className={`flex h-9 w-full items-center justify-between rounded-lg border border-divider bg-surface-default py-1.5 pr-1 pl-3 text-sm leading-5 transition-colors focus-visible:ring-2 focus-visible:ring-action/40 focus-visible:outline-none ${
								open
									? 'text-body'
									: 'text-body hover:bg-action-light-hover hover:text-action-text'
							}`}
						>
							{chosen.length === 0 ? (
								<span className="truncate text-secondary">{placeholder}</span>
							) : (
								// The design's field: the chosen ones as tags inside it, then "..." for the rest.
								<span className="flex min-w-0 items-center gap-1">
									{chosen.slice(0, FIELD_TAG_LIMIT).map((member) => (
										<Tag key={member.id} label={member.name} />
									))}
									{chosen.length > FIELD_TAG_LIMIT ? <span>...</span> : null}
								</span>
							)}
							<Icon name={IconName.ChevronDown} className="h-6 w-6 shrink-0" />
						</button>
					) : (
						<Button
							theme={ButtonTheme.Icon}
							size={Size.SMALL}
							iconOnly
							type="button"
							onClick={toggle}
							aria-label="Add member"
						>
							<Icon name={IconName.AddPlus} className="h-6 w-6" aria-hidden />
						</Button>
					)
				}
			>
				{() => (
					<div className="flex flex-col">
						<div className="flex items-center gap-2 border-b border-[var(--color-menu-divider)] py-1 pr-2 pl-4 focus-within:ring-1 focus-within:ring-link focus-within:ring-inset">
							<input
								value={query}
								onChange={(event) => setQuery(event.target.value)}
								placeholder="Search"
								aria-label="Search users and groups"
								autoFocus
								autoComplete="off"
								className="min-w-0 flex-1 bg-transparent text-sm leading-5 text-body outline-none placeholder:text-secondary"
							/>
							<Icon
								name={IconName.Search}
								className="h-6 w-6 shrink-0 text-body"
								aria-hidden
							/>
						</div>
						<div
							className="max-h-80 overflow-y-auto pb-1.5"
							role="listbox"
							aria-label="Members"
							aria-multiselectable
							onKeyDown={moveOptionFocus}
						>
							{sections.length === 0 ? (
								<p className="px-4 py-2 text-sm text-disabled">No matches</p>
							) : (
								sections.map((section, index) => (
									<div key={section.kind}>
										{index > 0 ? <Divider /> : null}
										{field ? null : (
											<>
												<p className="px-4 py-1.5 text-sm leading-5 text-secondary">
													{section.title}
												</p>
												<Divider />
											</>
										)}
										<button
											type="button"
											onClick={() => toggleAll(section.rows)}
											aria-pressed={section.rows.every((row) =>
												value.includes(row.id),
											)}
											className={ROW_CLASS_NAME}
										>
											<span className="inline-flex min-w-0 items-center gap-1">
												<span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-action-selected text-action-text">
													<Icon
														name={
															section.kind === 'user'
																? IconName.User
																: IconName.Users
														}
														className="h-6 w-6"
														aria-hidden
													/>
												</span>
												<span className="truncate">{section.allLabel}</span>
											</span>
											{section.rows.every((row) => value.includes(row.id)) ? (
												<Icon
													name={IconName.Check}
													className="h-6 w-6 shrink-0"
													aria-hidden
												/>
											) : null}
										</button>
										<Divider />
										{section.rows.map((option) => {
											const selected = value.includes(option.id);
											return (
												<button
													key={option.id}
													type="button"
													role="option"
													aria-selected={selected}
													onClick={() => toggle(option.id)}
													className={ROW_CLASS_NAME}
												>
													<OwnerLabel owner={option} inheritColor />
													{selected ? (
														<Icon
															name={IconName.Check}
															className="h-6 w-6 shrink-0"
															aria-hidden
														/>
													) : null}
												</button>
											);
										})}
									</div>
								))
							)}
						</div>
					</div>
				)}
			</Popover>
		</div>
	);
};
