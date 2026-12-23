// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState, type ReactNode } from 'react';

import { Button, SelectButton } from '@/common/Button';
import { Checkbox } from '@/common/Checkbox';
import { Icon, IconName } from '@/common/icons';
import { TextInput } from '@/common/Input/TextInput';
import { InputsSearch } from '@/common/InputsSearch';
import { Popover } from '@/common/Popover';
import { Radio } from '@/common/Radio';
import { ButtonTheme, SelectButtonTheme, Size } from '@/enums/button';
import { PopoverAlign } from '@/enums/popover';
import type { CountFilter, CountFilterOp } from '@/types/search';
import { FilterMenuHeader } from '@/common/FilterMenuHeader';

/** What the closed select field says about a list selection. */
export const selectionSummary = (selected: string[] | null): string => {
	if (selected === null) return 'All';
	if (selected.length === 0) return 'None';
	return `Selected (${selected.length})`;
};

/** The select field every filter shows: its summary, and the chevron. */
const SelectField = ({
	summary,
	open,
	onClick,
	label,
}: {
	summary: string;
	open: boolean;
	onClick: (e: React.MouseEvent) => void;
	label: string;
}) => (
	<SelectButton
		theme={SelectButtonTheme.SelectField}
		onClick={onClick}
		aria-expanded={open}
		aria-label={label}
	>
		<span className="truncate">{summary}</span>
		<Icon
			name={IconName.ChevronRight}
			className="h-6 w-6 shrink-0 rotate-90 text-secondary transition-colors group-hover:text-action-dark-hover"
		/>
	</SelectButton>
);

export type MultiOption = {
	value: string;
	/** Plain text, for searching and as the row's accessible name. */
	label: string;
	/** What the row draws instead of the label, such as an owner with an avatar. */
	content?: ReactNode;
};

type MultiSelectFilterProps = {
	/** The values ticked, or null for every option. */
	selected: string[] | null;
	onChange: (selected: string[] | null) => void;
	options: readonly MultiOption[];
	/** Why there is nothing to pick yet, when that is so: a read in flight or failed. */
	status?: 'ready' | 'loading' | 'error';
	/** What an empty `options` means once loaded, e.g. "No owners exist yet". */
	emptyText: string;
	label: string;
	/** Shows a search box above the rows. */
	searchPlaceholder?: string;
	panelClassName?: string;
	/**
	 * Draws the design's status menu instead of the checkbox one: an "All …" row of
	 * this name on the selected tint, then each option with a check at its end.
	 */
	allLabel?: string;
	/** False where "nothing ticked" cannot be filtered on: the header then offers Select All only, never Deselect All. */
	canDeselectAll?: boolean;
};

/**
 * A multi-select field: the select field, and under it the design system's
 * "Filter By" menu with an AO checkbox per row.
 *
 * The same contract as the tag filter: null is every option, so the menu opens
 * with every box ticked, ticking the last missing box collapses back to null,
 * and clearing the last ticked one is allowed and means "nothing" — which is
 * what makes Deselect All honest. "Every option ticked" reads as no filter
 * rather than as "has one of these", so a kind or an object without a value
 * for the field (an unowned table, say) is not dropped by ticking everything.
 */
export const MultiSelectFilter = ({
	selected,
	onChange,
	options,
	status = 'ready',
	emptyText,
	label,
	searchPlaceholder,
	panelClassName = 'w-[220px] overflow-hidden pb-1.5',
	allLabel,
	canDeselectAll = true,
}: MultiSelectFilterProps) => {
	const [search, setSearch] = useState('');
	const ready = status === 'ready';
	const query = search.trim().toLowerCase();
	const matches = options.filter((option) => option.label.toLowerCase().includes(query));

	const every = options.map((option) => option.value);
	const effective = selected ?? every;

	const toggle = (value: string) => {
		const held = effective.filter((item) => every.includes(item));
		const next = held.includes(value)
			? held.filter((item) => item !== value)
			: [...held, value];
		onChange(every.every((item) => next.includes(item)) ? null : next);
	};

	const emptyMessage =
		status === 'error'
			? `Could not load ${label.toLowerCase()}`
			: status === 'loading'
				? `Loading ${label.toLowerCase()}…`
				: options.length === 0
					? emptyText
					: matches.length === 0
						? 'Nothing matches this search'
						: null;

	return (
		<Popover
			className="w-full"
			align={PopoverAlign.Right}
			panelClassName={panelClassName}
			trigger={({ open, toggle: togglePanel }) => (
				<SelectField
					summary={selectionSummary(selected)}
					open={open}
					onClick={togglePanel}
					label={`Filter by ${label.toLowerCase()}`}
				/>
			)}
		>
			{() => (
				<div className="flex flex-col">
					{/* "Filter By" and its bulk link lead every menu, in place of an "All …" row. */}
					<FilterMenuHeader
						allSelected={selected === null}
						onBulk={
							selected === null && !canDeselectAll
								? undefined
								: () => onChange(selected === null ? [] : null)
						}
						disabled={!ready}
					/>
					{searchPlaceholder !== undefined && (
						<InputsSearch
							borderless
							value={search}
							onChange={setSearch}
							placeholder={searchPlaceholder}
							aria-label={searchPlaceholder}
							className="mb-1.5 w-full"
						/>
					)}
					{/* With no search row between, the header's hairline would sit right on the first row. */}
					<div
						className={`max-h-56 overflow-y-auto [scrollbar-gutter:stable] ${
							searchPlaceholder === undefined ? 'pt-1.5' : ''
						}`}
					>
						{ready &&
							matches.map((option) =>
								allLabel !== undefined ? (
									<button
										key={option.value}
										type="button"
										role="menuitemcheckbox"
										aria-checked={effective.includes(option.value)}
										onClick={() => toggle(option.value)}
										// "AO-IL Menu Items": the row, then a check at its far end.
										className="flex w-full cursor-pointer items-center justify-between gap-1 min-h-8 py-1 pr-2 pl-3 text-left text-sm leading-5 whitespace-nowrap text-body transition-colors hover:bg-action-light-hover hover:text-action-text"
									>
										{option.content ?? (
											<span className="truncate">{option.label}</span>
										)}
										{effective.includes(option.value) && (
											<Icon
												name={IconName.Checked}
												className="h-6 w-6 shrink-0"
											/>
										)}
									</button>
								) : (
									<label
										key={option.value}
										// The menu item with a checkbox: 24px AO checkbox, then the label.
										className="group flex w-full cursor-pointer items-center gap-1 min-h-8 py-1 pr-2 pl-3 text-sm leading-5 text-body hover:bg-action-light-hover hover:text-action-text"
									>
										<Checkbox
											checked={effective.includes(option.value)}
											onChange={() => toggle(option.value)}
											aria-label={option.label}
											groupHover
										/>
										{option.content ?? (
											<span className="truncate">{option.label}</span>
										)}
									</label>
								),
							)}
						{emptyMessage !== null && (
							<p className="px-2 py-1.5 text-xs text-secondary">{emptyMessage}</p>
						)}
					</div>
				</div>
			)}
		</Popover>
	);
};

type SingleSelectFilterProps<T extends string> = {
	/** The chosen option's value, or null for the first, unfiltered one. */
	value: T | null;
	onChange: (value: T | null) => void;
	/** The unfiltered option first, with a null value. */
	options: readonly { value: T | null; label: string }[];
	label: string;
};

/**
 * A single-choice field: the design system's plain menu, one row per option
 * with the chosen one on the selected tint. Choosing closes the menu.
 */
export const SingleSelectFilter = <T extends string>({
	value,
	onChange,
	options,
	label,
}: SingleSelectFilterProps<T>) => (
	<Popover
		className="w-full"
		align={PopoverAlign.Right}
		panelClassName="w-[170px] py-1.5"
		trigger={({ open, toggle }) => (
			<SelectField
				summary={options.find((option) => option.value === value)?.label ?? ''}
				open={open}
				onClick={toggle}
				label={`Filter by ${label.toLowerCase()}`}
			/>
		)}
	>
		{({ close }) => (
			<div role="listbox" aria-label={label} className="flex flex-col">
				{options.map((option) => {
					const chosen = option.value === value;
					return (
						<button
							key={option.label}
							type="button"
							role="option"
							aria-selected={chosen}
							onClick={() => {
								onChange(option.value);
								close();
							}}
							className={`w-full cursor-pointer py-1.5 pl-4 text-left text-sm leading-5 whitespace-nowrap focus-visible:outline-none ${
								chosen
									? 'bg-action-selected text-action-text'
									: 'text-body hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text'
							}`}
						>
							{option.label}
						</button>
					);
				})}
			</div>
		)}
	</Popover>
);

const COUNT_OPTIONS: { op: CountFilterOp; label: string; symbol: string }[] = [
	{ op: 'gt', label: 'Greater than', symbol: '>' },
	{ op: 'gte', label: 'Greater than or equal to', symbol: '≥' },
	{ op: 'lt', label: 'Less than', symbol: '<' },
	{ op: 'lte', label: 'Less than or equal to', symbol: '≤' },
	{ op: 'eq', label: 'Is equal to', symbol: '=' },
	{ op: 'between', label: 'Is between', symbol: '' },
];

/** What the closed field says about a comparison. */
export const countSummary = (value: CountFilter | null): string => {
	if (value === null) return 'All';
	if (value.op === 'between') return `${value.value} – ${value.value_to}`;
	const symbol = COUNT_OPTIONS.find((option) => option.op === value.op)?.symbol ?? '';
	return `${symbol} ${value.value}`;
};

const parseCount = (raw: string): number | null => {
	if (!/^\d+$/.test(raw.trim())) return null;
	return Number(raw.trim());
};

const CountMenu = ({
	value,
	onApply,
	close,
}: {
	value: CountFilter | null;
	onApply: (value: CountFilter | null) => void;
	close: () => void;
}) => {
	// Edited as a draft and committed by Apply, as the design's footer has it:
	// picking an operator or typing a value changes nothing until then.
	const [op, setOp] = useState<CountFilterOp | null>(value?.op ?? null);
	const [from, setFrom] = useState(value === null ? '' : String(value.value));
	const [to, setTo] = useState(value?.value_to === undefined ? '' : String(value.value_to));

	const needsTo = op === 'between';
	const fromNumber = parseCount(from);
	const toNumber = parseCount(to);
	const valid = op === null || (fromNumber !== null && (!needsTo || toNumber !== null));

	const apply = () => {
		if (!valid) return;
		if (op === null || fromNumber === null) {
			onApply(null);
		} else if (needsTo && toNumber !== null) {
			onApply({
				op,
				value: Math.min(fromNumber, toNumber),
				value_to: Math.max(fromNumber, toNumber),
			});
		} else {
			onApply({ op, value: fromNumber });
		}
		close();
	};

	// The "All" row leads the menu on the grey header fill, like the "Filter By" row of the checkbox menus.
	const radio = (option: CountFilterOp | null, text: string, header = false) => (
		<label
			className={`flex w-full cursor-pointer items-center gap-1 pl-3 text-sm leading-5 text-body ${
				header ? 'border-b border-(--color-menu-divider) bg-surface-header py-2.5' : 'py-1'
			}`}
		>
			<Radio
				name="count-op"
				checked={op === option}
				onChange={() => setOp(option)}
				aria-label={text}
			/>
			<span>{text}</span>
		</label>
	);
	const divider = (
		<div className="flex py-1.5" role="separator">
			<div className="h-px flex-1 bg-(--color-menu-divider)" />
		</div>
	);

	return (
		<div className="flex flex-col">
			{radio(null, 'All', true)}
			<div className="flex flex-col pt-1.5">
				{COUNT_OPTIONS.map((option) => (
					<div key={option.op}>{radio(option.op, option.label)}</div>
				))}
			</div>
			{divider}
			<p className="py-1.5 pl-4 text-sm leading-5 text-secondary">Enter Values</p>
			<div className="flex items-center gap-2 px-4 pb-1.5">
				<TextInput
					inputMode="numeric"
					placeholder="Value"
					aria-label={needsTo ? 'From value' : 'Value'}
					value={from}
					disabled={op === null}
					error={from !== '' && fromNumber === null}
					onChange={(e) => setFrom(e.target.value)}
					className="min-w-0 flex-1"
				/>
				{needsTo && (
					<>
						<span className="text-base text-secondary">-</span>
						<TextInput
							inputMode="numeric"
							placeholder="Value"
							aria-label="To value"
							value={to}
							error={to !== '' && toNumber === null}
							onChange={(e) => setTo(e.target.value)}
							className="min-w-0 flex-1"
						/>
					</>
				)}
			</div>
			{divider}
			<div className="flex items-center justify-end gap-[5px] px-4 py-2">
				<Button theme={ButtonTheme.Outline} size={Size.SMALL} onClick={close}>
					Cancel
				</Button>
				<Button
					theme={ButtonTheme.Primary}
					size={Size.SMALL}
					onClick={apply}
					disabled={!valid}
				>
					Apply
				</Button>
			</div>
		</div>
	);
};

/**
 * A numeric-comparison field: the design system's radio menu with an operator
 * list, value inputs and Cancel / Apply. Nothing is sent until Apply.
 */
export const CountFilterField = ({
	value,
	onChange,
	label,
}: {
	value: CountFilter | null;
	onChange: (value: CountFilter | null) => void;
	label: string;
}) => (
	<Popover
		className="w-full"
		align={PopoverAlign.Right}
		panelClassName="w-[280px] overflow-hidden pb-1.5"
		trigger={({ open, toggle }) => (
			<SelectField
				summary={countSummary(value)}
				open={open}
				onClick={toggle}
				label={`Filter by ${label.toLowerCase()}`}
			/>
		)}
	>
		{({ close }) => <CountMenu value={value} onApply={onChange} close={close} />}
	</Popover>
);
