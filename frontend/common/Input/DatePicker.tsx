// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import dayjs, { type Dayjs } from 'dayjs';
import { useEffect, useRef, useState } from 'react';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { Popover } from '@/common/Popover';
import { ButtonTheme, Size } from '@/enums/button';
import { PopoverAlign } from '@/enums/popover';
import { fieldBorder } from './fieldStyles';

/** A day as the form stores it: YYYY-MM-DD, with no time or zone. */
const STORED = 'YYYY-MM-DD';
const SHOWN = 'DD/MM/YYYY';
const WEEKDAYS = ['S', 'M', 'T', 'W', 'T', 'F', 'S'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const YEAR_SPAN = 120;

const parse = (value: string | null | undefined): Dayjs | null => {
	if (!value) return null;
	const day = dayjs(value, STORED, true);
	return day.isValid() ? day : null;
};

const NAV_BUTTON =
	'inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded text-body hover:bg-action-light-hover hover:text-action-text disabled:cursor-default disabled:text-disabled disabled:hover:bg-transparent';

const CELL = 'flex h-[34px] w-[34px] items-center justify-center rounded-full text-xs';

type CalendarProps = {
	value: Dayjs | null;
	max: Dayjs | null;
	min: Dayjs | null;
	onApply: (day: Dayjs) => void;
	/** Empties the field; offered only when there is a day to clear. */
	onClear?: () => void;
};

/**
 * The design system's "AO-IL Date Picker": a month of days under a
 * "June 2024" selector that opens the months, and a year list; a day is picked
 * and then applied.
 */
const Calendar = ({ value, max, min, onApply, onClear }: CalendarProps) => {
	const [draft, setDraft] = useState<Dayjs | null>(value);
	const [shown, setShown] = useState<Dayjs>((value ?? max ?? dayjs()).startOf('month'));
	const [view, setView] = useState<'days' | 'years' | 'months'>('days');
	const rootRef = useRef<HTMLDivElement>(null);
	// A draft carried in from the field may sit outside the bounds.
	const draftInBounds =
		draft != null &&
		!(max != null && draft.isAfter(max, 'day')) &&
		!(min != null && draft.isBefore(min, 'day'));

	const monthDisabled = (month: number): boolean => {
		const start = shown.month(month).startOf('month');
		return (
			(max != null && start.isAfter(max)) ||
			(min != null && start.endOf('month').isBefore(min))
		);
	};

	const firstYear = (max ?? dayjs()).year();
	const years = Array.from({ length: YEAR_SPAN }, (_, index) => firstYear - index);

	// Typing digits in the year list jumps to the first year that starts with
	// them; Enter (or the fourth digit) picks it.
	const [typed, setTyped] = useState('');
	const listRef = useRef<HTMLUListElement>(null);
	const typedTimer = useRef<number>(0);
	const pickYear = (year: number) => {
		setShown(shown.year(year));
		setTyped('');
		setView('months');
	};
	const match = typed ? years.find((year) => String(year).startsWith(typed)) : undefined;
	useEffect(() => {
		if (match == null) return;
		listRef.current
			?.querySelector<HTMLElement>(`[data-year="${match}"]`)
			?.scrollIntoView({ block: 'nearest' });
	}, [match]);
	useEffect(() => {
		if (view !== 'years') return;
		const handleKeyDown = (event: KeyboardEvent) => {
			// Keys pressed elsewhere on the page are not this list's.
			if (!rootRef.current?.contains(event.target as Node)) return;
			if (event.key === 'Enter' && match != null) {
				event.preventDefault();
				pickYear(match);
				return;
			}
			if (event.key === 'Backspace') {
				setTyped((previous) => previous.slice(0, -1));
				return;
			}
			if (!/^\d$/.test(event.key) || event.ctrlKey || event.metaKey) return;
			event.preventDefault();
			window.clearTimeout(typedTimer.current);
			typedTimer.current = window.setTimeout(() => setTyped(''), 1500);
			setTyped((previous) => (previous.length >= 4 ? event.key : previous + event.key));
		};
		document.addEventListener('keydown', handleKeyDown);
		return () => {
			document.removeEventListener('keydown', handleKeyDown);
		};
	});
	useEffect(() => () => window.clearTimeout(typedTimer.current), []);
	// The header button that opened the list is gone, so focus goes to the list,
	// where typed digits are heard.
	useEffect(() => {
		if (view === 'years') listRef.current?.focus({ preventScroll: true });
	}, [view]);

	const leading = shown.startOf('month').day();
	const days = Array.from({ length: shown.daysInMonth() }, (_, index) => shown.date(index + 1));
	const cells: (Dayjs | null)[] = [...Array<null>(leading).fill(null), ...days];

	return (
		<div
			ref={rootRef}
			className={`relative ${view === 'years' ? 'w-[144px]' : 'w-[310px] p-3'}`}
		>
			{view === 'days' ? (
				<div className="mb-2 flex items-center justify-between">
					<button
						type="button"
						// Day, then year, then month, then back to the day.
						onClick={() => setView('years')}
						className="inline-flex cursor-pointer items-center gap-1 rounded py-1.5 pr-1 pl-2 text-sm font-semibold text-heading hover:text-action-text"
						aria-label="Choose month and year"
					>
						{shown.format('MMMM YYYY')}
						<Icon name={IconName.ChevronDown} className="h-6 w-6" aria-hidden />
					</button>
					<div className="flex items-center gap-1">
						<button
							type="button"
							className={NAV_BUTTON}
							aria-label="Previous month"
							disabled={min != null && shown.isSame(min, 'month')}
							onClick={() => setShown(shown.subtract(1, 'month'))}
						>
							<Icon name={IconName.ChevronLeft} className="h-6 w-6" aria-hidden />
						</button>
						<button
							type="button"
							className={NAV_BUTTON}
							aria-label="Next month"
							disabled={max != null && shown.isSame(max, 'month')}
							onClick={() => setShown(shown.add(1, 'month'))}
						>
							<Icon name={IconName.ChevronRight} className="h-6 w-6" aria-hidden />
						</button>
					</div>
				</div>
			) : view === 'months' ? (
				<div className="mb-2 flex items-center justify-center">
					<button
						type="button"
						onClick={() => setView('years')}
						className="inline-flex cursor-pointer items-center gap-1 rounded py-1.5 pr-1 pl-2 text-sm font-semibold text-heading hover:text-action-text"
						aria-label="Choose year"
					>
						{shown.year()}
						<Icon name={IconName.ChevronDown} className="h-6 w-6" aria-hidden />
					</button>
				</div>
			) : null}

			{view === 'days' ? (
				<>
					<div className="grid grid-cols-7 gap-x-2">
						{WEEKDAYS.map((weekday, index) => (
							<span
								key={index}
								className={`${CELL} font-semibold text-secondary`}
								aria-hidden
							>
								{weekday}
							</span>
						))}
					</div>
					<div className="mt-1 grid grid-cols-7 gap-x-2 gap-y-1">
						{cells.map((day, index) => {
							if (day == null)
								return <span key={`blank-${index}`} className={CELL} />;
							const disabled =
								(max != null && day.isAfter(max, 'day')) ||
								(min != null && day.isBefore(min, 'day'));
							const selected = draft?.isSame(day, 'day') === true;
							return (
								<button
									key={day.date()}
									type="button"
									disabled={disabled}
									aria-pressed={selected}
									onClick={() => setDraft(day)}
									className={`${CELL} ${
										selected
											? 'bg-action-button text-on-button'
											: disabled
												? 'cursor-default text-disabled'
												: 'cursor-pointer text-heading hover:bg-action-light-hover hover:text-action-text'
									}`}
								>
									{day.date()}
								</button>
							);
						})}
					</div>
				</>
			) : view === 'years' ? (
				<ul
					ref={listRef}
					tabIndex={-1}
					className="max-h-[224px] w-full overflow-y-auto py-3"
					aria-label="Years"
				>
					{years.map((year) => (
						<li key={year}>
							<button
								type="button"
								data-year={year}
								onClick={() => pickYear(year)}
								className={`flex h-10 w-full cursor-pointer items-center justify-center text-sm ${
									year === (match ?? shown.year())
										? 'bg-action-selected text-action-text'
										: 'text-heading hover:bg-action-light-hover hover:text-action-text'
								}`}
							>
								{year}
							</button>
						</li>
					))}
				</ul>
			) : (
				<>
					<div className="grid grid-cols-4 gap-x-2 gap-y-2 pb-1">
						{MONTHS.map((month, index) => {
							const disabled = monthDisabled(index);
							const selected =
								draft != null &&
								draft.year() === shown.year() &&
								draft.month() === index;
							return (
								<button
									key={month}
									type="button"
									disabled={disabled}
									onClick={() => {
										setShown(shown.month(index));
										setView('days');
									}}
									className={`flex h-9 items-center justify-center rounded-lg text-sm ${
										selected
											? 'bg-action-button text-on-button'
											: disabled
												? 'cursor-default text-disabled'
												: 'cursor-pointer text-heading hover:bg-action-light-hover hover:text-action-text'
									}`}
								>
									{month}
								</button>
							);
						})}
					</div>
				</>
			)}

			{view === 'days' ? (
				<div className="-mx-3 mt-3 -mb-3 flex justify-end gap-2 border-t border-[var(--color-menu-divider)] px-3 py-3">
					{onClear ? (
						<Button
							theme={ButtonTheme.Outline}
							size={Size.REGULAR}
							type="button"
							onClick={onClear}
						>
							Clear
						</Button>
					) : null}
					<Button
						theme={ButtonTheme.Primary}
						size={Size.REGULAR}
						type="button"
						disabled={!draftInBounds}
						onClick={() => {
							if (draft != null && draftInBounds) onApply(draft);
						}}
					>
						Apply
					</Button>
				</div>
			) : null}
		</div>
	);
};

export type DatePickerProps = {
	/** The day, as YYYY-MM-DD, or empty. */
	value: string;
	onChange: (value: string) => void;
	/** Latest day that may be chosen, as YYYY-MM-DD. */
	max?: string;
	/** Earliest day that may be chosen, as YYYY-MM-DD. */
	min?: string;
	id?: string;
	disabled?: boolean;
	error?: boolean;
	/** The id of the text that explains an error or hint, read with the field. */
	'aria-describedby'?: string;
	placeholder?: string;
};

/**
 * A date field: the 36px field of `TextInput` showing the day, which opens the
 * design system's date picker in place of the browser's own calendar.
 */
export const DatePicker = ({
	value,
	onChange,
	max,
	min,
	id,
	disabled = false,
	error = false,
	'aria-describedby': describedBy,
	placeholder = SHOWN,
}: DatePickerProps) => {
	const day = parse(value);
	return (
		<Popover
			className="block w-full"
			align={PopoverAlign.Left}
			disabled={disabled}
			placement="auto"
			surfaceClassName="rounded-lg bg-[var(--color-menu-surface)] shadow-menu"
			trigger={({ open, toggle }) => (
				<button
					id={id}
					type="button"
					disabled={disabled}
					onClick={toggle}
					aria-haspopup="dialog"
					aria-expanded={open}
					aria-describedby={describedBy}
					className={`group flex h-9 w-full cursor-pointer items-center justify-between gap-1 rounded-lg border bg-surface-default py-1.5 pr-1 pl-3 text-left text-sm outline-none hover:text-secondary focus:ring-1 disabled:cursor-default disabled:text-disabled disabled:hover:text-disabled ${fieldBorder(error)} ${day ? 'text-body' : 'text-disabled'}`}
				>
					<span className="min-w-0 flex-1 truncate">
						{day ? day.format(SHOWN) : placeholder}
					</span>
					<Icon
						name={IconName.Date}
						className={`h-6 w-6 shrink-0 ${disabled ? 'text-disabled' : 'text-body group-hover:text-link-hover'}`}
						aria-hidden
					/>
				</button>
			)}
		>
			{({ close }) => (
				<Calendar
					value={day}
					max={parse(max)}
					min={parse(min)}
					onClear={
						day
							? () => {
									close();
									onChange('');
								}
							: undefined
					}
					onApply={(picked) => {
						close();
						onChange(picked.format(STORED));
					}}
				/>
			)}
		</Popover>
	);
};
