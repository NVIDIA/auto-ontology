// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Icon, IconName } from '@/common/icons';
import { Popover } from '@/common/Popover';
import { PopoverAlign } from '@/enums/popover';
import { fieldBorder } from './fieldStyles';

export type DropdownOption<T extends string | number> = { value: T; label: string };

export type DropdownProps<T extends string | number> = {
	value: T;
	options: DropdownOption<T>[];
	onChange: (value: T) => void;
	id?: string;
	disabled?: boolean;
	error?: boolean;
	/** The id of the text that explains an error or hint, read with the field. */
	'aria-describedby'?: string;
	placeholder?: string;
	'aria-label'?: string;
	'data-testid'?: string;
};

/**
 * The design system's dropdown: the 36px field of `TextInput` that opens the
 * "Dropdown Menus" panel (8px radius, menu shadow, "Menu Items" rows) as wide
 * as the field, in place of the browser's own select list.
 */
export const Dropdown = <T extends string | number>({
	value,
	options,
	onChange,
	id,
	disabled = false,
	error = false,
	'aria-describedby': describedBy,
	placeholder,
	'aria-label': ariaLabel,
	'data-testid': testId,
}: DropdownProps<T>) => {
	const selected = options.find((option) => option.value === value);
	return (
		<Popover
			className="block w-full"
			align={PopoverAlign.Stretch}
			menu
			disabled={disabled}
			placement="auto"
			surfaceClassName="rounded-lg bg-[var(--color-menu-surface)] shadow-menu"
			panelClassName="max-h-64 overflow-y-auto py-1.5"
			trigger={({ open, toggle }) => (
				<button
					id={id}
					type="button"
					disabled={disabled}
					onClick={toggle}
					aria-haspopup="listbox"
					aria-expanded={open}
					aria-label={ariaLabel}
					aria-describedby={describedBy}
					data-testid={testId}
					className={`flex h-9 w-full cursor-pointer items-center justify-between gap-1 rounded-lg border bg-surface-default py-1.5 pr-1 pl-3 text-left text-sm outline-none hover:text-secondary focus:ring-1 disabled:cursor-default disabled:text-disabled disabled:hover:text-disabled ${fieldBorder(error)} ${selected ? 'text-body' : 'text-disabled'}`}
				>
					<span className="min-w-0 flex-1 truncate">
						{selected?.label ?? placeholder ?? ''}
					</span>
					<Icon
						name={IconName.ChevronDown}
						className={`h-6 w-6 shrink-0 ${disabled ? 'text-disabled' : 'text-body'}`}
						aria-hidden
					/>
				</button>
			)}
		>
			{({ close }) => (
				<div role="listbox">
					{options.map((option) => {
						const isSelected = option.value === value;
						return (
							<button
								key={option.value}
								type="button"
								role="menuitemradio"
								aria-checked={isSelected}
								onClick={() => {
									close();
									onChange(option.value);
								}}
								className="flex w-full cursor-pointer items-center gap-1 px-3 py-1 text-left text-sm text-body hover:bg-action-light-hover hover:text-action-text"
							>
								<span className="min-w-0 flex-1 truncate">{option.label}</span>
							</button>
						);
					})}
				</div>
			)}
		</Popover>
	);
};
