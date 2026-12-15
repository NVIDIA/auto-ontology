// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ButtonHTMLAttributes, ReactNode } from 'react';

import { SelectButtonTheme } from '@/enums/button';

/**
 * Unlike `Button`, a select button's appearance also depends on whether it is
 * currently the chosen option, so each theme carries its own state classes.
 */
type ThemeClasses = {
	base: string;
	selected?: string;
	unselected?: string;
	danger?: string;
};

const listItemBase = 'flex w-full cursor-pointer text-left text-sm transition-colors';
const listItemSelected = 'bg-action-selected font-semibold text-action-text';

const themeClasses: Record<SelectButtonTheme, ThemeClasses> = {
	[SelectButtonTheme.Avatar]: {
		base: 'flex size-7 items-center justify-center overflow-hidden rounded-full transition-colors hover:opacity-90',
	},
	[SelectButtonTheme.ListItem]: {
		base: `${listItemBase} items-center gap-2 rounded-md px-3 py-2`,
		selected: listItemSelected,
		unselected: 'text-body hover:bg-action-light-hover',
		danger: 'text-error-text hover:bg-error-bg dark:hover:bg-error-bg',
	},
	[SelectButtonTheme.ListItemLink]: {
		base: `${listItemBase} items-center justify-between gap-2 rounded-md px-4 py-3`,
		selected: listItemSelected,
		unselected: 'text-body hover:bg-action-light-hover',
	},
	[SelectButtonTheme.ListItemTwoLine]: {
		// The extra right padding keeps the two text rows clear of the trailing
		// action button that these rows are overlaid with.
		//
		// The rows stretch to the row's width rather than shrinking to their
		// text (`items-start`), so a long value has a width to be clipped
		// against instead of running past the edge.
		base: `${listItemBase} flex-col items-stretch rounded-lg px-3 py-2 pr-8`,
		selected: listItemSelected,
		unselected: 'text-body hover:bg-action-light-hover',
	},
	[SelectButtonTheme.SelectField]: {
		base: 'group flex h-9 w-full cursor-pointer items-center justify-between gap-2 rounded-lg border border-divider bg-surface-default px-3 py-2 text-left text-sm text-body outline-none transition-colors focus-visible:border-[var(--color-action)] focus-visible:ring-1 focus-visible:ring-[var(--color-action)] hover:border-transparent hover:bg-action-light-hover hover:text-action-dark-hover',
	},
	[SelectButtonTheme.Switcher]: {
		base: 'cursor-pointer rounded-md px-3 py-1.5 text-sm font-semibold transition-colors',
		selected: 'bg-surface-default text-heading shadow-sm',
		unselected: 'text-secondary hover:text-heading',
	},
};

const getStateClasses = (classes: ThemeClasses, selected: boolean, danger: boolean): string => {
	if (danger) return classes.danger ?? '';
	if (selected) return classes.selected ?? '';
	return classes.unselected ?? '';
};

export type SelectButtonProps = Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'className'> & {
	children: ReactNode;
	theme: SelectButtonTheme;
	selected?: boolean;
	danger?: boolean;
};

export const SelectButton = ({
	children,
	theme,
	selected = false,
	danger = false,
	type = 'button',
	...props
}: SelectButtonProps) => {
	const classes = themeClasses[theme];

	return (
		<button
			{...props}
			type={type}
			aria-pressed={selected || undefined}
			className={[classes.base, getStateClasses(classes, selected, danger)]
				.filter(Boolean)
				.join(' ')}
		>
			{children}
		</button>
	);
};
