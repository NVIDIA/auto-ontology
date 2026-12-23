// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * The design system's "AO-IL Inputs and Dropdowns" field: white fill, 1px
 * Grey 200 stroke (red when in error), 8px corners, 12px/8px padding, Body 14
 * text. The placeholder and a disabled value are Text/Disabled, a hovered
 * value is Text/Secondary, and text being typed or selected is highlighted
 * in Text/Text-Edit. The design draws no focus stroke, so a focused
 * field uses the search bar's: the Grey 300 - Strong token (#d3d4d6, dark
 * #3f3f46) as a border plus a 1px ring.
 */
export const FIELD_BASE =
	'w-full rounded-lg border bg-surface-default text-body outline-none selection:bg-text-edit placeholder:text-disabled hover:text-secondary focus:ring-1 focus:text-body disabled:text-disabled disabled:hover:text-disabled';

export const FIELD_SIZE = {
	regular: 'px-3 py-2 text-sm',
	small: 'px-2 py-1 text-xs',
} as const;

export const fieldBorder = (error: boolean): string =>
	error
		? 'border-error focus:border-error focus:ring-error'
		: 'border-[var(--color-menu-divider)] focus:border-[#d3d4d6] focus:ring-[#d3d4d6] dark:focus:border-[#3f3f46] dark:focus:ring-[#3f3f46]';

export const FIELD_LABEL = 'block text-sm font-semibold text-body';

export type FieldSize = keyof typeof FIELD_SIZE;
