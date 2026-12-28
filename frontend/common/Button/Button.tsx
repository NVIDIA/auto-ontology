// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { forwardRef, type ButtonHTMLAttributes } from 'react';

import { ButtonTheme, Size } from '@/enums/button';

// The design system's AO-IL Buttons, Normal / Hover / Disabled, Light and Dark.
// Grey 200 (divider) and Grey 100 (headers) are the theme's menu variables, which
// carry both modes. Every class is spelled out in full so Tailwind finds it.

/** "Green": a filled brand button. */
const GREEN =
	'border border-transparent bg-action-button text-on-button hover:bg-action-button-hover disabled:bg-[var(--color-menu-header)] disabled:text-disabled disabled:hover:bg-[var(--color-menu-header)]';
/** "Green Outline": brand border and text, filled on hover. */
const GREEN_OUTLINE =
	'border border-action bg-transparent text-action-text hover:border-transparent hover:bg-action-button-hover hover:text-on-button disabled:border-[var(--color-menu-divider)] disabled:bg-transparent disabled:text-disabled disabled:hover:border-[var(--color-menu-divider)] disabled:hover:bg-transparent disabled:hover:text-disabled';
/** "Red": the destructive outline, filled on hover. */
const RED =
	'border border-error bg-transparent text-error hover:bg-error hover:text-on-action disabled:border-[var(--color-menu-divider)] disabled:bg-transparent disabled:text-disabled disabled:hover:bg-transparent disabled:hover:text-disabled';
/** "White + Outline": a neutral bordered button. */
const WHITE_OUTLINE =
	'border border-[var(--color-menu-divider)] bg-surface-default text-body hover:border-[var(--color-menu-divider)] hover:bg-action-light-hover hover:text-action-dark-hover disabled:border-transparent disabled:bg-[var(--color-menu-header)] disabled:text-disabled disabled:hover:bg-[var(--color-menu-header)] disabled:hover:text-disabled';
/** "White + Outline" with no fill. */
const WHITE_OUTLINE_CLEAR = WHITE_OUTLINE.replace('bg-surface-default', 'bg-transparent');
/** "Hyperlink + Outline": a neutral border with link-coloured text, lighter on hover. */
const HYPERLINK_OUTLINE =
	'border border-[var(--color-menu-divider)] bg-surface-default text-link hover:text-link-hover disabled:text-link/40 disabled:hover:text-link/40';
/** "Clear": text only, brand colour on hover. */
const CLEAR =
	'border border-transparent bg-transparent text-body hover:text-action-dark-hover disabled:text-disabled disabled:hover:text-disabled';

const themeClasses: Record<ButtonTheme, string> = {
	[ButtonTheme.Primary]: GREEN,
	[ButtonTheme.Secondary]: WHITE_OUTLINE,
	[ButtonTheme.SecondaryClear]: WHITE_OUTLINE_CLEAR,
	[ButtonTheme.Outline]: GREEN_OUTLINE,
	[ButtonTheme.Danger]: RED,
	[ButtonTheme.DangerOutline]: RED,
	[ButtonTheme.DangerSubtle]: RED,
	[ButtonTheme.Minimal]: CLEAR,
	[ButtonTheme.Icon]:
		'border border-transparent bg-transparent text-secondary hover:bg-action-light-hover hover:text-action-fill dark:hover:bg-action-selected dark:hover:text-action-fill-hover disabled:text-disabled disabled:hover:bg-transparent',
	[ButtonTheme.IconNeutral]:
		'border border-transparent bg-transparent text-secondary hover:bg-action-light-hover hover:text-action-fill dark:hover:bg-action-selected dark:hover:text-action-fill-hover disabled:text-disabled disabled:hover:bg-transparent',
	[ButtonTheme.IconDanger]:
		'border border-transparent bg-transparent text-secondary hover:bg-error/10 hover:text-error disabled:text-disabled disabled:hover:bg-transparent',
	[ButtonTheme.Soft]: GREEN_OUTLINE,
	[ButtonTheme.HyperlinkOutline]: HYPERLINK_OUTLINE,
};

const sizeClasses: Record<Size, string> = {
	[Size.SMALL]: 'h-[26px] text-xs',
	[Size.REGULAR]: 'h-9 text-sm',
	[Size.LARGE]: 'h-10 text-sm',
};

const radiusClasses: Record<Size, string> = {
	[Size.SMALL]: 'rounded-lg',
	[Size.REGULAR]: 'rounded-lg',
	[Size.LARGE]: 'rounded-lg',
};

const iconOnlySizeClasses: Record<Size, string> = {
	[Size.SMALL]: 'w-[26px]',
	[Size.REGULAR]: 'w-9',
	[Size.LARGE]: 'w-10',
};

export type IconPosition = 'left' | 'right';

// The design system's icon spacing: the icon's side is tighter (8px, or 4px small)
// and the label's side keeps the usual padding. Every theme has a 1px border (transparent
// on a filled button) that the design's padding is measured inside, so each side is 1px
// less than the design's value: 8px reads as `pl-[7px]`, 16px as `px-[15px]`.
//
// The AO "Clear" button is tighter than the rest at the default size: 8px with no icon,
// and 8px label side / 4px icon side with one (60px and 84px wide, against 76px and 96px).
const setPaddingClasses = (
	size: Size,
	noPadding: boolean,
	iconPosition: IconPosition | undefined,
	clear: boolean,
): string => {
	if (noPadding) return 'p-0';
	if (clear && size !== Size.SMALL) {
		if (iconPosition === 'left') return 'pl-[3px] pr-[7px]';
		if (iconPosition === 'right') return 'pl-[7px] pr-[3px]';
		return 'px-[7px]';
	}
	if (size === Size.SMALL) {
		if (iconPosition === 'left') return 'pl-[3px] pr-[7px]';
		if (iconPosition === 'right') return 'pl-[7px] pr-[3px]';
		return 'px-[7px]';
	}
	if (iconPosition === 'left') return 'pl-[7px] pr-[15px]';
	if (iconPosition === 'right') return 'pl-[15px] pr-[7px]';
	return 'px-[15px]';
};

export type ButtonProps = {
	theme?: ButtonTheme;
	size?: Size;
	loading?: boolean;
	iconPosition?: IconPosition;
	iconOnly?: boolean;
	noPadding?: boolean;
	rounded?: boolean;
	full?: boolean;
	shadow?: boolean;
};

export const Button = forwardRef<
	HTMLButtonElement,
	ButtonProps & Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'className'>
>(
	(
		{
			children,
			theme = ButtonTheme.Primary,
			size = Size.REGULAR,
			loading = false,
			iconPosition,
			iconOnly = false,
			noPadding = false,
			rounded = false,
			full = false,
			shadow = false,
			disabled = false,
			type = 'button',
			...props
		},
		ref,
	) => (
		<button
			{...props}
			ref={ref}
			type={type}
			disabled={disabled || loading}
			aria-busy={loading || undefined}
			className={[
				'inline-flex cursor-pointer items-center justify-center whitespace-nowrap font-normal transition-colors disabled:cursor-default disabled:opacity-100',
				themeClasses[theme],
				sizeClasses[size],
				rounded ? 'rounded-full' : radiusClasses[size],
				iconOnly
					? iconOnlySizeClasses[size]
					: setPaddingClasses(
							size,
							noPadding,
							iconPosition,
							theme === ButtonTheme.Minimal,
						),
				iconOnly && 'p-0',
				iconPosition && 'gap-1',
				full && 'w-full',
				shadow && 'shadow-sm',
			]
				.filter(Boolean)
				.join(' ')}
		>
			{children}
		</button>
	),
);

Button.displayName = 'Button';
