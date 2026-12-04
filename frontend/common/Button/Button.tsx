// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { forwardRef, type ButtonHTMLAttributes } from 'react';

import { ButtonTheme, Size } from '@/enums/button';

const themeClasses: Record<ButtonTheme, string> = {
	[ButtonTheme.Primary]:
		'border border-transparent bg-action text-brand-foreground hover:bg-action-dark-hover branded-primary:enabled:hover:ring-2 branded-primary:enabled:hover:ring-action/40 disabled:bg-zinc-100 disabled:text-disabled dark:disabled:bg-zinc-800',
	[ButtonTheme.Secondary]:
		'brand-secondary-button border border-zinc-200 bg-surface-default text-body hover:border-action hover:bg-action-light-hover hover:text-action-fill dark:border-zinc-700 dark:bg-zinc-900 dark:hover:bg-action-selected dark:hover:text-action-fill-hover branded-secondary:enabled:hover:ring-2 branded-secondary:enabled:hover:ring-brand-secondary/40 disabled:border-transparent disabled:bg-zinc-100 disabled:text-disabled dark:disabled:bg-zinc-800',
	[ButtonTheme.Outline]:
		'border border-action bg-surface-default text-action-fill hover:bg-action-dark-hover hover:text-brand-foreground dark:bg-zinc-900 disabled:border-zinc-200 disabled:bg-transparent disabled:text-disabled dark:disabled:border-zinc-700',
	[ButtonTheme.Danger]:
		'border border-transparent bg-error text-light hover:bg-error disabled:bg-zinc-100 disabled:text-disabled dark:disabled:bg-zinc-800',
	[ButtonTheme.DangerOutline]:
		'border border-error bg-surface-default text-error-text hover:bg-error hover:text-light dark:border-error dark:bg-zinc-900 dark:hover:bg-error disabled:border-zinc-200 disabled:bg-surface-default disabled:text-disabled dark:disabled:border-zinc-700 dark:disabled:bg-zinc-900',
	[ButtonTheme.DangerSubtle]:
		'border border-error bg-surface-default text-error-text hover:bg-error-bg dark:border-error-bg dark:bg-zinc-900 dark:hover:bg-error-bg disabled:border-zinc-200 disabled:bg-surface-default disabled:text-disabled dark:disabled:border-zinc-700 dark:disabled:bg-zinc-900',
	[ButtonTheme.Minimal]:
		'border border-transparent bg-transparent text-body hover:bg-action-light-hover hover:text-action-fill dark:hover:bg-action-selected dark:hover:text-action-fill-hover disabled:text-disabled disabled:hover:bg-transparent',
	[ButtonTheme.Icon]:
		'border border-transparent bg-transparent text-secondary hover:bg-action-light-hover hover:text-action-fill dark:hover:bg-action-selected dark:hover:text-action-fill-hover disabled:text-disabled disabled:hover:bg-transparent',
	[ButtonTheme.IconNeutral]:
		'border border-transparent bg-transparent text-secondary hover:bg-zinc-100 hover:text-body dark:hover:bg-zinc-700 disabled:text-disabled disabled:hover:bg-transparent',
	[ButtonTheme.IconDanger]:
		'border border-transparent bg-transparent text-secondary hover:text-error disabled:text-disabled disabled:hover:bg-transparent',
	[ButtonTheme.Soft]:
		'border border-action/40 bg-surface-default text-action-fill hover:bg-action-light-hover dark:bg-zinc-900 dark:text-action dark:hover:bg-action-light-hover disabled:border-zinc-200 disabled:bg-surface-default disabled:text-disabled dark:disabled:border-zinc-700 dark:disabled:bg-zinc-900',
};

const sizeClasses: Record<Size, string> = {
	[Size.SMALL]: 'h-[26px] text-xs',
	[Size.REGULAR]: 'h-9 text-sm',
	[Size.LARGE]: 'h-10 text-sm',
};

const radiusClasses: Record<Size, string> = {
	[Size.SMALL]: 'rounded-md',
	[Size.REGULAR]: 'rounded-lg',
	[Size.LARGE]: 'rounded-xl',
};

const iconOnlySizeClasses: Record<Size, string> = {
	[Size.SMALL]: 'w-[26px]',
	[Size.REGULAR]: 'w-9',
	[Size.LARGE]: 'w-10',
};

export type IconPosition = 'left' | 'right';

const setPaddingClasses = (size: Size, noPadding: boolean): string => {
	if (noPadding) return 'p-0';
	return size === Size.SMALL ? 'px-2' : 'px-4';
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
				'inline-flex cursor-pointer items-center justify-center whitespace-nowrap font-semibold transition-colors disabled:cursor-default disabled:opacity-100',
				themeClasses[theme],
				sizeClasses[size],
				rounded ? 'rounded-full' : radiusClasses[size],
				iconOnly ? iconOnlySizeClasses[size] : setPaddingClasses(size, noPadding),
				iconOnly && 'p-0',
				iconPosition && 'gap-1.5',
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
