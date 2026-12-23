// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { KeyboardEvent } from 'react';
import { Icon, IconName } from '@/common/icons';

export type InputsSearchProps = {
	value: string;
	onChange: (value: string) => void;
	placeholder?: string;
	disabled?: boolean;
	autoFocus?: boolean;
	/** Key presses in the field, for a caller that acts on Enter. */
	onKeyDown?: (event: KeyboardEvent<HTMLInputElement>) => void;
	className?: string;
	/**
	 * The search row of a dropdown menu: no border, rounding or focus ring, just the
	 * placeholder and the icon at the far end over a hairline, like any other menu item.
	 */
	borderless?: boolean;
	'aria-label'?: string;
};

/**
 * "AO-IL Inputs Search" from the design system (Filter=No): a 36px bordered
 * field with a search icon, the text in Text/Secondary at rest and Text/Primary
 * on hover or while typing, and a Close X (light-green tile with a green X on
 * hover) once there is something to clear.
 * Colours are the AO-IL Theme Light / Dark values. The design has no focus
 * state, so keyboard focus is shown with the Grey 300 - Strong token as a 1px border.
 */
export const InputsSearch = ({
	value,
	onChange,
	placeholder = 'Search',
	disabled = false,
	autoFocus = false,
	onKeyDown,
	className = '',
	borderless = false,
	'aria-label': ariaLabel,
}: InputsSearchProps) => (
	<div
		className={`group flex h-9 items-center justify-between bg-surface-default transition-colors ${
			borderless
				? 'border-b border-[var(--color-menu-divider)] pr-2 pl-4 focus-within:border-divider-strong'
				: 'rounded-lg px-1.5 border border-divider focus-within:border-divider-strong'
		} ${className}`}
	>
		<div
			className={`flex min-w-0 flex-1 items-center gap-1 ${borderless ? 'flex-row-reverse' : ''}`}
		>
			{/* A dropdown's search row shows the clear button instead once there is text. */}
			{!(borderless && value !== '') && (
				<Icon name={IconName.Search} className="h-6 w-6 shrink-0 text-body" aria-hidden />
			)}
			<input
				type="text"
				value={value}
				disabled={disabled}
				autoFocus={autoFocus}
				onChange={(event) => onChange(event.target.value)}
				onKeyDown={onKeyDown}
				placeholder={placeholder}
				aria-label={ariaLabel ?? placeholder}
				className={`min-w-0 flex-1 bg-transparent text-sm text-body outline-none placeholder:text-secondary disabled:text-disabled disabled:placeholder:text-disabled ${
					disabled ? '' : 'group-hover:placeholder:text-body'
				}`}
			/>
		</div>
		{value !== '' && !disabled && (
			<button
				type="button"
				onClick={() => onChange('')}
				aria-label="Clear search"
				className="h-6 w-6 shrink-0 rounded text-body transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-none"
			>
				<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
			</button>
		)}
	</div>
);
