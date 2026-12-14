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
	'aria-label'?: string;
};

/**
 * "AO-IL Inputs Search" from the design system (Filter=No): a 36px bordered
 * field with a search icon, the text in Text/Secondary at rest and Text/Primary
 * on hover or while typing, and a Close X (light-green tile with a green X on
 * hover) once there is something to clear.
 * Colours are the AO-IL Theme Light / Dark values. The design has no focus
 * state, so keyboard focus is shown with the Grey 300 - Strong token as a border plus a 1px ring.
 */
export const InputsSearch = ({
	value,
	onChange,
	placeholder = 'Search',
	disabled = false,
	autoFocus = false,
	onKeyDown,
	className = '',
	'aria-label': ariaLabel,
}: InputsSearchProps) => (
	<div
		className={`group flex h-9 items-center justify-between rounded-lg border border-divider bg-surface-default px-1.5 transition-colors focus-within:border-divider-strong focus-within:ring-1 focus-within:ring-divider-strong ${className}`}
	>
		<div className="flex min-w-0 flex-1 items-center gap-1">
			<Icon name={IconName.Search} className="h-6 w-6 shrink-0 text-body" aria-hidden />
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
