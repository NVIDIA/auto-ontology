// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import type { HTMLAttributes, KeyboardEvent, MouseEvent } from 'react';
import { Icon, IconName } from '@/common/icons';

export type ToggleProps = Omit<
	HTMLAttributes<HTMLDivElement>,
	'children' | 'className' | 'onChange' | 'onClick' | 'onKeyDown'
> & {
	checked: boolean;
	disabled?: boolean;
	onChange: (checked: boolean) => void;
};

export const Toggle = ({ checked, disabled = false, onChange, ...props }: ToggleProps) => {
	// The toggle is often rendered inside clickable rows and cards, so its own
	// events must never reach the surrounding element.
	const toggle = (event: MouseEvent<HTMLDivElement> | KeyboardEvent<HTMLDivElement>) => {
		event.stopPropagation();
		onChange(!checked);
	};

	const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
		if (event.key !== ' ' && event.key !== 'Enter') return;
		event.preventDefault();
		toggle(event);
	};

	const [hovered, setHovered] = useState(false);
	const name = checked
		? disabled
			? IconName.ToggleOnDisabled
			: hovered
				? IconName.ToggleOnHover
				: IconName.ToggleOn
		: disabled
			? IconName.ToggleOffDisabled
			: hovered
				? IconName.ToggleOffHover
				: IconName.ToggleOff;

	return (
		<div
			{...props}
			role="switch"
			aria-checked={checked}
			aria-disabled={disabled || undefined}
			tabIndex={disabled ? -1 : 0}
			onClick={disabled ? undefined : toggle}
			onKeyDown={disabled ? undefined : handleKeyDown}
			onMouseEnter={() => setHovered(true)}
			onMouseLeave={() => setHovered(false)}
			className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full focus-visible:ring-2 focus-visible:ring-action/40 focus-visible:outline-none ${
				disabled ? 'pointer-events-none cursor-default' : 'cursor-pointer'
			}`}
		>
			<Icon name={name} className="h-6 w-6" aria-hidden />
		</div>
	);
};
