// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef } from 'react';
import type { InputHTMLAttributes } from 'react';
import { Icon, IconName } from '@/common/icons';

export type CheckboxProps = Omit<
	InputHTMLAttributes<HTMLInputElement>,
	'type' | 'className' | 'onChange' | 'checked'
> & {
	checked: boolean;
	/** The "Parcial Selected" state: some, not all, of a group is chosen. Shown instead of the unchecked/checked mark. */
	indeterminate?: boolean;
	onChange: (checked: boolean) => void;
};

/**
 * The design system's "AO-IL Checkbox": a 24px target holding a 12px box.
 *
 * A real `<input type="checkbox">` sits invisibly over the drawn mark, so
 * keyboard, form and screen-reader behaviour stay native while the look is the
 * design system's rather than the browser's.
 */
export const Checkbox = ({
	checked,
	indeterminate = false,
	disabled = false,
	onChange,
	...props
}: CheckboxProps) => {
	const inputRef = useRef<HTMLInputElement>(null);

	useEffect(() => {
		if (inputRef.current) inputRef.current.indeterminate = indeterminate;
	}, [indeterminate]);

	const name = disabled
		? checked || indeterminate
			? IconName.CheckboxCheckedDisabled
			: IconName.CheckboxUncheckedDisabled
		: indeterminate
			? IconName.CheckboxIndeterminate
			: checked
				? IconName.CheckboxChecked
				: IconName.CheckboxUnchecked;

	return (
		<span className="relative inline-flex h-6 w-6 shrink-0 items-center justify-center text-body">
			<input
				{...props}
				ref={inputRef}
				type="checkbox"
				checked={checked}
				disabled={disabled}
				onChange={(event) => onChange(event.target.checked)}
				className={`peer absolute inset-0 m-0 h-full w-full appearance-none rounded opacity-0 ${
					disabled ? 'cursor-default' : 'cursor-pointer'
				}`}
			/>
			<Icon
				name={name}
				className="pointer-events-none h-6 w-6 rounded peer-focus-visible:ring-2 peer-focus-visible:ring-action/40"
				aria-hidden
			/>
		</span>
	);
};
