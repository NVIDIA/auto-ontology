// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { InputHTMLAttributes } from 'react';
import { Icon, IconName } from '@/common/icons';

export type RadioProps = Omit<InputHTMLAttributes<HTMLInputElement>, 'type' | 'className'> & {
	checked: boolean;
};

/**
 * The design system's "AO-IL Radio Button": a 24px target holding a 12px ring.
 *
 * A real `<input type="radio">` sits invisibly over the drawn mark, so
 * grouping by `name`, arrow-key movement and screen-reader behaviour stay
 * native while the look is the design system's rather than the browser's.
 */
export const Radio = ({ checked, disabled = false, ...props }: RadioProps) => {
	const name = disabled
		? checked
			? IconName.RadioCheckedDisabled
			: IconName.RadioUncheckedDisabled
		: checked
			? IconName.RadioChecked
			: IconName.RadioUnchecked;

	return (
		<span className="relative inline-flex h-6 w-6 shrink-0 items-center justify-center text-body">
			<input
				{...props}
				type="radio"
				checked={checked}
				disabled={disabled}
				className={`peer absolute inset-0 m-0 h-full w-full appearance-none rounded-full opacity-0 ${
					disabled ? 'cursor-default' : 'cursor-pointer'
				}`}
			/>
			<Icon
				name={name}
				className="pointer-events-none h-6 w-6 rounded-full peer-focus-visible:ring-2 peer-focus-visible:ring-action/40"
				aria-hidden
			/>
		</span>
	);
};
