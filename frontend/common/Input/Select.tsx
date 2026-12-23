// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { forwardRef, type ReactNode, type SelectHTMLAttributes } from 'react';
import { Icon, IconName } from '@/common/icons';
import { FIELD_LABEL, fieldBorder } from './fieldStyles';

export type SelectProps = Omit<SelectHTMLAttributes<HTMLSelectElement>, 'className'> & {
	label?: ReactNode;
	error?: boolean;
	className?: string;
};

/**
 * The design system's dropdown field ("Dropdown = Yes"): a 36px field with a
 * 12px left and 4px right padding holding the value and a 24px down arrow.
 */
export const Select = forwardRef<HTMLSelectElement, SelectProps>(
	({ label, error = false, className = '', children, ...props }, ref) => {
		const field = (
			<span className="relative block">
				<select
					{...props}
					ref={ref}
					aria-invalid={error || undefined}
					className={`h-9 w-full appearance-none rounded-lg border bg-surface-default py-1.5 pr-8 pl-3 text-sm text-body outline-none hover:text-secondary focus:ring-1 focus:text-body disabled:text-disabled ${fieldBorder(error)}`}
				>
					{children}
				</select>
				<Icon
					name={IconName.ChevronDown}
					className={`pointer-events-none absolute top-1/2 right-1 h-6 w-6 -translate-y-1/2 ${props.disabled ? 'text-disabled' : 'text-body'}`}
					aria-hidden
				/>
			</span>
		);
		if (label == null) return className ? <div className={className}>{field}</div> : field;
		return (
			<label className={`block space-y-1 ${className}`}>
				<span className={FIELD_LABEL}>{label}</span>
				{field}
			</label>
		);
	},
);
Select.displayName = 'Select';
