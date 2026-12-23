// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { forwardRef, type InputHTMLAttributes, type ReactNode } from 'react';
import { FIELD_BASE, FIELD_LABEL, FIELD_SIZE, fieldBorder, type FieldSize } from './fieldStyles';

export type TextInputProps = Omit<InputHTMLAttributes<HTMLInputElement>, 'className' | 'size'> & {
	/** Title above the field ("Title = Top"). */
	label?: ReactNode;
	/** Draws the field in the design's Error state. */
	error?: boolean;
	size?: FieldSize;
	/** Extra classes for the field itself, such as a larger font for a title. */
	fieldClassName?: string;
	/** Extra layout classes for the wrapper, such as `flex-1`. */
	className?: string;
};

/** The design system's "AO-IL Inputs and Dropdowns" single-line text field. */
export const TextInput = forwardRef<HTMLInputElement, TextInputProps>(
	(
		{ label, error = false, size = 'regular', fieldClassName = '', className = '', ...props },
		ref,
	) => {
		const field = (
			<input
				{...props}
				ref={ref}
				aria-invalid={error || undefined}
				className={`${FIELD_BASE} ${FIELD_SIZE[size]} ${fieldBorder(error)} ${fieldClassName}`}
			/>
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
TextInput.displayName = 'TextInput';
