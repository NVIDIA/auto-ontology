// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { forwardRef, type ReactNode, type TextareaHTMLAttributes } from 'react';
import { FIELD_BASE, FIELD_LABEL, FIELD_SIZE, fieldBorder, type FieldSize } from './fieldStyles';

export type TextareaProps = Omit<TextareaHTMLAttributes<HTMLTextAreaElement>, 'className'> & {
	label?: ReactNode;
	error?: boolean;
	size?: FieldSize;
	/** Extra classes for the field itself, such as `font-mono` or `resize-none`. */
	fieldClassName?: string;
	/** Extra layout classes for the wrapper. */
	className?: string;
};

/** The design system's text field, as a multi-line box. */
export const Textarea = forwardRef<HTMLTextAreaElement, TextareaProps>(
	(
		{
			label,
			error = false,
			size = 'regular',
			fieldClassName = 'resize-y',
			className = '',
			...props
		},
		ref,
	) => {
		const field = (
			<textarea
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
Textarea.displayName = 'Textarea';
