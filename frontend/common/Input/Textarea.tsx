// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import {
	forwardRef,
	useCallback,
	useLayoutEffect,
	useRef,
	type ReactNode,
	type TextareaHTMLAttributes,
} from 'react';
import { FIELD_BASE, FIELD_LABEL, FIELD_SIZE, fieldBorder, type FieldSize } from './fieldStyles';

export type TextareaProps = Omit<TextareaHTMLAttributes<HTMLTextAreaElement>, 'className'> & {
	label?: ReactNode;
	error?: boolean;
	size?: FieldSize;
	/** Grows with its text, a row at a time as the text wraps or breaks, instead of scrolling. */
	autoGrow?: boolean;
	/** Extra classes for the field itself, such as `` or `resize-none`. */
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
			autoGrow = false,
			fieldClassName = 'resize-none',
			className = '',
			...props
		},
		ref,
	) => {
		const innerRef = useRef<HTMLTextAreaElement | null>(null);
		const setRef = useCallback(
			(node: HTMLTextAreaElement | null) => {
				innerRef.current = node;
				if (typeof ref === 'function') ref(node);
				else if (ref) ref.current = node;
			},
			[ref],
		);
		// Fit the height to the text after every change of value.
		useLayoutEffect(() => {
			const node = innerRef.current;
			if (!autoGrow || node == null) return;
			node.style.height = 'auto';
			node.style.height = `${node.scrollHeight}px`;
		}, [autoGrow, props.value]);
		const field = (
			<textarea
				{...props}
				ref={setRef}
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
