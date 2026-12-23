// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { HighlightedSql } from '@/common/HighlightedSql';
import { CopyButton } from '@/common/Button';

export type SqlBlockProps = {
	sql: string;
	label?: string;
	className?: string;
};

// No header bar: the code speaks for itself, so the label is only its accessible name and
// the copy button floats at the corner.
export const SqlBlock = ({ sql, label = 'SQL', className }: SqlBlockProps) => (
	<div
		role="group"
		aria-label={label}
		className={`group relative overflow-hidden rounded-lg bg-surface-code ${className ?? ''}`}
	>
		<CopyButton className="absolute top-1.5 right-2 text-disabled!" text={sql} />
		<pre className="p-3 pr-10 text-sm whitespace-pre-wrap wrap-anywhere text-action-text">
			<code>
				<HighlightedSql code={sql} />
			</code>
		</pre>
	</div>
);

export type SqlEditorProps = {
	value: string;
	onChange: (value: string) => void;
	label?: string;
	placeholder?: string;
	rows?: number;
	className?: string;
};

export const SqlEditor = ({
	value,
	onChange,
	label = 'SQL',
	placeholder = 'SELECT ...',
	rows = 8,
	className,
}: SqlEditorProps) => (
	<div
		className={`overflow-hidden rounded-lg bg-surface-code transition-colors focus-within:ring-2 focus-within:ring-action/30 ${className ?? ''}`}
	>
		<textarea
			value={value}
			onChange={(e) => onChange(e.target.value)}
			placeholder={placeholder}
			rows={rows}
			spellCheck={false}
			aria-label={label}
			className="block w-full resize-none bg-transparent p-3 text-sm text-action-text outline-none placeholder:text-disabled"
		/>
	</div>
);
