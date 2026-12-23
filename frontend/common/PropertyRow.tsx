// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { CopyButton } from '@/common/Button';

export type PropertyRowProps = {
	label: string;
	value: string;
	/** Kept for callers that mark identifiers; the row's type is the same either way. */
	monospace?: boolean;
	className?: string;
};

export const PropertyRow = ({ label, value, className }: PropertyRowProps) => (
	<div className={`group relative overflow-hidden rounded-lg bg-surface-code ${className ?? ''}`}>
		<div className="flex items-center justify-between border-b border-divider px-3 py-1.5">
			{/* Dark in both themes, so the light-theme text tokens do not apply here. */}
			<span className="text-sm font-semibold text-disabled">{label}</span>
			{value !== '' && <CopyButton text={value} />}
		</div>
		<p className="p-3 text-sm wrap-anywhere text-light">{value || '—'}</p>
	</div>
);
