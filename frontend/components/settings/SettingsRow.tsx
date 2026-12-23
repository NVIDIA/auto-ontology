// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from 'react';
import { Icon, type IconName } from '@/common/icons';

const ROW_CLASS =
	'rounded-lg border border-[#e9eaea] bg-white px-4 py-3 dark:border-[#2e2e33] dark:bg-[#18181b]';

/** A row that can be edited while the page is in edit mode: the text-edit ground and a dotted line. */
const EDIT_FIELD_CLASS = 'settings-edit-field';

/**
 * A row of a settings box: a title with an optional icon, and the answer under
 * it, or the control that sets it. An `editable` row is the one being edited:
 * the text-edit ground and a dotted line.
 */
export const SettingsRow = ({
	title,
	description,
	htmlFor,
	leading,
	icon,
	editable = false,
	children,
}: {
	title: string;
	description?: string;
	htmlFor?: string;
	leading?: ReactNode;
	/** Drawn at the left of the title. */
	icon?: IconName;
	editable?: boolean;
	children?: ReactNode;
}) => {
	// A row that only shows an answer centers its icon beside the title and the
	// answer together; a row with a control keeps the icon on the title line.
	const answerOnly = description !== undefined && !children;
	const iconBeside = icon != null && answerOnly;
	const iconEl = icon ? (
		<Icon name={icon} className="h-6 w-6 shrink-0 text-body" aria-hidden />
	) : null;
	return (
		<div className={`flex gap-3 ${answerOnly ? 'items-center' : 'items-start'} ${ROW_CLASS}`}>
			{leading}
			{iconBeside ? iconEl : null}
			<div className="min-w-0 flex-1">
				<div className="flex items-center gap-1">
					{!iconBeside && icon ? (
						<Icon name={icon} className="h-6 w-6 shrink-0 text-body" aria-hidden />
					) : null}
					{htmlFor ? (
						<label
							htmlFor={htmlFor}
							className="block text-sm font-semibold text-heading"
						>
							{title}
						</label>
					) : (
						<span className="block text-sm font-semibold text-heading">{title}</span>
					)}
				</div>
				{description !== undefined ? (
					<span
						className={`block text-xs text-secondary${!iconBeside && icon ? ' pl-7' : ''}`}
					>
						{description || '—'}
					</span>
				) : null}
				{children ? (
					<div className={`mt-2 ${editable ? EDIT_FIELD_CLASS : ''}`}>{children}</div>
				) : null}
			</div>
		</div>
	);
};
