// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Icon, IconName } from '@/common/icons';

/**
 * The design system's dropdown "All …" row ("All Status", "All Data"): a menu
 * item that sits on the selected tint with a check at its far end while no
 * filter is applied, then a hairline divider before the rows it stands for.
 */
export const MenuAllRow = ({
	label,
	active,
	onClick,
	clearLabel,
	onClear,
}: {
	label: string;
	/** True while every option is in play, which is when the row is the chosen one. */
	active: boolean;
	onClick: () => void;
	/**
	 * With these, the row is a bulk link instead of a chosen option: `label`
	 * ("Select All") while something is unticked, `clearLabel` ("Deselect All")
	 * while everything is ticked. Either way the ticks beneath already say what
	 * is selected, so the row carries no tint or check of its own.
	 */
	clearLabel?: string;
	onClear?: () => void;
}) => {
	const clearing = active && clearLabel !== undefined && onClear !== undefined;
	return (
		<>
			<button
				type="button"
				role={clearing ? 'menuitem' : 'menuitemradio'}
				aria-checked={clearing ? undefined : active}
				onClick={clearing ? onClear : onClick}
				className={`flex w-full cursor-pointer items-center justify-between py-1 pr-2 pl-4 text-left text-sm leading-5 whitespace-nowrap transition-colors ${
					clearLabel !== undefined
						? 'text-link hover:bg-action-light-hover hover:text-link-hover'
						: active
							? 'bg-action-selected text-action-text'
							: 'text-body hover:bg-action-light-hover hover:text-action-text'
				}`}
			>
				{clearing ? clearLabel : label}
				{active && clearLabel === undefined && (
					<Icon name={IconName.Checked} className="h-6 w-6 shrink-0" />
				)}
			</button>
			<div className="py-1.5" aria-hidden>
				<div className="h-px bg-[var(--color-menu-divider)]" />
			</div>
		</>
	);
};
