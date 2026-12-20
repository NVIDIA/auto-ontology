// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Icon, IconName } from '@/common/icons';

/**
 * The design system's dropdown "All …" row ("All Status", "All Data"): a menu
 * item that sits on the selected tint with a check at its far end while no
 * filter is applied, then a hairline divider flush beneath it, before the rows it stands for.
 */
export const MenuAllRow = ({
	label,
	active,
	onClick,
}: {
	label: string;
	/** True while every option is in play, which is when the row is the chosen one. */
	active: boolean;
	onClick: () => void;
}) => (
	<>
		<button
			type="button"
			role="menuitemradio"
			aria-checked={active}
			onClick={onClick}
			className={`flex w-full cursor-pointer items-center justify-between rounded-t-lg border-b border-[var(--color-menu-divider)] py-2.5 pr-2 pl-4 text-left text-sm leading-5 whitespace-nowrap transition-colors ${
				active
					? 'bg-action-selected text-action-text'
					: 'text-body hover:bg-action-light-hover hover:text-action-text'
			}`}
		>
			{label}
			{active && <Icon name={IconName.Checked} className="h-6 w-6 shrink-0" />}
		</button>
		<div className="pt-1.5" aria-hidden />
	</>
);
