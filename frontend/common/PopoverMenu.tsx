// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { type ReactNode } from 'react';
import { Popover } from '@/common/Popover';

// AO "Dropdown Menus": default background, 8px radius, the menu shadow, no border.
const MENU_SURFACE = 'rounded-lg bg-[var(--color-menu-surface)] shadow-menu';

// AO "Menu Items" (Icon): 14px text, 12px side and 4px vertical padding, 4px gap.
// Hover is the light action fill with the action colour; disabled is the disabled text.
const itemClassName = (danger: boolean, disabled: boolean): string => {
	const base = 'flex w-full cursor-pointer items-center gap-1 px-3 py-1 text-left text-sm';
	if (disabled) return `${base} cursor-not-allowed text-disabled`;
	if (danger) return `${base} text-error-text hover:bg-error-bg`;
	return `${base} text-body hover:bg-action-light-hover hover:text-action-text`;
};

export type PopoverMenuItem = {
	label: string;
	icon?: ReactNode;
	onClick: () => void;
	danger?: boolean;
	disabled?: boolean;
	/** Why a disabled item is disabled, shown as its tooltip. */
	disabledReason?: string;
};

type PopoverMenuProps = {
	items: PopoverMenuItem[];
	trigger: (props: { open: boolean; toggle: (e: React.MouseEvent) => void }) => ReactNode;
	/**
	 * Non-interactive block above the items, for a menu that has to name what
	 * its actions apply to. Its own width sets the menu's, since the panel
	 * otherwise shrinks to the widest item.
	 */
	header?: ReactNode;
	className?: string;
};

/**
 * List of actions anchored under the right edge of its trigger. See `Popover`
 * for the positioning and dismissal it is built on.
 */
export const PopoverMenu = ({ items, trigger, header, className = '' }: PopoverMenuProps) => (
	<Popover
		trigger={trigger}
		className={className}
		surfaceClassName={MENU_SURFACE}
		panelClassName="w-max min-w-32 whitespace-nowrap py-1.5"
	>
		{({ close }) => (
			<>
				{header != null && (
					<div className="mb-1 border-b border-divider pb-1">{header}</div>
				)}
				{items.map((item) => (
					<button
						type="button"
						className={itemClassName(item.danger === true, item.disabled === true)}
						disabled={item.disabled}
						title={item.disabled ? item.disabledReason : undefined}
						key={item.label}
						onClick={() => {
							close();
							item.onClick();
						}}
					>
						{item.icon}
						{item.label}
					</button>
				))}
			</>
		)}
	</Popover>
);
