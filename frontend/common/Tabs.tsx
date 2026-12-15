// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';

export type TabItem<T extends string> = {
	id: T;
	label: string;
	icon: ReactNode;
};

type TabsProps<T extends string> = {
	tabs: TabItem<T>[];
	selected: T;
	onSelect: (id: T) => void;
	'aria-label': string;
	className?: string;
};

// AO-IL Tabs / V1: icon + 14px label, with a 4px underline under each tab
// (action green when selected, divider grey otherwise).
const itemClass = (selected: boolean) =>
	`inline-flex shrink-0 cursor-pointer items-start gap-1 border-b-4 py-1 pl-2 pr-3 text-sm ${
		selected
			? 'border-action text-action'
			: 'border-divider text-heading hover:border-action-selected hover:text-action-fill'
	}`;

export const Tabs = <T extends string>({
	tabs,
	selected,
	onSelect,
	className = '',
	'aria-label': ariaLabel,
}: TabsProps<T>) => (
	<div role="tablist" aria-label={ariaLabel} className={`flex items-center ${className}`}>
		{tabs.map((tab) => {
			const isSelected = tab.id === selected;
			return (
				<button
					key={tab.id}
					type="button"
					role="tab"
					aria-selected={isSelected}
					onClick={() => onSelect(tab.id)}
					className={itemClass(isSelected)}
				>
					<span className="shrink-0">{tab.icon}</span>
					<span className="py-0.5 leading-5">{tab.label}</span>
				</button>
			);
		})}
	</div>
);
