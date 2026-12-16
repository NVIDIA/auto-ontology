// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Icon, IconName } from '@/common/icons';
import {
	SEARCH_TYPE_ICON,
	SEARCH_TYPE_TAB_LABEL,
	SEARCH_TYPE_TAB_ORDER,
} from '@/common/globalSearchMeta';
import { SkeletonBlock } from '@/common/Skeleton';
import { GLOBAL_SEARCH_ALL_TAB } from '@/constants/search';
import { SearchObjectType } from '@/enums/search';
import { SkeletonVariant } from '@/enums/skeleton';

type GlobalSearchTabsProps = {
	counts: Record<string, number>;
	selected: string;
	onSelect: (tabId: string) => void;
	/** The row's padding; the default is the Discovery page's. */
	className?: string;
};

// AO-IL Tabs Items / V2: a 32px pill with 4px / 8px padding, an icon, a semibold
// label and a regular count. Normal is the surface with the primary text; hover
// takes the light action fill and turns the icon and text the action green;
// selected is the button green with on-action text.
const tabClass = (selected: boolean) =>
	selected
		? 'inline-flex shrink-0 cursor-pointer items-center gap-1 rounded-lg bg-action-button px-2 py-1 text-on-button shadow-sm'
		: 'inline-flex shrink-0 cursor-pointer items-center gap-1 rounded-lg bg-surface-default px-2 py-1 text-heading shadow-sm transition-colors hover:bg-action-light-hover hover:text-action-text';

export const totalGlobalSearchCount = (counts: Record<string, number>): number =>
	Object.values(counts).reduce((sum, value) => sum + value, 0);

const TAB_SKELETON_WIDTHS = ['w-16', 'w-20', 'w-28', 'w-24', 'w-16', 'w-20'] as const;

const TABS_PADDING = 'px-2';

export const GlobalSearchTabsSkeleton = ({ className = TABS_PADDING }: { className?: string }) => (
	<div className={`flex flex-wrap gap-2 ${className}`} aria-hidden>
		{TAB_SKELETON_WIDTHS.map((width, index) => (
			<SkeletonBlock
				key={`${width}-${index}`}
				variant={SkeletonVariant.RECTANGLE}
				className={`h-8 ${width}`}
			/>
		))}
	</div>
);

export const GlobalSearchTabs = ({
	counts,
	selected,
	onSelect,
	className = TABS_PADDING,
}: GlobalSearchTabsProps) => {
	const allCount = totalGlobalSearchCount(counts);
	const typeTabs = SEARCH_TYPE_TAB_ORDER.filter((type) => (counts[type] ?? 0) > 0);

	if (allCount === 0) return null;

	return (
		<div
			role="tablist"
			aria-label="Search result types"
			className={`flex flex-wrap gap-2 ${className}`}
		>
			<button
				type="button"
				role="tab"
				aria-selected={selected === GLOBAL_SEARCH_ALL_TAB}
				onClick={() => onSelect(GLOBAL_SEARCH_ALL_TAB)}
				className={tabClass(selected === GLOBAL_SEARCH_ALL_TAB)}
			>
				<Icon name={IconName.Exploration} className="h-6 w-6 shrink-0" />
				<span className="text-sm font-semibold">All</span>
				<span className="text-sm font-normal">{allCount.toLocaleString()}</span>
			</button>
			{typeTabs.map((type) => {
				const isSelected = selected === type;
				return (
					<button
						key={type}
						type="button"
						role="tab"
						aria-selected={isSelected}
						onClick={() => onSelect(type)}
						className={tabClass(isSelected)}
					>
						<Icon name={SEARCH_TYPE_ICON[type]} className="h-6 w-6 shrink-0" />
						<span className="text-sm font-semibold">{SEARCH_TYPE_TAB_LABEL[type]}</span>
						<span className="text-sm font-normal">
							{(counts[type] ?? 0).toLocaleString()}
						</span>
					</button>
				);
			})}
		</div>
	);
};

export const isSearchObjectType = (value: string): value is SearchObjectType =>
	(Object.values(SearchObjectType) as string[]).includes(value);
