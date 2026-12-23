// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { SkeletonBlock } from '@/common/Skeleton';
import { TABLE_CARD_CONTAINER_CLASSNAME } from '@/common/Table';
import { SkeletonVariant } from '@/enums/skeleton';

const OPACITIES = ['opacity-100', 'opacity-60', 'opacity-40'] as const;
const TABLE_ROW_COUNT = 6;

/**
 * One analysis card, block for block: the icon and name with the date, creator and menu on the
 * right, the description, then the "SQL Code" card with its header and four rows of code.
 */
const CardSkeleton = ({ className }: { className: string }) => (
	<div
		aria-hidden
		className={`rounded-2xl border border-divider bg-surface-default p-5 ${className}`}
	>
		<div className="flex items-center justify-between gap-3">
			<div className="flex min-w-0 flex-1 items-center gap-2">
				<SkeletonBlock variant={SkeletonVariant.CIRCLE} className="h-6 w-6 shrink-0" />
				<SkeletonBlock className="h-6 w-56 max-w-full" />
			</div>
			<div className="flex shrink-0 items-center gap-3">
				<SkeletonBlock className="h-5 w-24" />
				<div className="flex items-center gap-2">
					<SkeletonBlock className="h-5 w-16" />
					<SkeletonBlock variant={SkeletonVariant.CIRCLE} className="h-6 w-6" />
					<SkeletonBlock className="h-5 w-24" />
				</div>
				<SkeletonBlock className="h-8 w-8" />
			</div>
		</div>
		<div className="mt-2">
			<SkeletonBlock className="h-5 w-3/5" />
		</div>
		<div className="mt-4 overflow-hidden rounded-lg border border-divider">
			<div className="flex h-10 items-center justify-between px-3">
				<div className="flex items-center gap-1">
					<SkeletonBlock className="h-6 w-6" />
					<SkeletonBlock className="h-4 w-20" />
				</div>
				<div className="flex items-center gap-2">
					<SkeletonBlock className="h-6 w-6" />
					<SkeletonBlock className="h-6 w-6" />
				</div>
			</div>
			<div className="px-3 pb-3">
				<SkeletonBlock variant={SkeletonVariant.RECTANGLE} className="h-[88px] w-full" />
			</div>
		</div>
	</div>
);

/** The table, block for block: its header row, then rows of the same columns. */
const TableSkeleton = () => (
	<div aria-hidden className={TABLE_CARD_CONTAINER_CLASSNAME}>
		<div className="flex h-8 items-center gap-5 bg-surface-header px-5 dark:bg-divider">
			<SkeletonBlock className="h-4 w-64 shrink-0" />
			<SkeletonBlock className="h-4 flex-1" />
			<SkeletonBlock className="h-4 flex-1" />
			<SkeletonBlock className="h-4 w-28 shrink-0" />
		</div>
		{Array.from({ length: TABLE_ROW_COUNT }).map((_, index) => (
			<div
				key={index}
				className={`flex h-9 items-center gap-5 border-t border-divider px-5 ${
					OPACITIES[Math.min(Math.floor(index / 2), OPACITIES.length - 1)]
				}`}
			>
				<SkeletonBlock className="h-4 w-64 shrink-0" />
				<SkeletonBlock className="h-4 flex-1" />
				<SkeletonBlock className="h-4 flex-1" />
				<SkeletonBlock className="h-4 w-28 shrink-0" />
			</div>
		))}
	</div>
);

/** The loading state of the Analyses list, shaped like the card or table view that will replace it. */
export const AnalysisLoadingSkeleton = ({
	view,
	label,
}: {
	view: 'card' | 'table';
	label: string;
}) => (
	<div role="status" aria-label={label} className="flex flex-col gap-4">
		{view === 'table' ? (
			<TableSkeleton />
		) : (
			OPACITIES.map((opacity) => <CardSkeleton key={opacity} className={opacity} />)
		)}
	</div>
);

/** The page before its view has loaded: the title and search row over the card list, as `AnalysisView` lays them out. */
export const AnalysisPageSkeleton = () => (
	<div
		role="status"
		aria-label="Loading analyses"
		className="flex h-full w-full flex-col bg-surface-system px-10 pt-10 pb-6"
	>
		<div aria-hidden className="mb-5 flex h-9 items-center gap-3">
			<SkeletonBlock onPage variant={SkeletonVariant.CIRCLE} className="h-6 w-6 shrink-0" />
			<SkeletonBlock onPage className="h-6 w-32" />
		</div>
		<div aria-hidden className="mb-5 flex items-center gap-2">
			<SkeletonBlock
				onPage
				variant={SkeletonVariant.RECTANGLE}
				className="h-9 min-w-0 flex-1"
			/>
			<SkeletonBlock
				onPage
				variant={SkeletonVariant.RECTANGLE}
				className="h-9 w-9 shrink-0"
			/>
			<SkeletonBlock
				onPage
				variant={SkeletonVariant.RECTANGLE}
				className="h-9 w-[104px] shrink-0"
			/>
		</div>
		<AnalysisLoadingSkeleton view="card" label="Loading analyses" />
	</div>
);
