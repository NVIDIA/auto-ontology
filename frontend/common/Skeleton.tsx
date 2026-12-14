// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { SkeletonVariant } from '@/enums/skeleton';

/**
 * Skeleton blocks follow the design system's "Skeleton" loaders: pill-shaped bars (20px radius)
 * filled with the system surface (`--color-surface-system`, #f5f7f9 light / #121214 dark), set on
 * cards that use the default surface and the backdrop shadow.
 */
type SkeletonBlockProps = {
	className?: string;
	variant?: SkeletonVariant;
	/** The bar sits straight on the page, not on a card: it takes the card fill, or it would match the page and vanish. */
	onPage?: boolean;
};

export const SkeletonBlock = ({
	className = '',
	variant = SkeletonVariant.TEXT,
	onPage = false,
}: SkeletonBlockProps) => (
	<div
		aria-hidden
		className={`animate-pulse ${onPage ? 'bg-surface-default' : 'bg-surface-system'} ${
			variant === SkeletonVariant.CIRCLE
				? 'rounded-full'
				: variant === SkeletonVariant.RECTANGLE
					? 'rounded-lg'
					: 'rounded-[20px]'
		} ${className}`}
	/>
);

type SkeletonCardProps = {
	className?: string;
	rows?: number;
};

export const SkeletonCard = ({ className = '', rows = 3 }: SkeletonCardProps) => (
	<div
		aria-hidden
		className={`rounded-lg bg-surface-default p-5 shadow-[0_0_6px_0_var(--color-shadow-backdrop)] ${className}`}
	>
		<div className="flex items-center gap-3">
			<SkeletonBlock variant={SkeletonVariant.CIRCLE} className="h-10 w-10 shrink-0" />
			<div className="flex-1 space-y-2">
				<SkeletonBlock className="h-4 w-2/5" />
				<SkeletonBlock className="h-3 w-3/5" />
			</div>
		</div>
		<div className="mt-5 space-y-3">
			{Array.from({ length: rows }).map((_, index) => (
				<SkeletonBlock
					key={index}
					className={`h-3 ${index === rows - 1 ? 'w-2/3' : 'w-full'}`}
				/>
			))}
		</div>
	</div>
);

type SkeletonRowsProps = {
	rows: number;
};

export const SkeletonRows = ({ rows }: SkeletonRowsProps) => (
	<div className="space-y-3" aria-hidden>
		{Array.from({ length: rows }).map((_, index) => (
			<div key={index} className="space-y-2 px-3 py-2">
				<SkeletonBlock className="h-3 w-3/4" />
				<SkeletonBlock className="h-2.5 w-1/3" />
			</div>
		))}
	</div>
);

type SkeletonTableProps = {
	columns?: number;
	rows?: number;
};

export const SkeletonTable = ({ columns = 4, rows = 8 }: SkeletonTableProps) => (
	<div
		aria-hidden
		className="overflow-hidden rounded-lg border border-divider bg-surface-default  "
	>
		<div className="grid grid-flow-col auto-cols-fr gap-4 bg-surface-header px-4 py-3">
			{Array.from({ length: columns }).map((_, index) => (
				<SkeletonBlock key={index} className="h-3" />
			))}
		</div>
		{Array.from({ length: rows }).map((_, rowIndex) => (
			<div
				key={rowIndex}
				className="grid grid-flow-col auto-cols-fr gap-4 border-t border-divider px-4 py-3"
			>
				{Array.from({ length: columns }).map((_, columnIndex) => (
					<SkeletonBlock key={columnIndex} className="h-3" />
				))}
			</div>
		))}
	</div>
);

type SkeletonSqlBlocksProps = {
	items?: number;
	/** Adds a name and description line above each block, as `SqlAttributesModal` shows. */
	withHeading?: boolean;
};

/** Placeholder for a list of `SqlBlock`s: a label bar over a few lines of code. */
export const SkeletonSqlBlocks = ({ items = 3, withHeading = false }: SkeletonSqlBlocksProps) => (
	<div className="space-y-4" aria-hidden>
		{Array.from({ length: items }).map((_, index) => (
			<div
				key={index}
				className={withHeading ? 'rounded-lg border border-divider p-3' : undefined}
			>
				{withHeading ? (
					<div className="mb-2 space-y-2">
						<SkeletonBlock className="h-4 w-40" />
						<SkeletonBlock className="h-3 w-64" />
					</div>
				) : null}
				<div className="overflow-hidden rounded-lg border border-divider">
					<div className="flex items-center justify-between border-b border-divider px-3 py-2">
						<SkeletonBlock className="h-3 w-16" />
						<SkeletonBlock className="h-3 w-3" />
					</div>
					<div className="space-y-2 p-3">
						<SkeletonBlock className="h-3 w-full" />
						<SkeletonBlock className="h-3 w-5/6" />
						<SkeletonBlock className="h-3 w-2/3" />
					</div>
				</div>
			</div>
		))}
	</div>
);

const DetailCard = ({ children }: { children: React.ReactNode }) => (
	<div className="rounded-lg border border-divider bg-surface-default">
		<div className="flex h-8 items-center gap-1 border-b border-divider px-2 py-1">
			<SkeletonBlock variant={SkeletonVariant.CIRCLE} className="h-6 w-6 shrink-0" />
			<SkeletonBlock className="h-4 w-28" />
		</div>
		{children}
	</div>
);

/** Loading state of a single page, laid out like the catalog page it stands in for. */
export const SkeletonDetail = () => (
	<div
		className="flex min-h-0 w-full flex-1 flex-col overflow-hidden bg-surface-system"
		aria-hidden
	>
		<header className="flex shrink-0 items-center gap-2 border-b border-divider bg-surface-default px-7 py-4 sm:px-10">
			<SkeletonBlock className="h-7 w-64" />
			<div className="ml-auto flex items-center gap-2">
				<SkeletonBlock className="h-6 w-24" />
				<SkeletonBlock className="h-8 w-8" variant={SkeletonVariant.RECTANGLE} />
			</div>
		</header>
		<div className="grid min-h-0 flex-1 grid-cols-[1fr_300px] overflow-hidden">
			<main className="min-w-0 space-y-6 overflow-hidden px-7 py-6 sm:px-10 sm:py-7">
				<DetailCard>
					<div className="space-y-2 p-3">
						<SkeletonBlock className="h-3 w-full" />
						<SkeletonBlock className="h-3 w-full" />
						<SkeletonBlock className="h-3 w-2/3" />
					</div>
				</DetailCard>
				<DetailCard>
					<div className="grid grid-cols-2">
						{Array.from({ length: 6 }).map((_, index) => (
							<div
								key={index}
								className="flex min-h-12 items-center justify-between gap-4 border-b border-divider p-3 odd:border-r [&:nth-last-child(-n+2)]:border-b-0"
							>
								<SkeletonBlock className="h-3 w-1/3" />
								<SkeletonBlock className="h-3 w-1/4" />
							</div>
						))}
					</div>
				</DetailCard>
				<DetailCard>
					<div className="space-y-3 p-3">
						<SkeletonBlock className="h-3 w-full" />
						{Array.from({ length: 4 }).map((_, index) => (
							<SkeletonBlock key={index} className="h-4 w-full" />
						))}
					</div>
				</DetailCard>
			</main>
			<aside className="space-y-4 overflow-hidden border-l border-divider bg-surface-default px-4 py-4 sm:px-5">
				{Array.from({ length: 3 }).map((_, index) => (
					<div key={index} className="space-y-3 rounded-lg border border-divider p-3">
						<SkeletonBlock className="h-4 w-1/2" />
						<SkeletonBlock className="h-3 w-full" />
						<SkeletonBlock className="h-3 w-2/3" />
					</div>
				))}
			</aside>
		</div>
	</div>
);
