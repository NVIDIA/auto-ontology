// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useMemo, useState, type ReactNode } from 'react';
import { Button } from '@/common/Button';
import { ButtonTheme } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { InputsSearch } from '@/common/InputsSearch';
import { PageTitle } from '@/common/PageTitle';
import { SortMenu } from '@/common/SortMenu';
import type { SortDirection, SortMenuOption } from '@/types/sortMenu';
import { useScrolled } from '@/hooks/useScrolled';
import type { TagChip } from '@/types/tags';
import { Spinner } from '@/common/Spinner';
import { SkeletonBlock } from '@/common/Skeleton';
import { SkeletonVariant } from '@/enums/skeleton';
import { ConnectorView } from '@/enums/connectorList';
import { Tag } from '@/common/Tag';
import type {
	CatalogToolbarProps,
	StatBoxProps,
	ToolbarIconButtonProps,
} from '@/types/dataConnectors';
import { Hint } from '@/common/Hint';

/**
 * The surface of a clickable card: a Grey 200 stroke, the backdrop shadow at rest, a menu shadow on hover, and in dark mode a
 * lighter fill and stroke on hover or focus. `group` lets a child (the stat boxes) follow the fill.
 */
export const CARD_SURFACE =
	'group rounded-lg border border-divider bg-surface-default shadow-backdrop transition-shadow [&:hover]:shadow-menu focus-visible:shadow-menu focus-visible:outline-none   dark:hover:border-secondary dark:hover:bg-[var(--color-surface-default)] dark:focus-visible:bg-[var(--color-surface-default)]';

/** "AO-IL Tags": one tag of a card. */
export const TagPill = ({ tag }: { tag: TagChip }) => <Tag label={tag.name} tagId={tag.id} />;

/**
 * "Tags in Cards": the tag icon, the "Tags" label, then one pill each. With none it reads "None";
 * in edit mode `editor` (the pencil that opens the tag picker) follows the pills.
 */
export const TagsRow = ({ tags, editor }: { tags: TagChip[]; editor?: ReactNode }) => (
	<div className="flex items-center gap-2">
		<div className="flex items-center gap-1">
			<Icon name={IconName.Tag} className="h-6 w-6 text-secondary" />
			<span className="text-sm font-semibold text-secondary">Tags</span>
		</div>
		<div className="flex items-start gap-1">
			{tags.length === 0 ? (
				<span className="inline-flex h-6 items-center text-sm text-disabled">None</span>
			) : null}
			{tags.map((tag) => (
				<TagPill key={tag.id} tag={tag} />
			))}
			{editor}
		</div>
	</div>
);

/** "System Button Wrap" from the design system: a 36px bordered icon button. */
export const ToolbarIconButton = ({ icon, label, onClick, disabled }: ToolbarIconButtonProps) => (
	<Hint text={label}>
		<button
			type="button"
			disabled={disabled}
			aria-label={label}
			onClick={onClick}
			className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-divider bg-surface-default text-body transition-colors hover:bg-action-light-hover hover:text-action-text disabled:text-disabled  "
		>
			<Icon name={icon} className="h-6 w-6" />
		</button>
	</Hint>
);

/** "Save" from the design's edit mode; a spinner shows on its left while it saves. */
const SaveButton = ({ editing }: { editing: NonNullable<CatalogToolbarProps['editing']> }) => {
	return (
		<Button
			theme={ButtonTheme.Primary}
			onClick={editing.onSave}
			disabled={editing.saving || !editing.canSave}
			iconPosition="left"
		>
			{editing.saving ? <Spinner aria-label="Saving" className="h-6 w-6" /> : null}
			{editing.saving ? (
				'Saving…'
			) : (
				<>
					<Icon name={IconName.Save} className="h-6 w-6" aria-hidden />
					Save
				</>
			)}
		</Button>
	);
};

/** Edit, or Discard and Save while editing: the design's edit-mode buttons, shared by every list page. */
export const EditActions = ({
	onEdit,
	editing,
}: Pick<CatalogToolbarProps, 'onEdit' | 'editing'>) => (
	<>
		{editing ? (
			<>
				{/* "Discard" and "Save" from the design's edit mode. */}
				<Button
					theme={ButtonTheme.DangerOutline}
					onClick={editing.onDiscard}
					disabled={editing.saving}
				>
					Discard
				</Button>
				<SaveButton editing={editing} />
			</>
		) : onEdit ? (
			<Button theme={ButtonTheme.Primary} iconPosition="left" onClick={onEdit}>
				<Icon name={IconName.Edit} className="h-6 w-6" />
				Edit
			</Button>
		) : null}
	</>
);

/** Search and the card/list switch: the toolbar of every catalog list page. */
export const CatalogToolbar = ({
	title,
	query,
	onQueryChange,
	searchLabel,
	searchPlaceholder,
	view,
	onViewChange,
	sortControl,
	onEdit,
	editing,
}: CatalogToolbarProps) => {
	const [ref, scrolled] = useScrolled<HTMLDivElement>();
	return (
		<div
			ref={ref}
			// -mb-5 cancels the page's gap beneath it, so the cards start right under the line.
			className={`sticky top-0 z-10 -mx-10 -mt-8 -mb-5 border-b bg-surface-system px-10 pb-5 pt-8 ${scrolled ? 'border-divider' : 'border-transparent'}`}
		>
			{title ? (
				<PageTitle
					icon={title.icon}
					back={editing == null ? title.back : undefined}
					className="mb-5"
				>
					{title.label}
				</PageTitle>
			) : null}
			<div className="flex items-center gap-2">
				<InputsSearch
					value={query}
					onChange={onQueryChange}
					placeholder={searchPlaceholder}
					aria-label={searchLabel}
					className="min-w-0 flex-1"
				/>
				<div className="flex shrink-0 items-center gap-2">
					{sortControl}
					{/* The button shows the view it switches to, not the one on screen. */}
					<ToolbarIconButton
						disabled={editing != null}
						icon={view === ConnectorView.Card ? IconName.ViewList : IconName.ViewCard}
						label={
							view === ConnectorView.Card
								? 'Switch to list view'
								: 'Switch to card view'
						}
						onClick={() =>
							onViewChange(
								view === ConnectorView.Card
									? ConnectorView.List
									: ConnectorView.Card,
							)
						}
					/>
					<EditActions onEdit={onEdit} editing={editing} />
				</div>
			</div>
		</div>
	);
};

/** "AO-IL Pagination": the range text, pinned to the bottom of the page. */
export const RangeFooter = ({ count }: { count: number }) => (
	<p className="text-sm text-body" data-testid="range-footer">
		<span className="font-semibold">1-{count}</span> out of{' '}
		<span className="font-semibold">{count}</span>
	</p>
);

/** A labelled value box, as in the design's data card ("Tables", "Added", "Columns"). */
export const StatBox = ({ icon, label, children }: StatBoxProps) => (
	<div className="flex min-w-0 flex-1 flex-col overflow-hidden rounded-lg border border-divider bg-surface-default   dark:group-hover:bg-[var(--color-surface-default)] dark:group-focus-visible:bg-[var(--color-surface-default)]">
		<div className="flex h-8 items-center gap-1 border-b border-divider py-1 pr-[30px] pl-3 text-sm font-semibold text-body ">
			<Icon name={icon} className="h-6 w-6" />
			{label}
		</div>
		<div className="px-4 py-2.5 text-sm text-body">{children}</div>
	</div>
);

/**
 * Sorting for a catalog list: the items in the chosen order, and the sort-by button for the
 * toolbar. `by` says how to read each option's value off an item; names compare as text, case and
 * accents aside, numbers as numbers, and an item with no value goes last whichever way it runs.
 */
export const useCatalogSort = <T, K extends string>(
	items: T[],
	options: SortMenuOption<K>[],
	by: Record<K, (item: T) => string | number | null | undefined>,
	initial: K,
): { sorted: T[]; sortControl: ReactNode } => {
	const [sortBy, setSortBy] = useState<K>(initial);
	const [direction, setDirection] = useState<SortDirection>('asc');
	const sorted = useMemo(() => {
		const read = by[sortBy];
		const sign = direction === 'asc' ? 1 : -1;
		return [...items].sort((a, b) => {
			const left = read(a);
			const right = read(b);
			if (left == null && right == null) return 0;
			if (left == null) return 1;
			if (right == null) return -1;
			if (typeof left === 'number' && typeof right === 'number') return sign * (left - right);
			return (
				sign * String(left).localeCompare(String(right), undefined, { sensitivity: 'base' })
			);
		});
		// `by` is a literal the caller rebuilds each render; what it reads is what `items` holds.
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [items, sortBy, direction]);
	const sortControl = (
		<SortMenu
			bordered
			options={options}
			sortBy={sortBy}
			direction={direction}
			onChange={(nextSortBy, nextDirection) => {
				setSortBy(nextSortBy);
				setDirection(nextDirection);
			}}
		/>
	);
	return { sorted, sortControl };
};

/** The toolbar while a catalog page loads: the title, the search box and the buttons beside it. */
export const CatalogToolbarSkeleton = ({ withTitle = true }: { withTitle?: boolean }) => (
	<div aria-hidden className="flex flex-col gap-5">
		{withTitle ? (
			<div className="flex h-9 items-center gap-3">
				<SkeletonBlock
					onPage
					variant={SkeletonVariant.CIRCLE}
					className="h-6 w-6 shrink-0"
				/>
				<SkeletonBlock onPage className="h-6 w-32" />
			</div>
		) : null}
		<div className="flex items-center gap-2">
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
				className="h-9 w-9 shrink-0"
			/>
			<SkeletonBlock
				onPage
				variant={SkeletonVariant.RECTANGLE}
				className="h-9 w-[72px] shrink-0"
			/>
		</div>
	</div>
);

/** The cards of a catalog list while it loads: a name and owner row over two stat boxes, as in `StatBox`. */
export const CatalogCardsSkeleton = ({ count = 3 }: { count?: number }) => (
	<div aria-hidden className="flex flex-col gap-5">
		{Array.from({ length: count }).map((_, index) => (
			<div key={index} className={`${CARD_SURFACE} flex flex-col gap-2 p-5`}>
				<div className="flex items-center gap-5">
					<div className="flex min-w-0 flex-1 items-center gap-1">
						<SkeletonBlock
							variant={SkeletonVariant.CIRCLE}
							className="h-6 w-6 shrink-0"
						/>
						<SkeletonBlock className="h-6 w-48" />
					</div>
					<SkeletonBlock className="h-5 w-28 shrink-0" />
				</div>
				<div className="grid grid-cols-2 gap-3">
					{[0, 1].map((box) => (
						<div
							key={box}
							className="flex min-w-0 flex-col overflow-hidden rounded-lg border border-divider bg-surface-default"
						>
							<div className="flex h-8 items-center gap-1 border-b border-divider px-3">
								<SkeletonBlock className="h-4 w-20" />
							</div>
							<div className="px-4 py-3.5">
								<SkeletonBlock className="h-4 w-12" />
							</div>
						</div>
					))}
				</div>
			</div>
		))}
	</div>
);

/** The whole Data page while it loads: the tree beside the toolbar and the cards. */
export const DataWorkspaceSkeleton = () => (
	<div className="flex h-full flex-1" role="status" aria-label="Loading data workspace">
		<aside className="w-[248px] shrink-0 border-r border-divider bg-surface-default px-5 pt-12">
			<SkeletonBlock className="mb-5 h-6 w-24" />
			<div aria-hidden className="space-y-3">
				{Array.from({ length: 8 }).map((_, index) => (
					<div key={index} className="flex items-center gap-2 py-1">
						<SkeletonBlock
							variant={SkeletonVariant.CIRCLE}
							className="h-5 w-5 shrink-0"
						/>
						<SkeletonBlock className="h-3.5 flex-1" />
					</div>
				))}
			</div>
		</aside>
		<main className="flex min-w-0 flex-1 flex-col gap-5 overflow-hidden bg-surface-system px-10 pt-8 pb-10">
			<CatalogToolbarSkeleton />
			<CatalogCardsSkeleton count={3} />
		</main>
	</div>
);
