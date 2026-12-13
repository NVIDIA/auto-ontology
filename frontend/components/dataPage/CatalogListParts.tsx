// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';
import { Button } from '@/common/Button';
import { ButtonTheme } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { InputsSearch } from '@/common/InputsSearch';
import { PageTitle } from '@/common/PageTitle';
import { useScrolled } from '@/hooks/useScrolled';
import type { TagChip } from '@/types/tags';
import { Spinner } from '@/common/Spinner';
import { ConnectorView } from '@/enums/connectorList';
import { Tag } from '@/common/Tag';
import type {
	CatalogToolbarProps,
	StatBoxProps,
	ToolbarIconButtonProps,
} from '@/types/dataConnectors';
import { Hint } from '@/common/Hint';

/**
 * The surface of a clickable card: a Grey 200 stroke, a menu shadow on hover, and in dark mode a
 * lighter fill and stroke on hover or focus. `group` lets a child (the stat boxes) follow the fill.
 */
export const CARD_SURFACE =
	'group rounded-lg border border-divider bg-surface-default transition-shadow [&:hover]:shadow-menu focus-visible:shadow-menu focus-visible:outline-none   dark:hover:bg-[var(--color-surface-default)] dark:focus-visible:bg-[var(--color-surface-default)]';

/** "AO-IL Tags": one tag of a card. */
export const TagPill = ({ tag }: { tag: TagChip }) => <Tag label={tag.name} />;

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
	onEdit,
	editing,
}: CatalogToolbarProps) => {
	const [ref, scrolled] = useScrolled<HTMLDivElement>();
	return (
		<div
			ref={ref}
			// -mb-5 cancels the page's gap beneath it, so the cards start right under the line.
			className={`sticky top-0 z-10 -mx-10 -mt-8 -mb-5 border-b bg-surface-system px-10 pb-5 ${title ? 'pt-10' : 'pt-8'} ${scrolled ? 'border-divider' : 'border-transparent'}`}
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
