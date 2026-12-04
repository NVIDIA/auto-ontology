// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { MouseEvent, ReactNode } from 'react';
import { useRouter } from 'next/navigation';
import { Icon, IconName } from '@/common/icons';
import { InputsSearch } from '@/common/InputsSearch';
import { Text } from '@/common/Text';
import type { TagChip } from '@/types/tags';
import { Spinner } from '@/common/Spinner';
import { ConnectorView } from '@/enums/connectorList';
import type {
	CatalogToolbarProps,
	LinkRowProps,
	StatBoxProps,
	ToolbarIconButtonProps,
} from '@/types/dataConnectors';

/**
 * The surface of a clickable card: a Grey 200 stroke, a menu shadow on hover, and in dark mode a
 * lighter fill and stroke on hover or focus. `group` lets a child (the stat boxes) follow the fill.
 */
export const CARD_SURFACE =
	'group rounded-lg border border-[#e9eaea] bg-white transition-shadow [&:hover]:shadow-menu focus-visible:shadow-menu focus-visible:outline-none dark:border-[#2e2e33] dark:bg-[#18181b] dark:hover:border-[#3a3a43] dark:hover:bg-[var(--color-surface-default)] dark:focus-visible:border-[#3a3a43] dark:focus-visible:bg-[var(--color-surface-default)]';

/** "AO-IL Tags": a tag as a pill, in the design system's action colours. */
export const TagPill = ({ tag }: { tag: TagChip }) => (
	<span className="inline-flex h-6 max-w-full min-w-0 shrink items-center rounded-lg bg-[var(--color-action-selected)] px-2 text-sm text-[var(--color-action)]">
		<Text text={tag.name} />
	</span>
);

/**
 * "Tags in Cards": the tag icon, the "Tags" label, then one pill each. With none it reads "None";
 * in edit mode `editor` (the pencil that opens the tag picker) follows the pills.
 */
export const TagsRow = ({ tags, editor }: { tags: TagChip[]; editor?: ReactNode }) => (
	<div className="flex items-center gap-2">
		<div className="flex items-center gap-1">
			<Icon name={IconName.Tag} className="h-6 w-6 text-[#5a5e64] dark:text-[#b8b8c1]" />
			<span className="text-sm font-semibold text-[#5a5e64] dark:text-[#b8b8c1]">Tags</span>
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

/** "AO-IL Table Headers": 32px, 20px side padding, semibold, a 1px divider on the right. */
export const TABLE_HEADER_CELL =
	'h-8 border-r border-[#e9eaea] bg-[#f4f4f5] px-5 py-1 text-left font-semibold whitespace-nowrap text-[#171b20] last:border-r-0 dark:border-[#2e2e33] dark:bg-[#1b1b1d] dark:text-white';

/** "AO-IL Table Cells": 36px, 20px side padding, a 1px divider underneath. */
// Inline children (an icon, an owner chip) are centred in the line rather than sat on
// its baseline, which would add a few pixels under them and make the row taller.
export const TABLE_CELL = 'h-9 px-5 py-1.5 [&>*]:align-middle [&>svg]:block';

/** The rounded frame around a table. */
export const TABLE_FRAME =
	'overflow-x-auto rounded-lg border border-[#e9eaea] bg-white dark:border-[#2e2e33] dark:bg-[#18181b]';

/** A table row, with the design system's hover colours. */
export const TABLE_ROW =
	'border-b border-[#e9eaea] text-[#2b3036] last:border-b-0 hover:bg-[#f1f8e5] hover:text-[#76b900] dark:border-[#2e2e33] dark:text-[#f0f0f3] dark:hover:bg-[#27272e] dark:hover:text-[#8ad21a]';

/** "System Button Wrap" from the design system: a 36px bordered icon button. */
export const ToolbarIconButton = ({ icon, label, onClick, disabled }: ToolbarIconButtonProps) => (
	<button
		type="button"
		disabled={disabled}
		aria-label={label}
		title={label}
		onClick={onClick}
		className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[#e9eaea] bg-white text-[#2b3036] transition-colors hover:bg-[#f1f8e5] hover:text-[#76b900] disabled:text-[#8d9096] dark:border-[#2e2e33] dark:bg-[#18181b] dark:text-[#f0f0f3] dark:hover:bg-[#8ad21a]/12 dark:hover:text-[#8ad21a] dark:disabled:text-[#8a8a94]"
	>
		<Icon name={icon} className="h-6 w-6" />
	</button>
);

/** "Save" from the design's edit mode; a spinner shows on its left while it saves. */
const SaveButton = ({ editing }: { editing: NonNullable<CatalogToolbarProps['editing']> }) => {
	return (
		<button
			type="button"
			onClick={editing.onSave}
			disabled={editing.saving || !editing.canSave}
			className={`inline-flex h-9 items-center gap-1 rounded-lg bg-[#4f8a00] text-sm text-white transition-colors enabled:hover:bg-[var(--color-action-fill-hover)] disabled:bg-[#f4f4f5] disabled:text-[#8d9096] dark:bg-[#8ad21a] dark:text-[#202026] dark:enabled:hover:bg-[var(--color-action-fill-hover)] dark:disabled:bg-[#27272e] dark:disabled:text-[#8a8a94] ${editing.saving ? 'pr-4 pl-2' : 'px-4'}`}
		>
			{editing.saving ? <Spinner aria-label="Saving" className="h-6 w-6" /> : null}
			{editing.saving ? 'Saving…' : 'Save'}
		</button>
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
				<button
					type="button"
					onClick={editing.onDiscard}
					disabled={editing.saving}
					className="inline-flex h-9 items-center rounded-lg border border-[#ea0027] px-4 text-sm text-[#d92b48] transition-colors enabled:hover:bg-[#ea0027] enabled:hover:text-white disabled:border-[#e9eaea] disabled:text-[#8d9096] dark:border-[#f12c2c] dark:text-[#fb6262] dark:enabled:hover:bg-[#f12c2c] dark:enabled:hover:text-[#1b1b1d] dark:disabled:border-[#3a3a43] dark:disabled:text-[#8a8a94]"
				>
					Discard
				</button>
				<SaveButton editing={editing} />
			</>
		) : onEdit ? (
			<button
				type="button"
				onClick={onEdit}
				className="inline-flex h-9 items-center gap-1 rounded-lg bg-[#4f8a00] pr-4 pl-2 text-sm text-white transition-colors hover:bg-[var(--color-action-fill-hover)] dark:bg-[#8ad21a] dark:text-[#202026] dark:hover:bg-[var(--color-action-fill-hover)]"
			>
				<Icon name={IconName.Edit} className="h-6 w-6" />
				Edit
			</button>
		) : null}
	</>
);

/** Search, the card/list switch and Download: the toolbar of every catalog list page. */
export const CatalogToolbar = ({
	query,
	onQueryChange,
	searchLabel,
	view,
	onViewChange,
	onDownload,
	downloadDisabled,
	onEdit,
	editing,
}: CatalogToolbarProps) => (
	<div className="flex flex-wrap items-center justify-between gap-3">
		<InputsSearch
			value={query}
			onChange={onQueryChange}
			aria-label={searchLabel}
			className="w-[382px] max-w-full"
		/>
		<div className="flex items-center gap-2">
			{/* The button shows the view it switches to, not the one on screen. */}
			<ToolbarIconButton
				disabled={editing != null}
				icon={view === ConnectorView.Card ? IconName.ViewList : IconName.ViewCard}
				label={view === ConnectorView.Card ? 'Switch to list view' : 'Switch to card view'}
				onClick={() =>
					onViewChange(
						view === ConnectorView.Card ? ConnectorView.List : ConnectorView.Card,
					)
				}
			/>
			{onDownload ? (
				/* "Green Outline" from the design system's Buttons page. */
				<button
					type="button"
					disabled={downloadDisabled}
					onClick={onDownload}
					className="inline-flex h-9 items-center gap-1 rounded-lg border border-[#76b900] bg-transparent pr-4 pl-2 text-sm text-[#76b900] transition-colors hover:border-transparent hover:bg-[var(--color-action-fill-hover)] hover:text-white disabled:cursor-default disabled:border-[#e9eaea] disabled:bg-transparent disabled:text-[#8d9096] dark:border-[#8ad21a] dark:text-[#8ad21a] dark:hover:border-transparent dark:hover:bg-[var(--color-action-fill-hover)] dark:hover:text-[#202026] dark:disabled:border-[#2e2e33] dark:disabled:bg-transparent dark:disabled:text-[#8a8a94]"
				>
					<Icon name={IconName.Excel} className="h-6 w-6" />
					Download
				</button>
			) : null}
			<EditActions onEdit={onEdit} editing={editing} />
		</div>
	</div>
);

/** "AO-IL Pagination": the range text, pinned to the bottom of the page. */
export const RangeFooter = ({ count }: { count: number }) => (
	<p className="text-sm text-[#2b3036] dark:text-[#f0f0f3]" data-testid="range-footer">
		<span className="font-semibold">1-{count}</span> out of{' '}
		<span className="font-semibold">{count}</span>
	</p>
);

/** A labelled value box, as in the design's data card ("Tables", "Added", "Columns"). */
export const StatBox = ({ icon, label, children }: StatBoxProps) => (
	<div className="flex min-w-0 flex-1 flex-col overflow-hidden rounded-lg border border-[#e9eaea] bg-white dark:border-[#2e2e33] dark:bg-[#18181b] dark:group-hover:bg-[var(--color-surface-default)] dark:group-focus-visible:bg-[var(--color-surface-default)]">
		<div className="flex h-8 items-center gap-1 border-b border-[#e9eaea] py-1 pr-[30px] pl-3 text-sm font-semibold text-[#2b3036] dark:border-[#2e2e33] dark:text-[#f0f0f3]">
			<Icon name={icon} className="h-6 w-6" />
			{label}
		</div>
		<div className="px-4 py-2.5 text-sm text-[#2b3036] dark:text-[#f0f0f3]">{children}</div>
	</div>
);

/**
 * A table row that opens `href` wherever it is clicked. A link, button or field
 * inside the row acts on its own and is left alone, and a modified click opens
 * a new tab, as it would on a link. `disabled` makes it a plain row, for edit
 * mode where the cells hold controls.
 */
export const LinkRow = ({ href, disabled = false, children }: LinkRowProps) => {
	const router = useRouter();
	const open = (event: MouseEvent<HTMLTableRowElement>) => {
		if (disabled || event.defaultPrevented || event.button !== 0) return;
		if (
			event.target instanceof Element &&
			event.target.closest('a,button,select,input,textarea')
		) {
			return;
		}
		if (event.metaKey || event.ctrlKey) {
			window.open(href, '_blank');
			return;
		}
		router.push(href);
	};
	return (
		<tr onClick={open} className={`${TABLE_ROW}${disabled ? '' : ' cursor-pointer'}`}>
			{children}
		</tr>
	);
};
