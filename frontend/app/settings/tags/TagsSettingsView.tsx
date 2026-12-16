// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { UserAvatar } from '@/common/UserAvatar';
import { TextInput } from '@/common/Input';
import {
	PaginationArrowButton,
	PaginationItemRangeText,
	PaginationNavigationGroup,
	PaginationPageList,
	PaginationRoot,
} from '@nvidia/foundations-react-core';
import Link from 'next/link';
import { useRouter, useSearchParams } from 'next/navigation';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';

import { tagsApi, type TagSortField } from '@/api/tags';
import { usersApi } from '@/api/users';
import { Button } from '@/common/Button';
import { FilterMenu, type FilterGroup } from '@/common/FilterMenu';
import { formatDate } from '@/common/date';
import { EmptyState, NoResults } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { ConfirmModal, ModalCreateNewItem } from '@/common/modal';
import { PopoverMenu } from '@/common/PopoverMenu';
import { InputsSearch } from '@/common/InputsSearch';
import { SortMenu } from '@/common/SortMenu';
import { SkeletonBlock, SkeletonRows } from '@/common/Skeleton';
import { SkeletonVariant } from '@/enums/skeleton';
import { Table, TABLE_CARD_CONTAINER_CLASSNAME } from '@/common/Table';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { AUTO_GENERATED_LABEL, MAX_TAG_NAME_LENGTH } from '@/constants/tags';
import { ButtonTheme, Size } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { useDebouncedValue } from '@/hooks/useDebouncedValue';
import { useInfiniteList } from '@/hooks/useInfiniteList';
import { invalidateTagVocabulary } from '@/lib/queries/tags';
import { isProtectedTag } from '@/lib/tags';
import type { TableColumn } from '@/types/table';
import type { SortDirection, SortMenuOption } from '@/types/sortMenu';
import type { User } from '@/types/auth';
import type { Tag, TagAuthor } from '@/types/tags';

import { TagDetailView } from './TagDetailView';
import {
	FOCUS_PARAM,
	MAX_TAG_PAGE_SIZE,
	MIN_TAG_PAGE_SIZE,
	TAG_PAGE_CHROME,
	TAG_ROW_HEIGHT,
	TAGS_PANEL_CLASSNAME,
	TAGS_PANEL_PADDING,
	tagPath,
} from './tags-path';
import { initials } from '@/lib/initials';

/** As long as the Rules list waits: long enough to type a word into the box. */
const SEARCH_DEBOUNCE_MS = 1000;
const SORT_OPTIONS: SortMenuOption<TagSortField>[] = [
	{ key: 'name', label: 'Name' },
	{ key: 'created', label: 'Created Date' },
	{ key: 'modified', label: 'Modified Date' },
];

/**
 * The open name dialog, and which tag it renames.
 *
 * One dialog serves both actions: the field, its length cap and the
 * duplicate-name check are the same for a new name and a changed one, and the
 * only difference is which request the submit button makes.
 */
type NameDialog = { mode: 'create' } | { mode: 'rename'; tag: Tag };

/**
 * Both timestamps are serialised from one row by one serialiser, so an
 * untouched tag has them byte-identical and no date parsing is needed to tell.
 * Rendering the creation date twice would read as an edit that never happened.
 */
const modifiedLabel = (tag: Tag): string =>
	tag.modified === tag.created ? 'Never' : formatDate(tag.modified);

/**
 * Every cell keeps its content on a 20px line — the height of an author avatar
 * — because the table aligns cells to their top edge. Without it the dates
 * would sit a few pixels above the avatar beside them.
 */
const CELL_LINE = '';

/** The tag drawn as the chip it is everywhere else in the app, as in the legacy list. */
const TAG_PILL =
	'inline-flex h-6 min-w-0 max-w-full items-center rounded-lg bg-[var(--color-action-selected)] px-2 text-sm text-action-text';

/**
 * Who an author column names, with the initial the rest of the app draws a
 * person as.
 *
 * The resolved account, or "Auto Generated" where there is none — which covers
 * a tag the deployment generated itself, an author nobody recorded, and an id
 * whose account has since been deleted, since these ids are not foreign keys
 * and outlive the user. One answer for all three on purpose, as the note
 * beside `AUTO_GENERATED_LABEL` in `constants/tags.ts` says.
 */
const TagAuthorCell = ({ author }: { author: TagAuthor | null | undefined }) => {
	const name = author?.name || author?.email || '';
	const label = name || AUTO_GENERATED_LABEL;

	return (
		<span className="flex min-w-0 items-center gap-2">
			<UserAvatar size="sm" image={author?.image} muted={name === ''}>
				{initials(label)}
			</UserAvatar>
			<span>{label}</span>
		</span>
	);
};

// The list's columns as the table lays them out: the header text and each column's share of the width.
const TAGS_SKELETON_COLUMNS = [
	{ label: 'Name', className: 'w-[14%]', cell: 'h-6 w-16 rounded-md' },
	{ label: 'Created By', className: 'w-[22%]', cell: 'h-3 w-32' },
	{ label: 'Created Date', className: 'w-[16%]', cell: 'h-3 w-20' },
	{ label: 'Modified By', className: 'w-[22%]', cell: 'h-3 w-32' },
	{ label: 'Modified Date', className: 'w-[16%]', cell: 'h-3 w-20' },
	{ label: 'Actions', className: 'w-[10%]', cell: 'h-4 w-4' },
];

/**
 * The Tags page while its first list loads (bars straight on the page are `onPage`), drawn where the page's parts land: the title, the
 * search row ending in Create New Tag, the table with its real header and 36px rows, and the
 * pager under it. The panel clips what does not fit, as it does the real rows.
 */
const TagsListSkeleton = () => (
	<div role="status" aria-label="Loading tags" className="flex w-full flex-1 flex-col gap-5">
		<div aria-hidden className="flex items-center gap-3">
			<SkeletonBlock onPage variant={SkeletonVariant.CIRCLE} className="h-6 w-6 shrink-0" />
			<SkeletonBlock onPage className="h-6 w-16" />
		</div>
		<div aria-hidden className="flex items-center gap-2">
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
				className="h-9 w-[136px] shrink-0"
			/>
		</div>
		<div aria-hidden className={`${TABLE_CARD_CONTAINER_CLASSNAME} min-h-0`}>
			<div className="flex h-8 items-center bg-surface-header dark:bg-divider">
				{TAGS_SKELETON_COLUMNS.map((column) => (
					<div
						key={column.label}
						className={`${column.className} px-5 text-sm font-semibold whitespace-nowrap text-heading`}
					>
						{column.label}
					</div>
				))}
			</div>
			{Array.from({ length: 12 }).map((_, row) => (
				<div key={row} className="flex h-9 items-center border-t border-divider">
					{TAGS_SKELETON_COLUMNS.map((column) => (
						<div key={column.label} className={`${column.className} px-5`}>
							<SkeletonBlock className={column.cell} />
						</div>
					))}
				</div>
			))}
		</div>
		<div aria-hidden className="mt-auto flex items-center gap-3 px-2 pb-4">
			<SkeletonBlock onPage variant={SkeletonVariant.CIRCLE} className="h-8 w-8" />
			<SkeletonBlock onPage variant={SkeletonVariant.CIRCLE} className="h-8 w-8" />
			<SkeletonBlock onPage className="h-3 w-24" />
		</div>
	</div>
);

const TagsList = () => {
	const router = useRouter();
	// This page is the only one that writes the vocabulary, and every picker in
	// the app reads it. Each write below tells the cache so, which is what
	// keeps a tag renamed here from lingering under its old name in a picker
	// opened later in the same session.
	const queryClient = useQueryClient();
	const [dialog, setDialog] = useState<NameDialog | null>(null);
	const [name, setName] = useState('');
	const [submitting, setSubmitting] = useState(false);
	const [submitError, setSubmitError] = useState<string | null>(null);

	const [confirmDeleteTag, setConfirmDeleteTag] = useState<Tag | null>(null);
	const [deleting, setDeleting] = useState(false);
	const [deleteError, setDeleteError] = useState<string | null>(null);

	const [query, setQuery] = useState('');
	const debouncedQuery = useDebouncedValue(query.trim(), SEARCH_DEBOUNCE_MS);
	// Whether a first page has ever landed, so the box is not drawn over a list
	// that has not arrived and then withdrawn when it turns out to be empty.
	const [hasLoaded, setHasLoaded] = useState(false);
	const [sortBy, setSortBy] = useState<TagSortField>('name');
	const [direction, setDirection] = useState<SortDirection>('asc');
	const [filter, setFilter] = useState<{ createdBy: string | null; modifiedBy: string | null }>({
		createdBy: null,
		modifiedBy: null,
	});
	// The accounts a tag can be filtered by. A caller who may not list accounts
	// gets a filter with nobody to pick, which is honest.
	const [users, setUsers] = useState<User[]>([]);
	useEffect(() => {
		let active = true;
		void usersApi.list().then((result) => {
			if (active) setUsers(result.users);
		});
		return () => {
			active = false;
		};
	}, []);
	const userOptions = users.map((user) => ({ value: user.id, label: user.name || user.email }));
	const filterGroups: FilterGroup[] = [
		{ key: 'createdBy', label: 'Created By', options: userOptions, single: true },
		{ key: 'modifiedBy', label: 'Modified By', options: userOptions, single: true },
	];

	// The height of the panel the list sits in, which is what sets the page size.
	// Nothing is read until it is known, so the first request is already the right size.
	const panelRef = useRef<HTMLDivElement>(null);
	const [panelHeight, setPanelHeight] = useState<number | null>(null);
	useEffect(() => {
		const panel = panelRef.current;
		if (panel == null) return undefined;
		const observer = new ResizeObserver(() => setPanelHeight(panel.clientHeight));
		observer.observe(panel);
		setPanelHeight(panel.clientHeight);
		return () => observer.disconnect();
	}, []);
	const pageSize =
		panelHeight == null
			? MIN_TAG_PAGE_SIZE
			: Math.min(
					MAX_TAG_PAGE_SIZE,
					Math.max(
						MIN_TAG_PAGE_SIZE,
						Math.floor((panelHeight - TAG_PAGE_CHROME) / TAG_ROW_HEIGHT),
					),
				);

	// The list is paged. Another search, filter, order or page size starts it over at page one.
	const listingKey = JSON.stringify([debouncedQuery, sortBy, direction, filter, pageSize]);
	const [pageState, setPageState] = useState({ key: listingKey, page: 1 });
	const page = pageState.key === listingKey ? pageState.page : 1;

	const fetchTagsPage = useCallback(
		async (skip: number, limit: number) => {
			// The one caller that asks for authors: this is the page with the two
			// columns that show them.
			const response = await tagsApi.getAll({
				...(debouncedQuery ? { query: debouncedQuery } : {}),
				authors: true,
				sortBy,
				direction,
				...(filter.createdBy ? { createdBy: filter.createdBy } : {}),
				...(filter.modifiedBy ? { modifiedBy: filter.modifiedBy } : {}),
				skip: skip + (page - 1) * pageSize,
				limit,
			});
			setHasLoaded(true);
			if (response.error) return { error: response.message ?? 'Failed to load tags.' };
			return { items: response.data ?? [], total: response.total ?? 0 };
		},
		[debouncedQuery, sortBy, direction, filter, page, pageSize],
	);

	const {
		items: tags,
		isLoading: loading,
		error,
		total,
		reload,
	} = useInfiniteList(fetchTagsPage, {
		pageSize,
		itemKey: (tag) => tag.id,
		enabled: panelHeight != null,
	});

	// True until the first page has landed (or failed), and never again after.
	const [firstLoadDone, setFirstLoadDone] = useState(false);
	if (!firstLoadDone && !loading && (hasLoaded || error != null)) setFirstLoadDone(true);
	const initialLoading = !firstLoadDone;

	const trimmedName = name.trim();
	const renaming = dialog?.mode === 'rename' ? dialog.tag : null;
	// A rename has to change something. Submitting the identical name would
	// advance `modified` and leave the row reading as edited when it was not.
	//
	// A name another tag holds is *not* checked here, unlike a rule's: with a
	// page of the vocabulary on screen the check would read a fraction of it and
	// stay quiet about a duplicate sitting on a page nobody has scrolled to,
	// which is worse than not claiming to check at all. `uq_tag_name_lower` and
	// the DAL in front of it own the rule; the 409 they answer becomes
	// `submitError` below, in the backend's own wording.
	const unchanged = renaming != null && trimmedName === renaming.name;
	const canSubmit = !submitting && trimmedName.length > 0 && !unchanged;

	const openCreateModal = () => {
		setName('');
		setSubmitError(null);
		setDialog({ mode: 'create' });
	};

	// Opens on the tag's current name rather than empty: a rename is usually an
	// edit of what is there, and it is also what `unchanged` measures against.
	const openRenameModal = (tag: Tag) => {
		setName(tag.name);
		setSubmitError(null);
		setDialog({ mode: 'rename', tag });
	};

	const closeDialog = () => {
		if (submitting) return;
		setDialog(null);
		setSubmitError(null);
	};

	const handleSubmit = async () => {
		if (!canSubmit || dialog == null) return;
		setSubmitting(true);
		setSubmitError(null);

		const creating = dialog.mode === 'create';
		const response = creating
			? await tagsApi.create({ name: trimmedName })
			: await tagsApi.update(dialog.tag.id, { name: trimmedName });
		setSubmitting(false);

		if (response.error) {
			setSubmitError(response.message ?? `Failed to ${creating ? 'create' : 'rename'} tag.`);
			return;
		}

		setDialog(null);
		void invalidateTagVocabulary(queryClient);
		// Re-read rather than splice the answer into the rows on screen, even
		// though both requests return the whole tag: the list is ordered by name
		// and read a page at a time, so a new or renamed tag generally belongs in
		// a window nobody has loaded — and a create also moves every later tag
		// one place along, which is what the loaded pages were windows on.
		reload();
	};

	const handleRequestDelete = (tag: Tag) => {
		setDeleteError(null);
		setConfirmDeleteTag(tag);
	};

	const handleCancelDelete = () => {
		if (deleting) return;
		setConfirmDeleteTag(null);
		setDeleteError(null);
	};

	const handleConfirmDelete = async () => {
		if (confirmDeleteTag == null) return;
		setDeleting(true);
		setDeleteError(null);

		const response = await tagsApi.delete(confirmDeleteTag.id);
		setDeleting(false);

		if (response.error) {
			setDeleteError(response.message ?? 'Failed to delete tag.');
			return;
		}

		setConfirmDeleteTag(null);
		void invalidateTagVocabulary(queryClient);
		// Re-read rather than drop the row locally, for the reason the create
		// path re-reads: the pages already loaded were windows on a list one tag
		// longer, so keeping them would leave it a row short at every window
		// boundary the reader has scrolled past. Deleting the only tag on the last
		// page steps back to the page before it, which re-reads by itself.
		if (tags.length === 1 && page > 1) setPageState({ key: listingKey, page: page - 1 });
		else reload();
	};

	// The list is narrowed by a query rather than by the rows on screen: with a
	// page at a time loaded, filtering what has arrived would answer from a
	// fraction of the vocabulary. Same arrangement as the Rules list.
	const filtered = filter.createdBy != null || filter.modifiedBy != null;
	const searching = debouncedQuery !== '' || filtered;

	const columns: TableColumn<Tag>[] = [
		{
			key: 'name',
			header: 'Name',
			// A real link rather than the row's click handler alone: it keeps
			// middle-click and "open in new tab" on the tag's name. The row stays
			// clickable too, so the whole width still opens the tag.
			cell: (tag) => (
				<Link
					href={tagPath(tag.id)}
					prefetch={false}
					onClick={(e) => e.stopPropagation()}
					className="flex min-w-0 items-center"
				>
					<span className={TAG_PILL}>
						<Text text={tag.name} />
					</span>
				</Link>
			),
		},
		{
			key: 'created_by',
			header: 'Created By',
			width: 'w-px',
			nowrap: true,
			cell: (tag) => <TagAuthorCell author={tag.created_by_user} />,
		},
		{
			key: 'created',
			header: 'Created Date',
			width: 'w-px',
			nowrap: true,
			className: CELL_LINE,
			cell: (tag) => formatDate(tag.created),
		},
		{
			key: 'modified_by',
			header: 'Modified By',
			width: 'w-px',
			nowrap: true,
			// Blank rather than an author for a tag nothing has edited: there is no
			// editor at all, which is the same thing the date column says as "Never".
			cell: (tag) =>
				tag.modified === tag.created ? null : (
					<TagAuthorCell author={tag.modified_by_user} />
				),
		},
		{
			key: 'modified',
			header: 'Modified Date',
			width: 'w-px',
			nowrap: true,
			className: CELL_LINE,
			cell: (tag) => modifiedLabel(tag),
		},
		{
			key: 'actions',
			header: <span className="sr-only">Actions</span>,
			width: 'w-px',
			nowrap: true,
			// Hugs the menu button: tighter side padding than the other columns.
			headerClassName: 'px-2!',
			className: 'px-2!',
			cell: (tag) =>
				isProtectedTag(tag) ? null : (
					// Stop propagation so opening the menu never also opens the tag.
					<span
						role="presentation"
						onClick={(e) => e.stopPropagation()}
						className="flex justify-end"
					>
						<PopoverMenu
							items={[
								{
									label: 'Rename Tag',
									icon: <Icon name={IconName.Pencil} className="h-6 w-6" />,
									onClick: () => openRenameModal(tag),
								},
								{
									label: 'Delete Tag',
									icon: <Icon name={IconName.Trash} className="h-6 w-6" />,
									onClick: () => handleRequestDelete(tag),
									danger: true,
								},
							]}
							trigger={({ toggle }) => (
								<Button
									theme={ButtonTheme.Icon}
									size={Size.SMALL}
									iconOnly
									type="button"
									onClick={toggle}
									aria-label={`Actions for ${tag.name}`}
								>
									<Icon name={IconName.DotsVertical} className="h-6 w-6" />
								</Button>
							)}
						/>
					</span>
				),
		},
	];

	return (
		<>
			{/* Paged, so the list never scrolls: the pagination below moves between
			    pages, and the panel is clipped rather than scrolled. */}
			<div
				ref={panelRef}
				className={`flex min-h-0 flex-1 flex-col overflow-hidden ${TAGS_PANEL_PADDING}`}
			>
				<div className="flex w-full flex-1 flex-col gap-5">
					{initialLoading ? (
						// Nothing of the page is shown until the first list is known: the
						// title, toolbar and rows, or the empty state, would flash and then
						// be swapped out. Later reloads (search, sort) keep the page.
						<TagsListSkeleton />
					) : (
						<>
							<div className="flex items-center gap-3">
								<Icon name={IconName.Tag} className="h-6 w-6 shrink-0 text-body" />
								<Text as="h1" variant={TextVariant.PageTitle}>
									Tags
								</Text>
							</div>

							{/* A box for narrowing a list, so there is none until there is a
					    list: the empty state is a page about making the first tag,
					    and a search over nothing is one more control to read past.
					    It survives a query that matches nothing, though — that list
					    is empty *because* of the box, and taking it away would leave
					    no way to clear the query and get the tags back. It also stays
					    through a reload, which empties the rows for a moment: unmounting
					    the sort menu then would close it mid-choice. */}
							{hasLoaded && (tags.length > 0 || searching || loading) ? (
								<div className="flex items-center gap-2">
									<InputsSearch
										value={query}
										onChange={setQuery}
										placeholder="Search Tags…"
										aria-label="Search tags"
										className="min-w-0 flex-1"
									/>
									<FilterMenu
										groups={filterGroups}
										selected={{
											createdBy: filter.createdBy ? [filter.createdBy] : [],
											modifiedBy: filter.modifiedBy
												? [filter.modifiedBy]
												: [],
										}}
										onChange={(key, values) =>
											setFilter((current) => ({
												...current,
												[key]: values[0] ?? null,
											}))
										}
										onReset={() =>
											setFilter({ createdBy: null, modifiedBy: null })
										}
									/>
									<SortMenu
										bordered
										options={SORT_OPTIONS}
										sortBy={sortBy}
										direction={direction}
										onChange={(nextSortBy, nextDirection) => {
											setSortBy(nextSortBy);
											setDirection(nextDirection);
										}}
									/>
									<Button
										theme={ButtonTheme.Primary}
										size={Size.REGULAR}
										type="button"
										onClick={openCreateModal}
										iconPosition="left"
									>
										<Icon name={IconName.Tag} className="h-6 w-6" />
										Create New Tag
									</Button>
								</div>
							) : null}

							{!loading && error != null && tags.length === 0 ? (
								<div className="rounded-lg border border-error-bg bg-error-bg px-4 py-3 text-sm text-error-text dark:border-error-bg dark:bg-error-bg">
									{error}
								</div>
							) : null}

							{loading ? (
								<div className="py-2" role="status" aria-label="Loading tags">
									<SkeletonRows rows={4} />
								</div>
							) : tags.length > 0 ? (
								<Table
									columns={columns}
									layout="auto"
									rows={tags}
									rowKey={(tag) => tag.id}
									onRowClick={(tag) => router.push(tagPath(tag.id))}
									rowClickIsPointerShortcut
								/>
							) : null}

							{/* Stuck to the bottom of the panel, whatever the rows leave free, with the panel's 40px padding beneath it. */}
							{!loading && tags.length > 0 && (
								<div className="mt-auto">
									<PaginationRoot
										totalItems={total}
										pageSize={pageSize}
										page={page}
										onPageChange={(next) =>
											setPageState({ key: listingKey, page: next })
										}
									>
										<PaginationNavigationGroup withTabs>
											<PaginationArrowButton direction="previous" />
											<PaginationPageList />
											<PaginationArrowButton direction="next" />
										</PaginationNavigationGroup>
										<PaginationItemRangeText
											rangeTextFormatFn={({
												firstItemIndex,
												lastItemIndex,
												totalItems,
											}) =>
												`${firstItemIndex}-${lastItemIndex} out of ${totalItems}`
											}
										/>
									</PaginationRoot>
								</div>
							)}

							{/* A search that matches nothing is not a deployment with no
					    tags, so it says so and offers no first tag to make — the
					    box above is what to change. */}
							{!loading && error == null && tags.length === 0 ? (
								searching ? (
									// The Glossary's own "not found" state, so a search that matches
									// nothing reads the same on both pages.
									<NoResults
										className="flex-1"
										message={
											debouncedQuery
												? `'${debouncedQuery}' Tag Not Found`
												: 'No Tags Match The Filters'
										}
									/>
								) : (
									<EmptyState
										variant={EmptyStateVariant.Inline}
										icon={IconName.Tag}
										title="No Tags Yet"
										description="Tags label catalog items so they can be found and governed together."
										action={{
											shadow: false,
											label: 'Create New Tag',
											icon: IconName.Tag,
											onClick: openCreateModal,
										}}
										className="rounded-lg border border-dashed border-divider bg-surface-default  "
									/>
								)
							) : null}
						</>
					)}
				</div>
			</div>

			<ModalCreateNewItem
				open={dialog !== null}
				onClose={closeDialog}
				icon={IconName.Tag}
				title={renaming == null ? 'Create New Tag' : 'Rename Tag'}
				submitLabel={renaming == null ? 'Create' : 'Save'}
				canSubmit={canSubmit}
				onSubmit={handleSubmit}
				error={submitError}
			>
				<div>
					<label
						htmlFor="tag-name"
						className="mb-1 flex items-center gap-2 text-sm font-semibold text-body"
					>
						<Icon name={IconName.Tag} className="h-6 w-6 text-secondary" />
						Tag Name
						<span className="font-normal text-secondary">
							(Max. {MAX_TAG_NAME_LENGTH})
						</span>
					</label>
					<TextInput
						id="tag-name"
						type="text"
						value={name}
						maxLength={MAX_TAG_NAME_LENGTH}
						onChange={(e) => {
							setName(e.target.value);
							// The message names the name that was refused — "a tag
							// with this name already exists" — so editing the name
							// makes it stale rather than helpful.
							setSubmitError(null);
						}}
						placeholder="Type Tag Name"
					/>
				</div>

				{/* Footer rule. Negative margins cancel the modal body's padding so it
				    spans the full width, as the dialog's header rule does. */}
			</ModalCreateNewItem>

			<ConfirmModal
				open={confirmDeleteTag !== null}
				title="Delete Tag"
				message={
					confirmDeleteTag == null
						? ''
						: `Are you sure you want to delete "${confirmDeleteTag.name}"? This action cannot be undone.`
				}
				onConfirm={handleConfirmDelete}
				onCancel={handleCancelDelete}
				confirming={deleting}
				error={deleteError}
			/>
		</>
	);
};

/** The panel while the boundary above resolves, so the Suspense fallback matches. */
export const TagsSettingsSkeleton = () => (
	<main className={TAGS_PANEL_CLASSNAME}>
		<div className={`flex w-full flex-1 flex-col ${TAGS_PANEL_PADDING}`}>
			<TagsListSkeleton />
		</div>
	</main>
);

/**
 * The Tags settings screen: the list, or one tag named by `?focus=`.
 *
 * One route rather than `/settings/tags/[tag_id]`, matching how Terms and the
 * data catalog address a selection — and `SettingsNav` keeps Tags highlighted
 * either way, since it matches on the path.
 */
export const TagsSettingsView = () => {
	const focusId = useSearchParams().get(FOCUS_PARAM);
	const focused = focusId != null && focusId !== '';

	// One frame for both views: each pages its own list and so owns the element
	// that scrolls, for the reason `TAGS_PANEL_CLASSNAME` gives.
	return (
		<main className={TAGS_PANEL_CLASSNAME}>
			{/* Keyed by the tag so switching tags remounts rather than leaving the
			    previous tag on screen while the next one loads. */}
			{focused ? <TagDetailView key={focusId} tagId={focusId} /> : <TagsList />}
		</main>
	);
};
