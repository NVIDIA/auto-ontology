// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { InputsSearch } from '@/common/InputsSearch';
import { SortMenu } from '@/common/SortMenu';
import type { SortDirection, SortMenuOption } from '@/types/sortMenu';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSession } from '@/auth/auth-client';
import { userCan } from '@/auth/permissions';
import type { Conversation } from '@/types/chat';
import { Button } from '@/common/Button';
import { EmptyState } from '@/common/EmptyState';
import { Size, ButtonTheme } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { WorkingDots } from '@/common/WorkingDots';
import { Icon, IconName } from '@/common/icons';
import { Checkbox } from '@/common/Checkbox';
import { SkeletonRows } from '@/common/Skeleton';
import { ConfirmModal } from '@/common/modal';
import { PopoverMenu, type PopoverMenuItem } from '@/common/PopoverMenu';
import { Hint } from '@/common/Hint';
import dayjs from 'dayjs';

type ChatSidebarProps = {
	conversations: Conversation[];
	activeId: string | null;
	onSelect: (id: string) => void;
	onNewChat: () => void;
	onRename: (id: string, title: string) => void;
	onDelete: (id: string) => void;
	/** Deletes several chats at once (the Select mode's bulk action). */
	onDeleteMany?: (ids: string[]) => void | Promise<void>;
	isOpen: boolean;
	onToggle: () => void;
	sidebarLoading?: boolean;
	/** Desktop only: hides the panel so the conversation gets the width. */
	collapsed?: boolean;
	onCollapse?: () => void;
	onExpand?: () => void;
	/** Conversations whose answer is still being worked on while another chat is open. */
	runningIds?: ReadonlySet<string>;
	/** Chats that finished while another was open: how they ended, until opened. */
	unreadStatus?: ReadonlyMap<string, 'success' | 'failed'>;
	/** Hides the New chat button: already on the empty greeting, it would do nothing. */
	hideNewChat?: boolean;
};

function ConversationItem({
	conv,
	isActive,
	running,
	unread,
	selecting,
	selected,
	onToggleSelected,
	onSelect,
	onRename,
	onDelete,
	canDelete,
}: {
	conv: Conversation;
	isActive: boolean;
	running: boolean;
	unread?: 'success' | 'failed';
	/** Select mode: the row is a checkbox for bulk delete instead of a link to the chat. */
	selecting: boolean;
	selected: boolean;
	onToggleSelected: () => void;
	onSelect: () => void;
	onRename: (title: string) => void;
	onDelete: () => void;
	canDelete: boolean;
}) {
	const [editing, setEditing] = useState(false);
	const [confirmDelete, setConfirmDelete] = useState(false);
	const [editValue, setEditValue] = useState(conv.title);
	const inputRef = useRef<HTMLInputElement>(null);

	useEffect(() => {
		if (editing) inputRef.current?.focus();
	}, [editing]);

	const handleRenameSubmit = useCallback(() => {
		const trimmed = editValue.trim();
		if (trimmed && trimmed !== conv.title) {
			onRename(trimmed);
		}
		setEditing(false);
	}, [editValue, conv.title, onRename]);

	if (editing) {
		return (
			<li>
				<form
					onSubmit={(e) => {
						e.preventDefault();
						handleRenameSubmit();
					}}
					className="flex items-center gap-1.5 py-1 pr-1.5 pl-[7px]"
				>
					<Icon
						name={IconName.ChatBubble}
						className="mr-1 h-[18px] w-[18px] shrink-0 text-body"
						aria-hidden
					/>
					<input
						ref={inputRef}
						aria-label="Conversation title"
						className="h-9 min-w-0 flex-1 rounded-lg border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] px-3 text-sm text-body outline-none focus:ring-1 focus:ring-link"
						value={editValue}
						onChange={(e) => setEditValue(e.target.value)}
						onBlur={handleRenameSubmit}
						onKeyDown={(e) => {
							if (e.key === 'Escape') {
								setEditValue(conv.title);
								setEditing(false);
							}
						}}
					/>
					{/* mouse-down is held back so the field keeps focus: blur would save before the click lands. */}
					<button
						type="button"
						aria-label="Cancel rename"
						onMouseDown={(e) => e.preventDefault()}
						onClick={() => {
							setEditValue(conv.title);
							setEditing(false);
						}}
						className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-error/60 text-white transition-colors hover:bg-error focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-error/40"
					>
						<Icon name={IconName.CloseX} className="h-5 w-5" aria-hidden />
					</button>
					<button
						type="submit"
						aria-label="Save name"
						onMouseDown={(e) => e.preventDefault()}
						className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-success/60 text-white transition-colors hover:bg-success focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-success/40"
					>
						<Icon name={IconName.Check} className="h-5 w-5" aria-hidden />
					</button>
				</form>
			</li>
		);
	}

	if (selecting) {
		return (
			<li>
				<label className="flex h-9 w-full cursor-pointer items-center gap-1.5 overflow-hidden rounded-md pr-1.5 pl-[3px] text-sm text-body transition-colors hover:bg-action-light-hover">
					<Checkbox
						checked={selected}
						onChange={onToggleSelected}
						aria-label={`Select ${conv.title}`}
					/>
					<span className="min-w-0 flex-1 truncate">{conv.title}</span>
				</label>
			</li>
		);
	}

	return (
		<li className="group relative">
			<button
				type="button"
				onClick={onSelect}
				aria-current={isActive ? 'true' : undefined}
				className={`flex w-full items-center gap-2 overflow-hidden rounded-md py-2 pr-1.5 pl-[7px] text-left text-sm transition-colors group-focus-within:pr-8 group-hover:pr-8 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-divider-strong ${
					isActive
						? 'bg-action-selected text-action-text'
						: 'text-body group-hover:bg-action-light-hover group-hover:text-action-dark-hover group-focus-within:bg-action-light-hover'
				}`}
			>
				{running ? (
					<WorkingDots />
				) : (
					<span className="relative flex shrink-0">
						<Icon
							name={IconName.ChatBubble}
							className="h-[18px] w-[18px]"
							aria-hidden
						/>
						{unread && (
							<span
								role="status"
								aria-label={
									unread === 'failed'
										? 'Unread: the answer failed'
										: 'Unread: the answer is ready'
								}
								className={`absolute top-[1px] -right-[1px] h-1 w-1 rounded-full ring-1 ring-action ${
									unread === 'failed' ? 'bg-error' : 'bg-success'
								}`}
							/>
						)}
					</span>
				)}
				<span className="min-w-0 flex-1 truncate">{conv.title}</span>
			</button>

			<PopoverMenu
				className="absolute right-1 top-1.5 opacity-0 transition-opacity group-hover:opacity-100"
				items={[
					{
						label: 'Rename',
						icon: <Icon name={IconName.Pencil} className="h-6 w-6" />,
						onClick: () => {
							setEditValue(conv.title);
							setEditing(true);
						},
					},
					// Delete stays with admins. A viewer who can save a chat still
					// lacks conversation:delete, and the request would fail silently.
					...(canDelete
						? [
								{
									label: 'Delete',
									icon: <Icon name={IconName.Trash} className="h-6 w-6" />,
									onClick: () => setConfirmDelete(true),
									danger: true,
								} satisfies PopoverMenuItem,
							]
						: []),
				]}
				trigger={({ toggle }) => (
					<button
						type="button"
						onClick={toggle}
						aria-label="Conversation options"
						className="flex size-6 cursor-pointer items-center justify-center rounded-md bg-transparent text-action transition-colors hover:bg-transparent hover:text-action-dark-hover focus-visible:outline-2 focus-visible:outline-action"
					>
						<Icon name={IconName.DotsVertical} className="h-6 w-6" />
					</button>
				)}
			/>

			{canDelete ? (
				<ConfirmModal
					open={confirmDelete}
					title={`Delete '${conv.title}'`}
					message="Are you sure you want to delete this conversation? This action cannot be undone."
					onConfirm={() => {
						setConfirmDelete(false);
						onDelete();
					}}
					onCancel={() => setConfirmDelete(false)}
				/>
			) : null}
		</li>
	);
}

type ChatSortKey = 'date' | 'name';
const SORT_OPTIONS: SortMenuOption<ChatSortKey>[] = [
	{ key: 'date', label: 'Date' },
	{ key: 'name', label: 'Name' },
];

type ConversationGroup = { label: string; items: Conversation[] };

const groupConversations = (items: Conversation[]): ConversationGroup[] => {
	const startOfToday = dayjs().startOf('day');
	const weekAgo = startOfToday.subtract(7, 'day');
	const today: Conversation[] = [];
	const week: Conversation[] = [];
	const older: Conversation[] = [];
	for (const conv of items) {
		const created = dayjs(conv.createdAt);
		if (!created.isBefore(startOfToday)) today.push(conv);
		else if (!created.isBefore(weekAgo)) week.push(conv);
		else older.push(conv);
	}
	return [
		{ label: 'Today', items: today },
		{ label: 'Last week', items: week },
		{ label: 'Older', items: older },
	].filter((g) => g.items.length > 0);
};

export const ChatSidebar = ({
	conversations,
	activeId,
	onSelect,
	onNewChat,
	onRename,
	onDelete,
	onDeleteMany,
	isOpen,
	onToggle,
	sidebarLoading = false,
	collapsed = false,
	onCollapse,
	onExpand,
	runningIds,
	unreadStatus,
	hideNewChat = false,
}: ChatSidebarProps) => {
	const { data } = useSession();
	const canDelete = data?.user
		? userCan({ id: data.user.id, role: data.user.role ?? null }, { conversation: ['delete'] })
		: false;
	const [query, setQuery] = useState('');
	const [selecting, setSelecting] = useState(false);
	const [selectedIds, setSelectedIds] = useState<ReadonlySet<string>>(new Set());
	const [confirmBulkDelete, setConfirmBulkDelete] = useState(false);
	const exitSelecting = () => {
		setSelecting(false);
		setSelectedIds(new Set());
	};
	const toggleSelected = (id: string) =>
		setSelectedIds((prev) => {
			const next = new Set(prev);
			if (!next.delete(id)) next.add(id);
			return next;
		});
	const [sortBy, setSortBy] = useState<ChatSortKey>('date');
	const [direction, setDirection] = useState<SortDirection>('desc');
	const [collapsedGroups, setCollapsedGroups] = useState<ReadonlySet<string>>(new Set());
	const toggleGroup = (label: string) =>
		setCollapsedGroups((prev) => {
			const next = new Set(prev);
			if (!next.delete(label)) next.add(label);
			return next;
		});

	const groups = useMemo(() => {
		const needle = query.trim().toLowerCase();
		const filtered = needle
			? conversations.filter((c) => c.title.toLowerCase().includes(needle))
			: conversations;
		const sorted = [...filtered].sort((a, b) => {
			const order =
				sortBy === 'name'
					? a.title.localeCompare(b.title, undefined, { sensitivity: 'base' })
					: a.createdAt - b.createdAt;
			return direction === 'asc' ? order : -order;
		});
		// Date groups only make sense in date order; by name the list is one run.
		return sortBy === 'name' ? [{ label: 'All', items: sorted }] : groupConversations(sorted);
	}, [conversations, query, sortBy, direction]);

	// Select all and Delete cover only the rows the list shows: a search or a collapsed group
	// hides chats, and a chat the user cannot see must never be deleted.
	const visibleIds = useMemo(
		() =>
			groups
				.filter((g) => g.label === 'All' || !collapsedGroups.has(g.label))
				.flatMap((g) => g.items.map((c) => c.id)),
		[groups, collapsedGroups],
	);
	const selectedVisible = visibleIds.filter((id) => selectedIds.has(id));
	const allSelected = visibleIds.length > 0 && selectedVisible.length === visibleIds.length;

	// Opening a chat from a link or a search puts its row in view, however far down the list it is.
	const listRef = useRef<HTMLElement>(null);
	useEffect(() => {
		if (!activeId || sidebarLoading) return;
		listRef.current
			?.querySelector<HTMLElement>('[aria-current="true"]')
			?.scrollIntoView({ block: 'nearest' });
	}, [activeId, sidebarLoading, groups, collapsed]);

	// Sits on its own row above the list, on the right.
	const selectToggle =
		canDelete && onDeleteMany && conversations.length > 0 ? (
			<Button
				theme={ButtonTheme.Soft}
				size={Size.SMALL}
				type="button"
				// A search with no match leaves nothing to select.
				disabled={!selecting && visibleIds.length === 0}
				onClick={() => (selecting ? exitSelecting() : setSelecting(true))}
			>
				{selecting ? 'Cancel' : 'Select'}
			</Button>
		) : null;

	return (
		<>
			{/* Mobile toggle */}
			<div className="fixed top-3 left-3 z-30 overflow-hidden rounded-lg bg-surface-default shadow-md dark:shadow-shadow-key lg:hidden">
				<Button
					theme={ButtonTheme.IconNeutral}
					size={Size.LARGE}
					iconOnly
					type="button"
					onClick={onToggle}
					aria-label="Toggle sidebar"
				>
					<Icon name={IconName.Menu} className="h-6 w-6" />
				</Button>
			</div>

			{/* Backdrop for mobile */}
			{isOpen && (
				<div
					className="fixed inset-0 z-20 bg-shadow-backdrop lg:hidden"
					onClick={onToggle}
					aria-hidden
				/>
			)}

			{/* Collapsed: the Data tab's 32px rail with only the expand toggle. */}
			{collapsed && onExpand && (
				<div className="hidden w-8 shrink-0 flex-col items-center border-r border-divider bg-surface-default py-1 lg:flex">
					<button
						type="button"
						onClick={onExpand}
						aria-label="Expand chat history"
						className="flex size-6 shrink-0 cursor-pointer items-center justify-center rounded text-body transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-2 focus-visible:outline-action"
					>
						<Icon name={IconName.CollapseRight} className="size-6" aria-hidden />
					</button>
				</div>
			)}

			{/* History panel: 320px with a 44px header, per the Chat design. */}
			<aside
				className={`fixed inset-y-0 left-12 z-20 flex w-80 flex-col border-r border-divider bg-surface-default transition-transform duration-200 lg:static lg:translate-x-0 ${
					collapsed ? 'lg:hidden' : ''
				} ${isOpen ? 'translate-x-0' : '-translate-x-full'}`}
			>
				<div className="flex h-11 w-full shrink-0 items-center gap-2 border-b border-divider px-5">
					<Icon
						name={IconName.LastUsed}
						className="h-6 w-6 shrink-0 text-body"
						aria-hidden
					/>
					<h2 className="flex-1 text-sm font-semibold text-body">Chat history</h2>
					{onCollapse && (
						<span className="hidden lg:inline-flex">
							<Hint text="Collapse chat history">
								<Button
									theme={ButtonTheme.IconNeutral}
									size={Size.SMALL}
									iconOnly
									type="button"
									onClick={onCollapse}
									aria-label="Collapse chat history"
								>
									<Icon name={IconName.CollapseLeft} className="h-6 w-6" />
								</Button>
							</Hint>
						</span>
					)}
				</div>

				<div className="flex min-h-0 flex-1 flex-col gap-3 p-5">
					{!hideNewChat && (
						<button
							type="button"
							onClick={onNewChat}
							className="flex w-full shrink-0 items-center justify-center gap-1 rounded-lg bg-action-button py-1.5 pr-4 pl-2 text-sm text-on-button transition-colors hover:bg-action-button-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-action/40"
						>
							<Icon name={IconName.ChatBubble} className="h-6 w-6" aria-hidden />
							New chat
						</button>
					)}

					<div className="flex shrink-0 gap-2">
						<InputsSearch
							value={query}
							onChange={setQuery}
							placeholder="Search Chats"
							className="flex-1"
						/>
						<SortMenu
							bordered
							options={SORT_OPTIONS}
							sortBy={sortBy}
							direction={direction}
							onChange={(key, dir) => {
								setSortBy(key);
								setDirection(dir);
							}}
						/>
					</div>

					{selectToggle && (
						<div className="flex shrink-0 items-center gap-2 border-y border-divider py-3 pl-[3px]">
							{selecting ? (
								<>
									<Checkbox
										checked={allSelected}
										indeterminate={selectedVisible.length > 0 && !allSelected}
										onChange={(checked) =>
											setSelectedIds(
												checked ? new Set(visibleIds) : new Set(),
											)
										}
										aria-label="Select all conversations"
									/>
									<span className="flex-1 text-xs text-body">Select all</span>
									<Button
										theme={ButtonTheme.DangerOutline}
										size={Size.SMALL}
										type="button"
										disabled={selectedVisible.length === 0}
										onClick={() => setConfirmBulkDelete(true)}
									>
										Delete ({selectedVisible.length})
									</Button>
								</>
							) : (
								<span className="flex-1 text-xs text-secondary">
									{visibleIds.length}{' '}
									{visibleIds.length === 1 ? 'conversation' : 'conversations'}
								</span>
							)}
							{selectToggle}
						</div>
					)}

					<nav ref={listRef} className="-mx-1 min-h-0 flex-1 overflow-y-auto px-1">
						{sidebarLoading ? (
							<div className="py-2" role="status" aria-label="Loading conversations">
								<SkeletonRows rows={8} />
							</div>
						) : groups.length === 0 ? (
							query.trim() ? (
								<EmptyState
									variant={EmptyStateVariant.Borderless}
									title="No matching chats"
									description="Nothing matches your search."
									action={{
										label: 'Clear search',
										theme: ButtonTheme.Soft,
										size: Size.SMALL,
										shadow: false,
										onClick: () => setQuery(''),
									}}
								/>
							) : (
								<EmptyState
									variant={EmptyStateVariant.Inline}
									title="No Conversations Yet"
								/>
							)
						) : (
							<div className="flex flex-col gap-1">
								{groups.map((group) => {
									const open =
										group.label === 'All' || !collapsedGroups.has(group.label);
									return (
										<section key={group.label} className="flex flex-col gap-1">
											{group.label !== 'All' && (
												<button
													type="button"
													onClick={() => toggleGroup(group.label)}
													aria-expanded={open}
													className="group flex w-full cursor-pointer items-center gap-0.5 rounded-md py-0.5 pl-[7px] text-left text-xs font-semibold text-secondary transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-none"
												>
													{group.label}
													<Icon
														name={
															open
																? IconName.ArrowDownFull
																: IconName.ArrowRightFull
														}
														className="h-6 w-6 shrink-0"
														aria-hidden
													/>
												</button>
											)}
											{open && (
												<ul className="flex flex-col gap-1">
													{group.items.map((conv) => (
														<ConversationItem
															key={conv.id}
															conv={conv}
															isActive={activeId === conv.id}
															running={
																runningIds?.has(conv.id) ?? false
															}
															unread={unreadStatus?.get(conv.id)}
															selecting={selecting}
															selected={selectedIds.has(conv.id)}
															onToggleSelected={() =>
																toggleSelected(conv.id)
															}
															onSelect={() => onSelect(conv.id)}
															onRename={(title) =>
																onRename(conv.id, title)
															}
															onDelete={() => onDelete(conv.id)}
															canDelete={canDelete}
														/>
													))}
												</ul>
											)}
										</section>
									);
								})}
							</div>
						)}
					</nav>
				</div>
			</aside>

			{canDelete && onDeleteMany ? (
				<ConfirmModal
					open={confirmBulkDelete}
					title={
						selectedVisible.length === 1
							? `Delete '${conversations.find((c) => c.id === selectedVisible[0])?.title ?? 'conversation'}'`
							: 'Delete Conversations'
					}
					message={`Are you sure you want to delete ${
						selectedVisible.length === 1
							? 'this conversation'
							: `these ${selectedVisible.length} conversations`
					}? This action cannot be undone.`}
					onConfirm={() => {
						const ids = selectedVisible;
						setConfirmBulkDelete(false);
						exitSelecting();
						void onDeleteMany(ids);
					}}
					onCancel={() => setConfirmBulkDelete(false)}
				/>
			) : null}
		</>
	);
};
